# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Pace RMSNorm / GemmaRMSNorm OOTs + LayerNorm acceleration for vLLM.

RMSNorm / GemmaRMSNorm route CPU forwards through `torch.ops.pace.rmsnorm`
(no residual) and `torch.ops.pace.fused_add_rmsnorm` (residual path).
PACE's `fused_add_rmsnorm` returns `(normed, x + residual)` in the same
order vLLM's `(x_normed, residual)` contract expects, so the adapter is a
direct pass-through. GemmaRMSNorm scales by `(1 + w)` rather than `w`;
PACE's kernel multiplies by the raw weight, so we pre-compute `w + 1.0`
once on first use and cache it on the layer.

Encoder models (BERT/bge, ModernBERT/mmBERT) use plain `torch.nn.LayerNorm`
(not a vLLM `CustomOp`), so `register_oot` cannot hook them. `PaceLayerNorm`
is a drop-in `nn.LayerNorm` subclass that routes eligible bf16 forwards
through `torch.ops.pace.layernorm`; `replace_layernorms` swaps
eligible modules in a loaded model in-place. This is opt-in via
`PACE_VLLM_ACCELERATE_LAYERNORM` (default off) because the pace kernel
normalizes in bf16 whereas `F.layer_norm` upcasts to fp32, a small
numeric trade-off.
"""

from __future__ import annotations

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm

logger = init_logger("pace_vllm.model_executor.layers.layernorm")

_PACE_LAYERNORM_ENV = "PACE_VLLM_ACCELERATE_LAYERNORM"


@RMSNorm.register_oot
class PaceRMSNorm(RMSNorm):
    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Use getattr so the attribute is purely per-instance (no class-level
        # default that could be misread as shared across instances).
        ready = getattr(self, "_pace_ready", None)
        if ready is None:
            ready = (
                self.has_weight
                and self.weight.data.dtype == torch.bfloat16
                and self.variance_size_override is None
            )
            self._pace_ready = ready

        if not ready or x.dtype != torch.bfloat16:
            return self.forward_native(x, residual)

        w = self.weight.data
        if residual is None:
            return torch.ops.pace.rmsnorm(x, w, self.variance_epsilon)
        normed, x_plus_res = torch.ops.pace.fused_add_rmsnorm(
            x, residual, w, self.variance_epsilon
        )
        return normed, x_plus_res


@GemmaRMSNorm.register_oot
class PaceGemmaRMSNorm(GemmaRMSNorm):
    """GemmaRMSNorm scales by `(1 + w)`. PACE's kernel takes the
    pre-shifted weight directly and only accepts bf16 (asserted in
    `csrc/ops/norm.cpp:19-22`), so we must round-trip the (w + 1)
    sum back to bf16 before the call. Stock vLLM's `forward_native`
    keeps the (w + 1) intermediate in fp32, which produces ~1-2 bf16
    ULP less drift than this path. The trade-off is intentional --
    the bf16 weight is the kernel contract -- and pinned by
    `tests/layers/test_layernorm.py::TestPaceGemmaRMSNormDrift`.
    """

    def _pace_weight_plus_one(self) -> torch.Tensor:
        cached = getattr(self, "_pace_w_plus_one_cache", None)
        w = self.weight.data
        if cached is not None and cached.shape == w.shape and cached.dtype == w.dtype:
            return cached
        # fp32 sum then cast back: bf16-bf16 add would lose ~1 ULP per
        # element vs this version, and the kernel demands bf16 anyway.
        updated = (w.float() + 1.0).to(w.dtype).contiguous()
        self._pace_w_plus_one_cache = updated
        return updated

    def forward_cpu(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        ready = getattr(self, "_pace_ready", None)
        if ready is None:
            ready = self.weight.data.dtype == torch.bfloat16
            self._pace_ready = ready

        if not ready or x.dtype != torch.bfloat16:
            return self.forward_native(x, residual)

        w_plus_one = self._pace_weight_plus_one()
        if residual is None:
            return torch.ops.pace.rmsnorm(x, w_plus_one, self.variance_epsilon)
        normed, x_plus_res = torch.ops.pace.fused_add_rmsnorm(
            x, residual, w_plus_one, self.variance_epsilon
        )
        return normed, x_plus_res


class PaceLayerNorm(torch.nn.LayerNorm):
    """`nn.LayerNorm` drop-in that routes eligible bf16 forwards through
    `torch.ops.pace.layernorm`.

    Eligibility (checked per forward, falling back to `super().forward`
    otherwise): input is bf16, elementwise-affine with a weight, and a 1-D
    `normalized_shape`. The pace op always takes a bias (see
    `csrc/ops/norm.cpp`); a bias-less LayerNorm (`bias=False`) is served with a
    cached zero bias. bf16 weight/bias are cached so the per-call cast is paid
    once.

    Created only by `replace_layernorms` via `__class__` reassignment
    on existing modules, so it adds no new persistent state.
    """

    def _pace_bf16(self, name: str, src: torch.Tensor) -> torch.Tensor:
        cache_attr = f"_pace_{name}_bf16"
        ptr_attr = f"_pace_{name}_src_ptr"
        version_attr = f"_pace_{name}_src_version"
        cached = getattr(self, cache_attr, None)
        # Key off the source, not the converted buffer. ``.to(bf16)`` copies
        # when ``src`` is fp32 (or non-contiguous), so the copy's data_ptr
        # never matches the source and the cache missed on every forward.
        src_ptr = src.data_ptr()
        src_version = src._version
        if (
            cached is not None
            and cached.shape == src.shape
            and getattr(self, ptr_attr, None) == src_ptr
            and getattr(self, version_attr, None) == src_version
        ):
            return cached
        converted = src.detach().to(torch.bfloat16).contiguous()
        setattr(self, cache_attr, converted)
        setattr(self, ptr_attr, src_ptr)
        setattr(self, version_attr, src_version)
        return converted

    def _pace_zero_bias(self, like: torch.Tensor) -> torch.Tensor:
        cached = getattr(self, "_pace_zero_bias_cache", None)
        if cached is not None and cached.shape == like.shape:
            return cached
        zero = torch.zeros_like(like)
        self._pace_zero_bias_cache = zero
        return zero

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        eligible = getattr(self, "_pace_eligible", None)
        if eligible is None:
            eligible = (
                self.elementwise_affine
                and self.weight is not None
                and len(self.normalized_shape) == 1
            )
            self._pace_eligible = eligible

        if not eligible or x.dtype != torch.bfloat16:
            return super().forward(x)

        w = self._pace_bf16("weight", self.weight)
        # The pace op always takes a bias; a bias-less LayerNorm uses a zero.
        b = (
            self._pace_bf16("bias", self.bias)
            if self.bias is not None
            else self._pace_zero_bias(w)
        )
        return torch.ops.pace.layernorm(x, w, b, self.eps)


def replace_layernorms(model: torch.nn.Module) -> int:
    """Swap every plain `torch.nn.LayerNorm` in `model` for `PaceLayerNorm`.

    Pure action: the caller decides *whether* to accelerate (see
    `PACE_VLLM_ACCELERATE_LAYERNORM`). Only exact `torch.nn.LayerNorm`
    instances are swapped (subclasses we do not own are left untouched). The
    swap reassigns `__class__` in place, preserving the weight/bias parameters
    and adding no new persistent state. Returns the number of modules swapped.
    """
    swapped = 0
    for module in model.modules():
        if type(module) is torch.nn.LayerNorm:
            module.__class__ = PaceLayerNorm
            swapped += 1

    if swapped:
        logger.info(
            "pace-vllm: accelerated %d torch.nn.LayerNorm module(s) with "
            "PaceLayerNorm (torch.ops.pace.layernorm).",
            swapped,
        )
    return swapped
