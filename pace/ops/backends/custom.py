# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
"""CUSTOM backend: AVX512_FP16 linear / fused-MLP kernels."""

import os
from functools import partial
from typing import Optional

import torch
import torch.nn as nn

import pace  # noqa: F401
from pace.ops.base import BackendBase
from pace.ops.registry import backend_registry
from pace.ops.enum import OperatorType, FusedOperatorType, BackendType, DataType

_gelu_tanh = partial(torch.nn.functional.gelu, approximate="tanh")
_TORCH_ACT = {
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,
    "gelu_new": _gelu_tanh,
    "gelu_pytorch_tanh": _gelu_tanh,
    "relu": torch.nn.functional.relu,
}


def _try_pack(weight: torch.Tensor) -> Optional[torch.Tensor]:
    packed = torch.ops.pace.custom_pack_weight(weight)
    return packed if packed.numel() > 0 else None


@backend_registry.register(OperatorType.LINEAR, BackendType.CUSTOM, [DataType.FLOAT16])
class CustomLinear(BackendBase):
    """Packed custom linear; falls back to oneDNN ``pace.linear`` if unpackable."""

    def preprocess(self, layer):
        self.use_custom = False
        packed = _try_pack(layer.weight.data)
        if packed is not None:
            layer.weight = nn.Parameter(packed, requires_grad=False)
            self.use_custom = True

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(self, "use_custom", False):
            return torch.ops.pace.custom_linear(input, weight, bias)
        return torch.ops.pace.linear(input, weight, bias)


@backend_registry.register(
    FusedOperatorType.FUSEDMLPLINEAR, BackendType.CUSTOM, [DataType.FLOAT16]
)
class CustomFusedMLP(BackendBase):
    """FLOAT16 gated-MLP via fused custom kernel, else packed linears + ATen."""

    def preprocess(self, layer):
        gate_proj = getattr(layer, "gate_proj", None)
        self.has_gate = gate_proj is not None
        self.fused = False
        self.gate_packed = False
        self.up_packed = False
        self.down_packed = False

        gate_w = gate_proj.linear.weight.data if gate_proj is not None else None
        up_w = layer.up_proj.linear.weight.data
        down_w = layer.down_proj.weight.data

        use_fused = os.getenv("PACE_FP16_FUSED_MLP", "1") != "0"
        g_pack = _try_pack(gate_w) if gate_w is not None else None
        u_pack = _try_pack(up_w)
        d_pack = _try_pack(down_w)

        if (
            use_fused
            and g_pack is not None
            and u_pack is not None
            and d_pack is not None
            and layer.activation == "silu"
        ):
            gate_proj.linear.weight = nn.Parameter(g_pack, requires_grad=False)
            layer.up_proj.linear.weight = nn.Parameter(u_pack, requires_grad=False)
            layer.down_proj.weight = nn.Parameter(d_pack, requires_grad=False)
            self.gate_packed = self.up_packed = self.down_packed = True
            self.fused = True
        else:
            if gate_proj is not None and g_pack is not None:
                gate_proj.linear.weight = nn.Parameter(g_pack, requires_grad=False)
                self.gate_packed = True
            if u_pack is not None:
                layer.up_proj.linear.weight = nn.Parameter(u_pack, requires_grad=False)
                self.up_packed = True
            if d_pack is not None:
                layer.down_proj.weight = nn.Parameter(d_pack, requires_grad=False)
                self.down_packed = True

        layer.gate_proj_weight_chunks = (
            gate_proj.linear.weight if gate_proj is not None else None
        )
        layer.gate_proj_bias_chunks = (
            gate_proj.linear.bias if gate_proj is not None else None
        )
        layer.up_proj_weight_chunks = layer.up_proj.linear.weight
        layer.up_proj_bias_chunks = layer.up_proj.linear.bias
        layer.down_proj_weight_chunks = layer.down_proj.weight

    def execute(
        self,
        input: torch.Tensor,
        up_proj_weights,
        up_proj_bias,
        down_proj_weights,
        down_proj_bias: Optional[torch.Tensor],
        activation: Optional[str],
        gate_proj_weights=None,
        gate_proj_bias=None,
    ) -> torch.Tensor:
        if self.fused:
            return torch.ops.pace.custom_fused_mlp(
                input,
                gate_proj_weights,
                up_proj_weights,
                down_proj_weights,
                gate_proj_bias,
                up_proj_bias,
                down_proj_bias,
            )

        act = _TORCH_ACT.get(activation, torch.nn.functional.silu)

        def _lin(x, w, b, packed):
            if packed:
                return torch.ops.pace.custom_linear(x, w, b)
            return torch.ops.pace.linear(x, w, b)

        if self.has_gate:
            gate_out = act(
                _lin(input, gate_proj_weights, gate_proj_bias, self.gate_packed)
            )
            up_out = _lin(input, up_proj_weights, up_proj_bias, self.up_packed)
            inter = gate_out * up_out
        else:
            inter = act(_lin(input, up_proj_weights, up_proj_bias, self.up_packed))
        return _lin(inter, down_proj_weights, down_proj_bias, self.down_packed)
