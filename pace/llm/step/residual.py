# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from typing import NamedTuple, Optional

from functools import partial

import torch
import torch.nn.functional as F

from pace.ops.backends.tpp import (
    _GELU_ALIASES,
    _TPP_BLOCK_SIZE,
    _pack_weight_for_block_size,
)
from pace.utils.logging import PACE_LLM_ASSERT

_ACTIVATIONS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_new": partial(F.gelu, approximate="tanh"),
    "gelu_pytorch_tanh": partial(F.gelu, approximate="tanh"),
    "gelu_tanh": partial(F.gelu, approximate="tanh"),
    "relu": F.relu,
}

_ACT_LINEAR_OPS = {
    "silu": "libxsmmlinear_silu",
    "gelu": "libxsmmlinear_gelu",
    "relu": "libxsmmlinear_relu",
}

# The kernels allocate their intermediate and output buffers on every call. glibc serves an allocation of 32 MiB or
# more with a new mmap each time, so every thread page-faults the whole buffer again. On a long prompt that costs
# more than the multiply itself, so the rows are processed in chunks that keep each buffer under that size.
_CALL_BYTES = 32 * 1024 * 1024
_CALL_ROWS_MULTIPLE = 128


class ChannelWeights(NamedTuple):
    """
    The weights of FFN channels moving between the GPU and the CPU.

    Args:
        gate: Gate rows [channels, d_model], or None for an FFN without a gate.
        up: Up rows [channels, d_model].
        down: Down columns [d_model, channels].
        gate_bias: The gate bias of those channels, or None.
        up_bias: The up bias of those channels, or None.
    """

    gate: Optional[torch.Tensor]
    up: torch.Tensor
    down: torch.Tensor
    gate_bias: Optional[torch.Tensor] = None
    up_bias: Optional[torch.Tensor] = None


def rows_per_call(channels: int, d_model: int, dtype: torch.dtype) -> int:
    """
    Rows to give the kernels at once, so that no buffer they allocate reaches 32 MiB.

    Args:
        channels: Residual channels.
        d_model: Hidden size.
        dtype: Weight and activation dtype.

    Returns:
        int: A multiple of 128 rows.
    """
    widest = max(channels, d_model) * dtype.itemsize
    rows = (_CALL_BYTES - 1) // widest // _CALL_ROWS_MULTIPLE * _CALL_ROWS_MULTIPLE
    return max(_CALL_ROWS_MULTIPLE, rows)


def unpack_weight(packed: torch.Tensor) -> torch.Tensor:
    """
    Invert the TPP 5D VNNI packing back to a 2D [out, in] weight.

    Args:
        packed: Weight in the layout produced by `_pack_weight_for_block_size`.

    Returns:
        torch.Tensor: Contiguous 2D weight.
    """
    PACE_LLM_ASSERT(
        packed.dim() == 5, f"expected a 5D packed weight, got {packed.dim()}D"
    )
    blocks_out, blocks_in, rows, block_size, pair = packed.shape
    restored = packed.permute(0, 3, 1, 2, 4).contiguous()
    return restored.reshape(blocks_out * block_size, blocks_in * rows * pair)


def _cpu_has_avx512fp16() -> bool:
    return bool(torch.ops.pace.cpu_has_avx512fp16())


class ResidualFFN:
    """
    The CPU-resident residual of a partitioned FFN.

    Holds the channels that did not fit on the GPU and computes `down(act(gate(x)) * up(x))` over them, or `down(act(up(x)))` for an FFN without a gate, with the gate and up biases of those channels. The down bias belongs to the whole FFN, so the GPU side adds it. Weights are packed into the TPP 5D VNNI layout when their dimensions permit, which is the requirement for the fused `libxsmm_fused_mlp` path.

    The layout is owned by `pace.ops.backends.tpp`; this class reuses it rather than restating it.
    """

    def __init__(
        self,
        gate: Optional[torch.Tensor],
        up: torch.Tensor,
        down: torch.Tensor,
        activation: str = "silu",
        backend: str = "auto",
        block_size: int = _TPP_BLOCK_SIZE,
        gate_bias: Optional[torch.Tensor] = None,
        up_bias: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            gate: Gate projection [channels, d_model], or None for a plain MLP.
            up: Up projection [channels, d_model].
            down: Down projection [d_model, channels].
            activation: Activation name from the model config.
            backend: "pace", "torch", or "auto".
            block_size: TPP packing block size.
            gate_bias: Gate bias [channels], or None.
            up_bias: Up bias [channels], or None.
        """
        PACE_LLM_ASSERT(
            up.shape == down.T.shape,
            f"up {tuple(up.shape)} and down {tuple(down.shape)} disagree on shape",
        )
        if gate is not None:
            PACE_LLM_ASSERT(
                gate.shape == up.shape,
                f"gate {tuple(gate.shape)} and up {tuple(up.shape)} disagree on shape",
            )

        self.activation = _GELU_ALIASES.get(activation, activation)
        # The kernel exposes one GELU; the torch path can match the configured spelling.
        self.act_fn = _ACTIVATIONS.get(activation)
        self.block_size = block_size
        self.dtype = up.dtype
        self._channels = up.shape[0]

        pace_dtype_ok = self.dtype == torch.bfloat16 or (
            self.dtype == torch.float16 and _cpu_has_avx512fp16()
        )
        kernels_usable = backend != "torch" and pace_dtype_ok
        if backend == "pace":
            PACE_LLM_ASSERT(
                pace_dtype_ok,
                f"the PACE residual kernels need bfloat16, or float16 with AVX512_FP16, got {self.dtype}",
            )
            PACE_LLM_ASSERT(
                self.activation in _ACT_LINEAR_OPS,
                f"activation {self.activation} has no PACE kernel; available: {sorted(_ACT_LINEAR_OPS)}",
            )
        PACE_LLM_ASSERT(
            self.act_fn is not None,
            f"no residual implementation for activation {activation}; available: {sorted(_ACTIVATIONS)}",
        )
        self.use_kernels = kernels_usable and self.activation in _ACT_LINEAR_OPS

        self.gate, self.up, self.down = self._store(gate, up, down)
        self.gate_bias, self.up_bias = gate_bias, up_bias

    def _store(self, gate, up, down):
        if not self.use_kernels:
            return gate, up, down
        return (
            self._maybe_pack(gate),
            self._maybe_pack(up),
            self._maybe_pack(down),
        )

    def _maybe_pack(self, weight):
        if weight is None:
            return None
        packed = _pack_weight_for_block_size(weight.contiguous(), self.block_size)
        return packed if packed is not None else weight.contiguous()

    @property
    def channels(self) -> int:
        """Residual channels held on the CPU."""
        return self._channels

    @property
    def fused(self) -> bool:
        """Whether the single fused kernel applies."""
        if not self.use_kernels:
            return False
        weights = [self.up, self.down] + ([self.gate] if self.gate is not None else [])
        return all(w.dim() == 5 for w in weights)

    def describe(self) -> str:
        if self.fused:
            path = "libxsmm_fused_mlp (packed)"
        elif self.use_kernels:
            path = "libxsmmlinear (unpacked, degraded)"
        else:
            path = "torch"
        return f"{self._channels} channels on {self.up.device}, {path}"

    def forward(
        self, hidden: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the residual contribution for a batch of hidden states.

        Args:
            hidden: [batch, tokens, d_model] or [tokens, d_model] on CPU, matching the weight dtype.
            out: Where to write the result, shaped like `hidden`, or None to allocate it.

        Returns:
            torch.Tensor: Shaped like `hidden`, to be added to the GPU prefix's output.
        """
        if self._channels == 0:
            return torch.zeros_like(hidden) if out is None else out.zero_()
        rows = rows_per_call(self._channels, hidden.shape[-1], self.dtype)
        # One kernel call takes every sequence in the batch, so its buffers scale with the rows of the whole batch.
        if hidden.numel() // hidden.shape[-1] <= rows:
            result = self._forward_rows(hidden)
            return result if out is None else out.copy_(result)
        out = torch.empty_like(hidden) if out is None else out
        sequences = hidden if hidden.dim() == 3 else hidden.unsqueeze(0)
        results = out if out.dim() == 3 else out.unsqueeze(0)
        for sequence, result in zip(sequences, results):
            for start in range(0, sequence.shape[0], rows):
                piece = sequence[None, start : start + rows].contiguous()
                result[start : start + rows] = self._forward_rows(piece)[0]
        return out

    def _forward_rows(self, hidden):
        if self.fused:
            return torch.ops.pace.libxsmm_fused_mlp(
                hidden,
                self.gate,
                self.up,
                self.down,
                self.gate_bias,
                self.up_bias,
                None,
                self.activation,
            )
        if self.use_kernels:
            return self._forward_kernels(hidden)
        return self._forward_torch(hidden)

    def _forward_kernels(self, hidden):
        # The unpacked kernels take only [batch, tokens, d_model], and an FFN inlined in its decoder layer passes [tokens, d_model].
        if hidden.dim() == 2:
            return self._forward_kernels(hidden.unsqueeze(0)).squeeze(0)
        act_op = getattr(torch.ops.pace, _ACT_LINEAR_OPS[self.activation])
        if self.gate is None:
            inter = act_op(hidden, self.up, self.up_bias)
        else:
            gate_out = act_op(hidden, self.gate, self.gate_bias)
            inter = torch.ops.pace.libxsmmlinear_mul(
                hidden, gate_out, self.up, self.up_bias
            )
        return torch.ops.pace.libxsmmlinear_plain(inter, self.down, None)

    def _forward_torch(self, hidden):
        act = self.act_fn
        up = F.linear(hidden, self.up, self.up_bias)
        if self.gate is None:
            inter = act(up)
        else:
            inter = act(F.linear(hidden, self.gate, self.gate_bias)) * up
        return F.linear(inter, self.down)

    def weights_2d(self):
        """
        Return the residual weights in plain [out, in] layout.

        Returns:
            tuple: (gate, up, down), with gate None for a plain MLP.
        """

        def flat(weight):
            if weight is None:
                return None
            return unpack_weight(weight) if weight.dim() == 5 else weight

        return flat(self.gate), flat(self.up), flat(self.down)

    def absorb(
        self,
        gate: Optional[torch.Tensor],
        up: torch.Tensor,
        down: torch.Tensor,
        gate_bias: Optional[torch.Tensor] = None,
        up_bias: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Prepend channels evicted from the GPU, keeping saliency order.

        Args:
            gate: Gate rows for the evicted channels, or None.
            up: Up rows for the evicted channels.
            down: Down columns for the evicted channels.
            gate_bias: Gate bias of the evicted channels, or None.
            up_bias: Up bias of the evicted channels, or None.
        """
        own_gate, own_up, own_down = self.weights_2d()
        merged_up = torch.cat([up, own_up], dim=0)
        merged_down = torch.cat([down, own_down], dim=1)
        merged_gate = None
        if own_gate is not None:
            PACE_LLM_ASSERT(
                gate is not None, "this FFN has a gate projection but none was given"
            )
            merged_gate = torch.cat([gate, own_gate], dim=0)

        self._channels = merged_up.shape[0]
        self.gate, self.up, self.down = self._store(merged_gate, merged_up, merged_down)
        self.gate_bias = _prepended(gate_bias, self.gate_bias)
        self.up_bias = _prepended(up_bias, self.up_bias)

    def release(self, channels: int) -> ChannelWeights:
        """
        Remove the leading channels, the most salient the CPU holds, and return them.

        The inverse of `absorb`, for returning evicted channels to the GPU.

        Args:
            channels: How many to remove.

        Returns:
            ChannelWeights: The removed channels, gate None for a plain MLP.
        """
        PACE_LLM_ASSERT(
            0 <= channels <= self._channels,
            f"cannot release {channels} of {self._channels} residual channels",
        )
        own_gate, own_up, own_down = self.weights_2d()
        released = ChannelWeights(
            own_gate[:channels].contiguous() if own_gate is not None else None,
            own_up[:channels].contiguous(),
            own_down[:, :channels].contiguous(),
            _leading(self.gate_bias, channels),
            _leading(self.up_bias, channels),
        )
        self._channels -= channels
        # Row slices are views, so the kept rows are cloned or the torch path holds on to the released ones.
        self.gate, self.up, self.down = self._store(
            own_gate[channels:].clone() if own_gate is not None else None,
            own_up[channels:].clone(),
            own_down[:, channels:].contiguous(),
        )
        self.gate_bias = _trailing(self.gate_bias, channels)
        self.up_bias = _trailing(self.up_bias, channels)
        return released


def _prepended(head: Optional[torch.Tensor], tail: Optional[torch.Tensor]):
    PACE_LLM_ASSERT(
        (head is None) == (tail is None),
        "the channels given and the channels held disagree on whether they have biases",
    )
    return None if tail is None else torch.cat([head, tail])


def _leading(bias: Optional[torch.Tensor], channels: int):
    return None if bias is None else bias[:channels].clone()


def _trailing(bias: Optional[torch.Tensor], channels: int):
    return None if bias is None else bias[channels:].clone()
