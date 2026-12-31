# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn

import pace  # noqa: F401
from pace.ops.base import BackendBase
from pace.ops.registry import backend_registry
from pace.ops.enum import OperatorType, FusedOperatorType, BackendType, DataType
from pace.utils.logging import PACE_LLM_ASSERT

_TPP_BLOCK_SIZE = int(os.getenv("LIBXSMM_BLOCK_SIZE", 32))


def _pack_weight_for_block_size(weight_2d, block_size):
    """Pack a 2D weight [M, N] into 5D TPP format for a given block size."""
    M, N = weight_2d.size(0), weight_2d.size(1)
    if M % block_size != 0 or N % 64 != 0:
        return None
    if weight_2d.dtype == torch.float16:
        w = weight_2d.reshape(M // block_size, block_size, N // 64, 64)
        return torch.permute(w, (0, 2, 3, 1)).contiguous().unsqueeze(-1)
    elif weight_2d.dtype == torch.bfloat16:
        w = weight_2d.reshape(M // block_size, block_size, N // 64, 32, 2)
        return torch.permute(w, (0, 2, 3, 1, 4)).contiguous()
    else:
        PACE_LLM_ASSERT(
            weight_2d.dtype in (torch.bfloat16, torch.float16),
            f"Unsupported dtype for TPP weight pack: {weight_2d.dtype}",
        )


def _pack_mxfp4_codes_for_block_size(codes_2d, block_size):
    """Pack per-weight MXFP4 codes [M, N] (uint8 nibbles or scales) into the
    BF16 VNNI layout, so each code lands where the BF16 weight it decodes to
    would."""
    PACE_LLM_ASSERT(
        codes_2d.dtype == torch.uint8,
        f"MXFP4 codes must be uint8, got {codes_2d.dtype}",
    )
    M, N = codes_2d.size(0), codes_2d.size(1)
    if M % block_size != 0 or N % 64 != 0:
        return None
    w = codes_2d.reshape(M // block_size, block_size, N // 64, 32, 2)
    return torch.permute(w, (0, 2, 3, 1, 4)).contiguous()


@backend_registry.register(
    OperatorType.LINEAR,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPLinear(BackendBase):

    def preprocess(self, layer):
        block_size = int(os.getenv("LIBXSMM_BLOCK_SIZE", 32))
        # For the optimized path, the weight should be reshaped to 5D.
        packed = _pack_weight_for_block_size(layer.weight.data, block_size)
        if packed is not None:
            layer.weight = nn.Parameter(packed)

    def preprocess_input(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
        """
        Preprocess the input tensor to ensure it has the correct shape.

        Returns the reshaped input together with the original leading dims.
        The shape is returned rather than stored on the backend because one
        backend instance is shared by every caller of its layer, so stashing
        it here would let concurrent forwards of different sequence lengths
        restore each other's shape.
        """
        orig_shape = input.shape[:-1]
        if input.dim() < 3:
            for _ in range(3 - input.dim()):
                input = input.unsqueeze(0)
        elif input.dim() > 3:
            input = input.reshape(-1, input.size(-1))
        return input, orig_shape

    def postprocess_output(
        self, output: torch.Tensor, orig_shape: torch.Size
    ) -> torch.Tensor:
        """
        Postprocess the output tensor to restore the original shape.
        """
        output = output.reshape(*orig_shape, -1)
        return output

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.libxsmmlinear_plain(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARRELU,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPFusedLinearRelu(TPPLinear):

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.libxsmmlinear_relu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARGELU,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPFusedLinearGelu(TPPLinear):

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.libxsmmlinear_gelu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARSILU,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPFusedLinearSilU(TPPLinear):

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.libxsmmlinear_silu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARMUL,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPFusedLinearMul(TPPLinear):

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        mul: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input, orig_shape = self.preprocess_input(input)
        mul, _ = self.preprocess_input(mul)
        output = torch.ops.pace.libxsmmlinear_mul(input, mul, weight, bias)
        return self.postprocess_output(output, orig_shape)


_FUSED_MLP_ACTIVATIONS = {"silu", "gelu", "relu"}
_FUSED_MLP_ENABLED = os.getenv("PACE_FUSED_MLP", "1") != "0"

# The TPP kernels expose one GELU; the tanh-approximation spellings differ from
# it by less than bf16 resolution, so they all route to it.
_GELU_ALIASES = {
    "gelu_new": "gelu",
    "gelu_pytorch_tanh": "gelu",
    "gelu_tanh": "gelu",
}

_ACT_LINEAR_OPS = {
    "silu": lambda: torch.ops.pace.libxsmmlinear_silu,
    "gelu": lambda: torch.ops.pace.libxsmmlinear_gelu,
    "relu": lambda: torch.ops.pace.libxsmmlinear_relu,
}


def _unwrap(x):
    """Unwrap single-element list/tuple from IMBPS-style chunked weights."""
    return x[0] if isinstance(x, (list, tuple)) else x


def _try_pack(weight, block_size):
    if (
        weight.dim() == 2
        and weight.size(0) % block_size == 0
        and weight.size(1) % 64 == 0
    ):
        packed = _pack_weight_for_block_size(weight.data, block_size)
        if packed is not None:
            return nn.Parameter(packed)
    return None


@backend_registry.register(
    FusedOperatorType.FUSEDMLPLINEAR,
    BackendType.TPP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class TPPFusedMLP(BackendBase):

    def preprocess(self, layer):
        for proj in [layer.gate_proj, layer.up_proj]:
            if proj is not None:
                packed = _try_pack(proj.linear.weight, _TPP_BLOCK_SIZE)
                if packed is not None:
                    proj.linear.weight = packed

        packed = _try_pack(layer.down_proj.weight, _TPP_BLOCK_SIZE)
        if packed is not None:
            layer.down_proj.weight = packed

        layer.gate_proj_weight_chunks = (
            layer.gate_proj.linear.weight if layer.gate_proj else None
        )
        layer.gate_proj_bias_chunks = (
            layer.gate_proj.linear.bias if layer.gate_proj else None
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
        activation = _GELU_ALIASES.get(activation, activation)
        batch_shape = input.shape[:-1]
        if input.dim() < 3:
            for _ in range(3 - input.dim()):
                input = input.unsqueeze(0)

        wt_up = _unwrap(up_proj_weights)
        wt_down = _unwrap(down_proj_weights)
        ub = _unwrap(up_proj_bias)

        if gate_proj_weights is not None:
            wt_gate = _unwrap(gate_proj_weights)
            gb = _unwrap(gate_proj_bias)
        else:
            wt_gate = None
            gb = None

        if (
            _FUSED_MLP_ENABLED
            and activation in _FUSED_MLP_ACTIVATIONS
            and wt_up.dim() == 5
            and wt_down.dim() == 5
            and (wt_gate is None or wt_gate.dim() == 5)
        ):
            out = torch.ops.pace.libxsmm_fused_mlp(
                input, wt_gate, wt_up, wt_down, gb, ub, down_proj_bias, activation
            )
            return out.reshape(*batch_shape, -1)

        if wt_gate is not None:
            act_op = _ACT_LINEAR_OPS.get(activation, _ACT_LINEAR_OPS["silu"])()
            gate_out = act_op(input, wt_gate, gb)
            inter = torch.ops.pace.libxsmmlinear_mul(input, gate_out, wt_up, ub)
        else:
            act_op_fn = _ACT_LINEAR_OPS.get(activation)
            if act_op_fn is not None:
                inter = act_op_fn()(input, wt_up, ub)
            else:
                inter = torch.ops.pace.libxsmmlinear_plain(input, wt_up, ub)

        out = torch.ops.pace.libxsmmlinear_plain(inter, wt_down, down_proj_bias)
        return out.reshape(*batch_shape, -1)


@backend_registry.register(
    FusedOperatorType.FUSEDMOE, BackendType.TPP, [DataType.BFLOAT16]
)
class TPPFusedMoE(BackendBase):
    """TPP backend for MoEExperts — packs per-expert weights to 6D VNNI tensors.

    preprocess() is called automatically by BaseModelForCausalLM.preprocess_weights()
    after all expert weights have been loaded by load_weights(). It packs
    gate_proj_weights, up_proj_weights, down_proj_weights into 6D VNNI format
    and stacks across experts into layer._fused_wt_{gate,up,down}.
    If packing fails (misaligned dimensions), preprocessing aborts via
    PACE_LLM_ASSERT with an actionable message (packing is mandatory for the
    fused backend; there is no implicit runtime fallback).
    """

    def preprocess(self, layer):
        bs = int(os.environ.get("LIBXSMM_BLOCK_SIZE", "32"))

        def _pack(weight_2d, what):
            packed = _pack_weight_for_block_size(weight_2d, bs)
            PACE_LLM_ASSERT(
                packed is not None,
                f"TPPFusedMoE: {what} packing failed — shape "
                f"{tuple(weight_2d.shape)} not aligned to block_size={bs} or "
                f"N%64!=0.",
            )
            return packed

        # MXFP4 experts have no BF16 weights; their codes are packed below.
        mxfp4 = getattr(layer, "_mxfp4_tile", False)
        gate_packed, up_packed, down_packed = [], [], []
        gate_biases, up_biases, down_biases = [], [], []
        has_bias = layer.bias_available

        for e in range(layer.num_experts):
            if not mxfp4:
                up_packed.append(_pack(layer.up_projs[e].weight.data, f"up[{e}]"))
                down_packed.append(_pack(layer.down_projs[e].weight.data, f"down[{e}]"))
                if layer.gate:
                    gate_packed.append(
                        _pack(layer.gate_projs[e].weight.data, f"gate[{e}]")
                    )
            if has_bias:
                up_biases.append(layer.up_projs[e].bias.data)
                down_biases.append(layer.down_projs[e].bias.data)
                if layer.gate:
                    gate_biases.append(layer.gate_projs[e].bias.data)

        # Fold same-shape shared experts into the stack as extra experts (indices
        # [num_experts, num_experts + num_shared_experts)). The operator emits
        # their (id, weight=1.0) routing entries. Shared MLPs are NATIVE, so
        # their raw weights live in the sub-op linears. Skipped under MXFP4: the
        # stack holds only MXFP4 codes while shared experts are BF16, so they
        # stay unfolded and run separately (MoEExperts._run_shared_experts).
        if getattr(layer, "foldable_shared", False) and not mxfp4:
            for s, mlp in enumerate(layer.shared_mlps):
                up_packed.append(
                    _pack(mlp.up_proj.linear.weight.data, f"shared up[{s}]")
                )
                down_packed.append(
                    _pack(mlp.down_proj.weight.data, f"shared down[{s}]")
                )
                if layer.gate:
                    gate_packed.append(
                        _pack(mlp.gate_proj.linear.weight.data, f"shared gate[{s}]")
                    )
                if has_bias:
                    up_biases.append(mlp.up_proj.linear.bias.data)
                    down_biases.append(mlp.down_proj.bias.data)
                    if layer.gate:
                        gate_biases.append(mlp.gate_proj.linear.bias.data)
            layer._folded_shared = True

        # MXFP4 experts run on their codes (below) and have no BF16 stack.
        if mxfp4:
            layer._fused_wt_gate = layer._fused_wt_up = layer._fused_wt_down = None
        else:
            layer._fused_wt_gate = torch.stack(gate_packed) if gate_packed else None
            layer._fused_wt_up = torch.stack(up_packed)
            layer._fused_wt_down = torch.stack(down_packed)
        layer._fused_gate_bias = torch.stack(gate_biases) if gate_biases else None
        layer._fused_up_bias = torch.stack(up_biases) if up_biases else None
        layer._fused_down_bias = torch.stack(down_biases) if down_biases else None

        # MXFP4 codes: nibbles [E, Nk, Nc, 32, Hk] (two VNNI nibbles per byte) and
        # scales [E, Nk, Nc, 2, Hk] (one per 32-row half of each VNNI block).
        if mxfp4:

            def _pack_codes(nib_list, exp_list, n):
                nibs, exps = [], []
                for e in range(n):
                    npk = _pack_mxfp4_codes_for_block_size(nib_list[e], bs)
                    epk = _pack_mxfp4_codes_for_block_size(exp_list[e], bs)
                    PACE_LLM_ASSERT(
                        npk is not None and epk is not None,
                        "TPPFusedMoE: MXFP4 code packing failed (misaligned dims).",
                    )
                    nb = torch.bitwise_or(
                        npk[..., 0] & 0xF,
                        torch.bitwise_left_shift(npk[..., 1] & 0xF, 4),
                    )
                    e0 = epk[:, :, 0, :, 0]
                    e1 = epk[:, :, 16, :, 0]
                    PACE_LLM_ASSERT(
                        bool((epk[:, :, :16] == e0[:, :, None, :, None]).all())
                        and bool((epk[:, :, 16:] == e1[:, :, None, :, None]).all()),
                        "TPPFusedMoE: MXFP4 scale not constant within 32-block "
                        "(compact per-block scale invalid).",
                    )
                    nibs.append(nb)
                    exps.append(torch.stack([e0, e1], dim=2))
                nib = torch.stack(nibs)
                torch.ops.pace.mxfp4_repack_codes_(nib)
                return nib, torch.stack(exps)

            ne = layer.num_experts
            if layer.gate and getattr(layer, "_q_gate_nib", None) is not None:
                layer._fused_nib_gate, layer._fused_exp_gate = _pack_codes(
                    layer._q_gate_nib, layer._q_gate_exp, ne
                )
            layer._fused_nib_up, layer._fused_exp_up = _pack_codes(
                layer._q_up_nib, layer._q_up_exp, ne
            )
            layer._fused_nib_down, layer._fused_exp_down = _pack_codes(
                layer._q_down_nib, layer._q_down_exp, ne
            )
            layer._q_gate_nib = layer._q_gate_exp = None
            layer._q_up_nib = layer._q_up_exp = None
            layer._q_down_nib = layer._q_down_exp = None

        # Free the unpacked per-expert weights (now in the 6D stack).
        for e in range(layer.num_experts):
            layer.up_projs[e].weight.data = torch.empty(0)
            layer.down_projs[e].weight.data = torch.empty(0)
            if layer.gate:
                layer.gate_projs[e].weight.data = torch.empty(0)
        if getattr(layer, "_folded_shared", False):
            for mlp in layer.shared_mlps:
                mlp.up_proj.linear.weight.data = torch.empty(0)
                mlp.down_proj.weight.data = torch.empty(0)
                if layer.gate:
                    mlp.gate_proj.linear.weight.data = torch.empty(0)

    def execute(
        self,
        output,
        hidden_states,
        topk_ids,
        topk_weights,
        activation,
        num_experts,
        wt_gate,
        wt_up,
        wt_down,
        gate_bias,
        up_bias,
        down_bias,
        nib_gate=None,
        exp_gate=None,
        nib_up=None,
        exp_up=None,
        nib_down=None,
        exp_down=None,
    ):
        """Run the expert engine over the packed weights. Routing is supplied as
        topk_ids / topk_weights; folded shared experts are already extra columns.
        nib_*/exp_* are the compact codes of MXFP4 experts; when given they
        replace the BF16 weights.
        """
        activation = _GELU_ALIASES.get(activation, activation)
        # Void in-place ops: write into `output`; return that buffer.
        if nib_up is not None:
            torch.ops.pace.libxsmm_moe_engine_mxfp4(
                output,
                hidden_states.contiguous(),
                topk_ids,
                topk_weights,
                nib_gate,
                exp_gate,
                nib_up,
                exp_up,
                nib_down,
                exp_down,
                gate_bias,
                up_bias,
                down_bias,
                activation,
                num_experts,
            )
        else:
            torch.ops.pace.libxsmm_moe_engine(
                output,
                hidden_states.contiguous(),
                topk_ids,
                topk_weights,
                wt_gate,
                wt_up,
                wt_down,
                gate_bias,
                up_bias,
                down_bias,
                activation,
                num_experts,
            )
        return output


@backend_registry.register(
    OperatorType.MOEROUTER_SOFTMAX,
    BackendType.TPP,
    [DataType.FLOAT32, DataType.BFLOAT16],
)
class TPPSoftmaxRouter(BackendBase):
    """C++ top-k softmax router. Sigmoid/grouped schemes have no TPP backend and
    fall back to NATIVE via the registry."""

    def execute(self, router_logits, topk, renormalize=True, **_):
        return torch.ops.pace.moe_route_softmax(
            router_logits.contiguous(), topk, renormalize
        )
