# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn

# pace is imported for torch.ops.pace registration (side effect)
import pace  # noqa: F401
from pace.ops.base import BackendBase
from pace.ops.registry import backend_registry
from pace.ops.enum import OperatorType, FusedOperatorType, BackendType, DataType


@backend_registry.register(
    OperatorType.LINEAR,
    BackendType.AOCLDLP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class AOCLDLPLinear(BackendBase):
    """
    AOCL-DLP backend for linear (fully connected) layers.

    Executes matrix multiplication using AMD AOCL-DLP libraries with bfloat16
    and float16. Weights are preprocessed (transposed and optionally reordered
    via AOCL-DLP reshape); inputs are normalized to 3D [batch, seq_len, K].

    MergedMLP with this backend is composed from LINEAR + FUSEDLINEAR* children
    (no separate fused-MLP holder).
    """

    def preprocess(self, layer):
        """
        Preprocess the layer weights for AOCL-DLP backend.

        Transposes weights from [N, K] to [K, N] format and optionally applies
        AOCL-DLP optimized reordering based on PACE_USE_AOCL_DLP_RESHAPE env var.

        Args:
            layer: nn.Module with a .weight.data attribute of shape [N, K].
                   Weights are modified in place (replaced with preprocessed Parameter).

        Environment Variable:
            PACE_USE_AOCL_DLP_RESHAPE: Default (unset): enabled. "1": enabled.
                                       "0": disabled. Any other value: warn and
                                       enable.
        """
        weight = layer.weight.data

        weight = torch.transpose(weight, 0, 1).contiguous()

        # Default 1 (enabled). "1" enabled, "0" disabled. Other: warn and enable.
        _raw = os.getenv("PACE_USE_AOCL_DLP_RESHAPE", "1").strip()
        if _raw == "0":
            use_dlp_reshape = False
        elif _raw == "1":
            use_dlp_reshape = True
        else:
            if _raw:
                warnings.warn(
                    f'PACE_USE_AOCL_DLP_RESHAPE has invalid value "{_raw}"; '
                    'expected "0" or "1". Defaulting to enabled (1).',
                    stacklevel=2,
                )
            use_dlp_reshape = True

        if use_dlp_reshape and weight.dtype in (torch.bfloat16, torch.float16):
            weight = torch.ops.pace.aocl_dlp_reshape_weights(weight)

        # Inference-only: preprocessed weight must not require grad.
        layer.weight = nn.Parameter(weight, requires_grad=False)

    def preprocess_input(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
        """
        Preprocess the input tensor to ensure it has the correct shape.

        AOCL-DLP operations expect 3D input [batch, seq_len, K].

        Args:
            input: Tensor with last dimension K (in_features). May be 2D or 3+ D.

        Returns:
            Tensor of shape [batch, seq_len, K] (3D), view/reshape of input,
            together with the original leading dimensions.
        """
        orig_shape = input.shape[:-1]

        if input.dim() < 3:
            for _ in range(3 - input.dim()):
                input = input.unsqueeze(0)
        elif input.dim() > 3:
            input = input.reshape(-1, input.size(-1))
            input = input.unsqueeze(0)

        return input, orig_shape

    def postprocess_output(
        self, output: torch.Tensor, orig_shape: torch.Size
    ) -> torch.Tensor:
        """
        Postprocess the output tensor to restore the original shape.

        Reshapes the 3D output from the AOCL-DLP op back to the original
        input leading dimensions (e.g. [batch, seq_len, N] or flattened).

        Args:
            output: Tensor of shape [batch, seq_len, N] from execute.
            orig_shape: The original leading dimensions, from preprocess_input.

        Returns:
            Tensor with shape (*orig_shape, N) matching the original input.
        """
        output = output.reshape(*orig_shape, -1)
        return output

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run the linear layer with AOCL-DLP (plain matmul, no activation).

        Args:
            input: Input tensor; leading dims are preserved after postprocess.
            weight: Preprocessed weight tensor [K, N] from preprocess().
            bias: Optional bias tensor of shape (N,). Defaults to None.

        Returns:
            Output tensor with shape (*orig_input_dims, N).
        """
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.aocl_dlp_linear_plain(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARRELU,
    BackendType.AOCLDLP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class AOCLDLPFusedLinearRelu(AOCLDLPLinear):
    """
    AOCL-DLP backend for fused linear + ReLU.

    Same as AOCLDLPLinear but applies ReLU after the linear transform.
    """

    def preprocess(self, layer):
        """Preprocess the underlying linear layer's weights (transpose and optional reshape)."""
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run fused linear + ReLU with AOCL-DLP.

        Args:
            input: Input tensor; leading dims preserved after postprocess.
            weight: Preprocessed weight tensor from preprocess().
            bias: Optional bias tensor. Defaults to None.

        Returns:
            Output tensor with shape (*orig_input_dims, N), ReLU applied.
        """
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.aocl_dlp_linear_relu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARGELU,
    BackendType.AOCLDLP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class AOCLDLPFusedLinearGelu(AOCLDLPLinear):
    """AOCL-DLP backend for fused linear + GELU."""

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run fused linear + GELU with AOCL-DLP.

        Args:
            input: Input tensor; leading dims preserved after postprocess.
            weight: Preprocessed weight tensor from preprocess().
            bias: Optional bias tensor. Defaults to None.

        Returns:
            Output tensor with shape (*orig_input_dims, N), GELU applied.
        """
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.aocl_dlp_linear_gelu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARSILU,
    BackendType.AOCLDLP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class AOCLDLPFusedLinearSilU(AOCLDLPLinear):
    """AOCL-DLP backend for fused linear + SiLU (Swish)."""

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run fused linear + SiLU with AOCL-DLP.

        Args:
            input: Input tensor; leading dims preserved after postprocess.
            weight: Preprocessed weight tensor from preprocess().
            bias: Optional bias tensor. Defaults to None.

        Returns:
            Output tensor with shape (*orig_input_dims, N), SiLU applied.
        """
        input, orig_shape = self.preprocess_input(input)
        output = torch.ops.pace.aocl_dlp_linear_silu(input, weight, bias)
        return self.postprocess_output(output, orig_shape)


@backend_registry.register(
    FusedOperatorType.FUSEDLINEARMUL,
    BackendType.AOCLDLP,
    [DataType.BFLOAT16, DataType.FLOAT16],
)
class AOCLDLPFusedLinearMul(AOCLDLPLinear):
    """
    AOCL-DLP backend for fused linear + element-wise multiply.

    Computes (linear(input) * mul). Used by MergedMLP gate/up composition.
    """

    def preprocess(self, layer):
        super().preprocess(layer.linear)

    def execute(
        self,
        input: torch.Tensor,
        mul: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run fused linear + element-wise multiply with AOCL-DLP.

        Args:
            input: Input tensor; leading dims preserved after postprocess.
            mul: Tensor to multiply with linear output; same shape semantics as input.
            weight: Preprocessed weight tensor from preprocess().
            bias: Optional bias tensor. Defaults to None.

        Returns:
            Output tensor with shape (*orig_input_dims, N), (linear(input) * mul).
        """
        input, orig_shape = self.preprocess_input(input)
        mul, _ = self.preprocess_input(mul)
        output = torch.ops.pace.aocl_dlp_linear_mul(input, mul, weight, bias)
        return self.postprocess_output(output, orig_shape)
