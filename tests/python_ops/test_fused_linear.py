# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from hypothesis import given
from hypothesis import strategies as st

import torch
import torch.nn.functional as F
from torch.testing._internal.common_utils import TestCase

from pace.ops.base import BackendBase
from pace.ops.enum import FusedOperatorType, BackendType, DataType
from pace.ops.registry import backend_registry
from pace.ops.fused_linear import (
    FusedLinearGelu,
    FusedLinearMul,
    FusedLinearRelu,
    FusedLinearSiLU,
)

tol_theshold = 1e-2
AOCL_FP16_RTOL = 0.05
AOCL_FP16_ATOL = 0.2


def _is_aocl_fp16(backend):
    return backend[1] == DataType.FLOAT16


def _rtol(backend):
    return AOCL_FP16_RTOL if _is_aocl_fp16(backend) else tol_theshold


def _atol(backend):
    return AOCL_FP16_ATOL if _is_aocl_fp16(backend) else tol_theshold


class TestFusedLinear(TestCase):
    def test_tpp_recursive_preprocess_packs_internal_weight_once(self):
        """A fused TPP linear owns packing; its child Linear must not repack."""
        fused_linear = FusedLinearRelu(
            4096,
            1024,
            bias=False,
            backend_impl=BackendType.TPP,
            dtype=DataType.BFLOAT16,
        )

        for _, module in fused_linear.named_modules():
            backend = getattr(module, "backend", None)
            if isinstance(backend, BackendBase):
                backend.preprocess(module)

        self.assertEqual(fused_linear.linear.weight.dim(), 5)
        self.assertEqual(fused_linear.linear.backend_impl, BackendType.NATIVE)

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(FusedOperatorType.FUSEDLINEARRELU)
        )
    )
    def test_fused_linear_relu(self, backend):

        fused_linear = FusedLinearRelu(
            128, 64, backend_impl=backend[0], dtype=backend[1]
        )
        self.assertEqual(fused_linear.linear.weight.shape, (64, 128))
        self.assertEqual(fused_linear.linear.bias.shape, (64,))
        self.assertIsNotNone(fused_linear.activation)

        weight = torch.randn(64, 128, dtype=backend[1].to_torch_dtype())
        bias = torch.randn(64, dtype=backend[1].to_torch_dtype())
        fused_linear.linear.weight.copy_(weight)
        fused_linear.linear.bias.copy_(bias)
        fused_linear.backend.preprocess(fused_linear)

        input_tensor = torch.randn(10, 128, dtype=backend[1].to_torch_dtype())
        output = fused_linear(input_tensor)

        expected_output = F.relu(F.linear(input_tensor, weight, bias))
        self.assertEqual(
            output, expected_output, rtol=_rtol(backend), atol=_atol(backend)
        )

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(FusedOperatorType.FUSEDLINEARGELU)
        )
    )
    def test_fused_linear_gelu(self, backend):

        fused_linear = FusedLinearGelu(
            128, 64, backend_impl=backend[0], dtype=backend[1]
        )
        self.assertEqual(fused_linear.linear.weight.shape, (64, 128))
        self.assertEqual(fused_linear.linear.bias.shape, (64,))
        self.assertIsNotNone(fused_linear.activation)

        weight = torch.randn(64, 128, dtype=backend[1].to_torch_dtype())
        bias = torch.randn(64, dtype=backend[1].to_torch_dtype())
        fused_linear.linear.weight.copy_(weight)
        fused_linear.linear.bias.copy_(bias)
        fused_linear.backend.preprocess(fused_linear)

        input_tensor = torch.randn(10, 128, dtype=backend[1].to_torch_dtype())
        output = fused_linear(input_tensor)

        expected_output = F.gelu(F.linear(input_tensor, weight, bias))
        self.assertEqual(
            output, expected_output, rtol=_rtol(backend), atol=_atol(backend)
        )

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(FusedOperatorType.FUSEDLINEARSILU)
        )
    )
    def test_fused_linear_silu(self, backend):

        fused_linear = FusedLinearSiLU(
            128, 64, backend_impl=backend[0], dtype=backend[1]
        )
        self.assertEqual(fused_linear.linear.weight.shape, (64, 128))
        self.assertEqual(fused_linear.linear.bias.shape, (64,))
        self.assertIsNotNone(fused_linear.activation)

        weight = torch.randn(64, 128, dtype=backend[1].to_torch_dtype())
        bias = torch.randn(64, dtype=backend[1].to_torch_dtype())
        fused_linear.linear.weight.copy_(weight)
        fused_linear.linear.bias.copy_(bias)
        fused_linear.backend.preprocess(fused_linear)

        input_tensor = torch.randn(10, 128, dtype=backend[1].to_torch_dtype())
        output = fused_linear(input_tensor)

        expected_output = F.silu(F.linear(input_tensor, weight, bias))
        self.assertEqual(
            output, expected_output, rtol=_rtol(backend), atol=_atol(backend)
        )

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(FusedOperatorType.FUSEDLINEARMUL)
        )
    )
    def test_fused_linear_mul(self, backend):

        fused_linear = FusedLinearMul(
            128, 64, backend_impl=backend[0], dtype=backend[1]
        )
        self.assertEqual(fused_linear.linear.weight.shape, (64, 128))
        self.assertEqual(fused_linear.linear.bias.shape, (64,))

        weight = torch.randn(64, 128, dtype=backend[1].to_torch_dtype())
        bias = torch.randn(64, dtype=backend[1].to_torch_dtype())
        fused_linear.linear.weight.copy_(weight)
        fused_linear.linear.bias.copy_(bias)
        fused_linear.backend.preprocess(fused_linear)

        input_tensor = torch.randn(10, 128, dtype=backend[1].to_torch_dtype())
        mul_tensor = torch.randn(10, 64, dtype=backend[1].to_torch_dtype())
        output = fused_linear(input_tensor, mul_tensor)

        expected_output = F.linear(input_tensor, weight, bias) * mul_tensor
        self.assertEqual(
            output, expected_output, rtol=_rtol(backend), atol=_atol(backend)
        )
