# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import pace  # noqa: F401

import torch
import torch.nn.functional as F
from torch.testing._internal.common_utils import TestCase

from pace.ops.enum import BackendType, DataType, OperatorType
from pace.ops.registry import backend_registry
from pace.ops.normalization import LayerNorm, RMSNorm


class TestNormOps(TestCase):
    """Direct C++ norm op tests (torch.ops.pace.*)."""

    def test_fused_add_rmsnorm(self):
        dim = 128
        x = torch.randn(16, dim, dtype=torch.bfloat16)
        residual = torch.randn(16, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, dtype=torch.bfloat16)

        normed, residual_out = torch.ops.pace.fused_add_rmsnorm(
            x, residual, weight, 1e-6
        )

        residual_ref = x + residual
        normed_ref = F.rms_norm(residual_ref, normalized_shape=(dim,), weight=weight)

        self.assertEqual(residual_out, residual_ref, atol=2e-2, rtol=2e-2)
        self.assertEqual(normed, normed_ref, atol=2e-2, rtol=2e-2)

    def test_rmsnorm(self):
        dim = 128
        x = torch.randn(16, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, dtype=torch.bfloat16)

        y = torch.ops.pace.rmsnorm(x, weight, 1e-6)
        y_ref = F.rms_norm(x, normalized_shape=(dim,), weight=weight)

        self.assertEqual(y, y_ref, atol=2e-2, rtol=2e-2)

    def test_fused_add_layernorm(self):
        dim = 128
        x = torch.randn(16, dim, dtype=torch.bfloat16)
        residual = torch.randn(16, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, dtype=torch.bfloat16)
        bias = torch.randn(dim, dtype=torch.bfloat16)

        normed, residual_out = torch.ops.pace.fused_add_layernorm(
            x, residual, weight, bias, 1e-5
        )

        residual_ref = x + residual
        normed_ref = F.layer_norm(
            residual_ref, normalized_shape=(dim,), weight=weight, bias=bias
        )

        self.assertEqual(residual_out, residual_ref, atol=2e-2, rtol=2e-2)
        self.assertEqual(normed, normed_ref, atol=2e-2, rtol=2e-2)

    def test_layernorm(self):
        dim = 128
        x = torch.randn(16, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, dtype=torch.bfloat16)
        bias = torch.randn(dim, dtype=torch.bfloat16)

        y = torch.ops.pace.layernorm(x, weight, bias, 1e-5)
        y_ref = F.layer_norm(x, normalized_shape=(dim,), weight=weight, bias=bias)

        self.assertEqual(y, y_ref, atol=2e-2, rtol=2e-2)


class TestAVX512NormBackends(TestCase):
    """AVX512 norm backends vs NATIVE reference."""

    def setUp(self):
        # Use get_available_backends() (exact registration) rather than get()
        # which falls back through FALLBACK_BACKEND and would mask a missing
        # AVX512 registration (silently resolving to NATIVE).
        key = (BackendType.AVX512, DataType.BFLOAT16)
        rmsnorm_backends = backend_registry.get_available_backends(OperatorType.RMSNORM)
        layernorm_backends = backend_registry.get_available_backends(
            OperatorType.LAYERNORM
        )
        if key not in rmsnorm_backends or key not in layernorm_backends:
            self.skipTest("AVX512 norm backends not registered")

    def test_avx512_rmsnorm(self):
        for rows, dim in [(1, 64), (8, 128), (32, 256)]:
            with self.subTest(rows=rows, dim=dim):
                native = RMSNorm(
                    dim, backend_impl=BackendType.NATIVE, dtype=DataType.BFLOAT16
                )
                avx512 = RMSNorm(
                    dim, backend_impl=BackendType.AVX512, dtype=DataType.BFLOAT16
                )
                avx512.weight.copy_(native.weight)

                x = torch.randn(rows, dim, dtype=torch.bfloat16)
                y_native = native(x)
                y_avx512 = avx512(x)
                self.assertEqual(y_avx512, y_native, atol=2e-2, rtol=2e-2)

    def test_avx512_layernorm(self):
        for rows, dim in [(1, 64), (8, 128), (32, 256)]:
            with self.subTest(rows=rows, dim=dim):
                native = LayerNorm(
                    dim, backend_impl=BackendType.NATIVE, dtype=DataType.BFLOAT16
                )
                avx512 = LayerNorm(
                    dim, backend_impl=BackendType.AVX512, dtype=DataType.BFLOAT16
                )
                avx512.weight.copy_(native.weight)
                avx512.bias.copy_(native.bias)

                x = torch.randn(rows, dim, dtype=torch.bfloat16)
                y_native = native(x)
                y_avx512 = avx512(x)
                self.assertEqual(y_avx512, y_native, atol=2e-2, rtol=2e-2)
