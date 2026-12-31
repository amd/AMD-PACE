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

import pace  # noqa: F401 -- ensures C++ ops and backend registrations are loaded

from pace.ops.enum import OperatorType, FusedOperatorType, BackendType, DataType
from pace.ops.registry import backend_registry
from pace.ops.normalization import (
    LayerNorm,
    RMSNorm,
    RMSNormGated,
    FusedRMSNormResidual,
    FusedLayerNormResidual,
)

_LOW_PREC_ATOL = 2e-2
_LOW_PREC_RTOL = 2e-2


def _norm_tol(dtype: DataType):
    if dtype in (DataType.BFLOAT16, DataType.FLOAT16):
        return _LOW_PREC_ATOL, _LOW_PREC_RTOL
    return None, None


class TestNormalization(TestCase):

    def test_fp16_layernorm_keeps_fp32_mean(self):
        dim = 32
        x = torch.cat(
            [
                torch.full((1, 16), 1024.0, dtype=torch.float16),
                torch.full((1, 16), 1025.0, dtype=torch.float16),
            ],
            dim=-1,
        )
        weight = torch.ones(dim, dtype=torch.float16)
        bias = torch.zeros(dim, dtype=torch.float16)
        y = torch.ops.pace.layernorm(x, weight, bias, 1e-5)
        y_ref = F.layer_norm(
            x.float(), (dim,), weight.float(), bias.float(), 1e-5
        ).half()
        self.assertEqual(y, y_ref, atol=2e-2, rtol=2e-2)

    def test_fp16_layernorm_imbalanced_row_variance(self):
        """31×1024 + one 1025: E[x²]-mean² cancels in fp16; centered var must not."""
        dim = 32
        x = torch.full((1, dim), 1024.0, dtype=torch.float16)
        x[0, -1] = 1025.0
        weight = torch.ones(dim, dtype=torch.float16)
        bias = torch.zeros(dim, dtype=torch.float16)
        eps = 1e-5
        y = torch.ops.pace.layernorm(x, weight, bias, eps)
        y_ref = F.layer_norm(
            x.float(), (dim,), weight.float(), bias.float(), eps
        ).half()
        self.assertEqual(y, y_ref, atol=2e-2, rtol=2e-2)
        # Cancellation would inflate the last element (~306 vs ~5.57).
        self.assertLess(y[0, -1].float().abs().item(), 20.0)

        residual = torch.zeros_like(x)
        y_fused, _ = torch.ops.pace.fused_add_layernorm(x, residual, weight, bias, eps)
        self.assertEqual(y_fused, y_ref, atol=2e-2, rtol=2e-2)
        self.assertLess(y_fused[0, -1].float().abs().item(), 20.0)

    @given(
        st.sampled_from(backend_registry.get_available_backends(OperatorType.LAYERNORM))
    )
    def test_layernorm_multidim_normalized_shape(self, backend):
        normalized_shape = (4, 16)
        layernorm = LayerNorm(
            normalized_shape,
            elementwise_affine=True,
            backend_impl=backend[0],
            dtype=backend[1],
        )
        dtype = backend[1].to_torch_dtype()
        weight = torch.randn(normalized_shape, dtype=dtype)
        bias = torch.randn(normalized_shape, dtype=dtype)
        layernorm.weight.copy_(weight)
        layernorm.bias.copy_(bias)

        x = torch.randn(2, 8, 4, 16, dtype=dtype)
        y = layernorm(x)
        y_ref = F.layer_norm(x, normalized_shape, weight=weight, bias=bias)
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(y, y_ref, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(
                FusedOperatorType.FUSED_LAYERNORM_RESIDUAL
            )
        )
    )
    def test_fused_layernorm_multidim_normalized_shape(self, backend):
        normalized_shape = (4, 16)
        fused = FusedLayerNormResidual(
            normalized_shape,
            backend_impl=backend[0],
            dtype=backend[1],
        )
        dtype = backend[1].to_torch_dtype()
        weight = torch.randn(normalized_shape, dtype=dtype)
        bias = torch.randn(normalized_shape, dtype=dtype)
        fused.weight.copy_(weight)
        fused.bias.copy_(bias)

        x = torch.randn(2, 8, 4, 16, dtype=dtype)
        residual = torch.randn(2, 8, 4, 16, dtype=dtype)
        normed, residual_out = fused(x, residual)
        residual_ref = x + residual
        normed_ref = F.layer_norm(
            residual_ref, normalized_shape, weight=weight, bias=bias
        )
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(residual_out, residual_ref, atol=atol, rtol=rtol)
        self.assertEqual(normed, normed_ref, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(backend_registry.get_available_backends(OperatorType.RMSNORM))
    )
    def test_rmsnorm_multidim_normalized_shape(self, backend):
        normalized_shape = (4, 16)
        rmsnorm = RMSNorm(
            normalized_shape,
            backend_impl=backend[0],
            dtype=backend[1],
        )
        dtype = backend[1].to_torch_dtype()
        weight = torch.randn(normalized_shape, dtype=dtype)
        rmsnorm.weight.copy_(weight)

        x = torch.randn(2, 8, 4, 16, dtype=dtype)
        y = rmsnorm(x)
        y_ref = F.rms_norm(x, normalized_shape, weight=weight)
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(y, y_ref, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(
                FusedOperatorType.FUSED_RMSNORM_RESIDUAL
            )
        )
    )
    def test_fused_rmsnorm_multidim_normalized_shape(self, backend):
        normalized_shape = (4, 16)
        fused = FusedRMSNormResidual(
            normalized_shape,
            backend_impl=backend[0],
            dtype=backend[1],
        )
        dtype = backend[1].to_torch_dtype()
        weight = torch.randn(normalized_shape, dtype=dtype)
        fused.weight.copy_(weight)

        x = torch.randn(2, 8, 4, 16, dtype=dtype)
        residual = torch.randn(2, 8, 4, 16, dtype=dtype)
        normed, residual_out = fused(x, residual)
        residual_ref = x + residual
        normed_ref = F.rms_norm(residual_ref, normalized_shape, weight=weight)
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(residual_out, residual_ref, atol=atol, rtol=rtol)
        self.assertEqual(normed, normed_ref, atol=atol, rtol=rtol)

    def test_fp16_layernorm_tiny_eps_no_nan(self):
        dim = 32
        x = torch.full((1, dim), 1.0, dtype=torch.float16)
        weight = torch.ones(dim, dtype=torch.float16)
        bias = torch.zeros(dim, dtype=torch.float16)
        y = torch.ops.pace.layernorm(x, weight, bias, 1e-12)
        self.assertFalse(torch.isnan(y).any())
        self.assertFalse(torch.isinf(y).any())

    def test_avx512_norm_backends_include_float16(self):
        fp16_ok = bool(torch.ops.pace.cpu_has_avx512fp16())
        for op in (
            OperatorType.LAYERNORM,
            OperatorType.RMSNORM,
            OperatorType.RMSNORM_GATED,
            FusedOperatorType.FUSED_LAYERNORM_RESIDUAL,
            FusedOperatorType.FUSED_RMSNORM_RESIDUAL,
        ):
            dtypes = {
                dt
                for backend, dt in backend_registry.get_available_backends(op)
                if backend == BackendType.AVX512
            }
            self.assertIn(
                DataType.BFLOAT16, dtypes, msg=f"{op} missing AVX512 BFLOAT16"
            )
            if fp16_ok:
                self.assertIn(
                    DataType.FLOAT16, dtypes, msg=f"{op} missing AVX512 FLOAT16"
                )
            else:
                self.assertNotIn(
                    DataType.FLOAT16,
                    dtypes,
                    msg=f"{op} should hide AVX512 FLOAT16 without AVX512_FP16",
                )

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(OperatorType.RMSNORM_GATED)
        )
    )
    def test_rmsnorm_gated(self, backend):
        dim = 64
        rms = RMSNormGated(dim, eps=1e-6, backend_impl=backend[0], dtype=backend[1])
        dtype = backend[1].to_torch_dtype()
        weight = torch.randn(dim, dtype=dtype)
        rms.weight.copy_(weight)

        x = torch.randn(4, dim, dtype=dtype)
        gate = torch.randn(4, dim, dtype=dtype)
        y = rms(x, gate)

        x32 = x.float()
        variance = x32.pow(2).mean(-1, keepdim=True)
        ref = weight.float() * (x32 * torch.rsqrt(variance + 1e-6))
        ref = (ref * torch.nn.functional.silu(gate.float())).to(dtype)

        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(y, ref, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(backend_registry.get_available_backends(OperatorType.LAYERNORM))
    )
    def test_layernorm(self, backend):

        normalized_shape = (64,)
        layernorm = LayerNorm(
            normalized_shape,
            elementwise_affine=True,
            backend_impl=backend[0],
            dtype=backend[1],
        )
        self.assertEqual(layernorm.weight.shape, (64,))
        self.assertEqual(layernorm.bias.shape, (64,))

        weight = torch.randn(normalized_shape, dtype=backend[1].to_torch_dtype())
        bias = torch.randn(normalized_shape, dtype=backend[1].to_torch_dtype())
        layernorm.weight.copy_(weight)
        layernorm.bias.copy_(bias)

        x = torch.randn(1, 64, dtype=backend[1].to_torch_dtype())
        y = layernorm(x)
        y_torch = F.layer_norm(x, normalized_shape, weight=weight, bias=bias)
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(y, y_torch, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(backend_registry.get_available_backends(OperatorType.RMSNORM))
    )
    def test_rmsnorm(self, backend):

        normalized_shape = 64
        rmsnorm = RMSNorm(normalized_shape, backend_impl=backend[0], dtype=backend[1])
        self.assertEqual(rmsnorm.weight.shape, (64,))

        weight = torch.randn(normalized_shape, dtype=backend[1].to_torch_dtype())
        rmsnorm.weight.copy_(weight)

        x = torch.randn(1, 64, dtype=backend[1].to_torch_dtype())
        y = rmsnorm(x)
        y_torch = F.rms_norm(x, normalized_shape=(normalized_shape,), weight=weight)
        atol, rtol = _norm_tol(backend[1])
        self.assertEqual(y, y_torch, atol=atol, rtol=rtol)

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(
                FusedOperatorType.FUSED_RMSNORM_RESIDUAL
            )
        )
    )
    def test_fused_rmsnorm_residual(self, backend):
        """Fused Add+RMSNorm across all registered backends and shapes."""
        for rows, dim in [(1, 64), (2, 64), (4, 128), (8, 64), (32, 256)]:
            with self.subTest(rows=rows, dim=dim, backend=backend):
                fused = FusedRMSNormResidual(
                    dim, backend_impl=backend[0], dtype=backend[1]
                )
                weight = torch.randn(dim, dtype=backend[1].to_torch_dtype())
                fused.weight.copy_(weight)

                x = torch.randn(rows, dim, dtype=backend[1].to_torch_dtype())
                residual = torch.randn(rows, dim, dtype=backend[1].to_torch_dtype())

                normed, residual_out = fused(x, residual)

                residual_ref = x + residual
                normed_ref = F.rms_norm(
                    residual_ref, normalized_shape=(dim,), weight=weight
                )

                self.assertEqual(residual_out, residual_ref, atol=2e-2, rtol=2e-2)
                self.assertEqual(normed, normed_ref, atol=2e-2, rtol=2e-2)

    @given(
        st.sampled_from(
            backend_registry.get_available_backends(
                FusedOperatorType.FUSED_LAYERNORM_RESIDUAL
            )
        )
    )
    def test_fused_layernorm_residual(self, backend):
        """Fused Add+LayerNorm across all registered backends and shapes."""
        for rows, dim in [(1, 64), (2, 64), (4, 128), (8, 64), (32, 256)]:
            with self.subTest(rows=rows, dim=dim, backend=backend):
                fused = FusedLayerNormResidual(
                    dim, backend_impl=backend[0], dtype=backend[1]
                )
                weight = torch.randn((dim,), dtype=backend[1].to_torch_dtype())
                bias = torch.randn((dim,), dtype=backend[1].to_torch_dtype())
                fused.weight.copy_(weight)
                fused.bias.copy_(bias)

                x = torch.randn(rows, dim, dtype=backend[1].to_torch_dtype())
                residual = torch.randn(rows, dim, dtype=backend[1].to_torch_dtype())

                normed, residual_out = fused(x, residual)

                residual_ref = x + residual
                normed_ref = F.layer_norm(
                    residual_ref, normalized_shape=(dim,), weight=weight, bias=bias
                )

                self.assertEqual(residual_out, residual_ref, atol=2e-2, rtol=2e-2)
                self.assertEqual(normed, normed_ref, atol=2e-2, rtol=2e-2)
