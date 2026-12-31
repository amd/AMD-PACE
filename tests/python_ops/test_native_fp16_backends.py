# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""NATIVE FLOAT16 backends for L2Norm, MoE routers and Gated DeltaNet.

The backend classes are exercised directly so the tests run without
AVX512_FP16 (the registry gate only applies to ``backend_registry.get``).
"""

import torch
import torch.nn.functional as F
from torch.testing._internal.common_utils import TestCase

import pace  # noqa: F401 -- ensures backend registrations are loaded

from pace.ops.backends.native import (
    NativeCausalConv1dUpdate,
    NativeGatedDeltaRecurrence,
    NativeGroupedSigmoidRouter,
    NativeL2Norm,
    NativeSigmoidRouter,
    NativeSoftmaxRouter,
)
from pace.ops.enum import BackendType, DataType, OperatorType
from pace.ops.registry import backend_registry

_FP16_NATIVE_OPS = (
    OperatorType.L2NORM,
    OperatorType.MOEROUTER_SOFTMAX,
    OperatorType.MOEROUTER_SIGMOID,
    OperatorType.MOEROUTER_GROUPED_SIGMOID,
    OperatorType.GATED_DELTANET_RECURRENCE,
    OperatorType.GATED_DELTANET_CONV1D,
)


class TestNativeFP16Registration(TestCase):
    def test_native_registers_float16(self):
        for op in _FP16_NATIVE_OPS:
            with self.subTest(op=op):
                self.assertIn(
                    (BackendType.NATIVE, DataType.FLOAT16),
                    backend_registry._registry[op],
                )

    def test_fallback_resolves_to_native_for_float16(self):
        # Backends without FLOAT16 (AVX512, TPP) must fall through to NATIVE.
        if not torch.ops.pace.cpu_has_avx512fp16():
            self.skipTest("FLOAT16 lookups require AVX512_FP16")
        for op in _FP16_NATIVE_OPS:
            for requested in (BackendType.AVX512, BackendType.CUSTOM):
                with self.subTest(op=op, requested=requested):
                    cls = backend_registry.get(op, requested, DataType.FLOAT16)
                    self.assertIsNotNone(cls)


class TestNativeL2NormFP16(TestCase):
    def test_matches_fp32_reference(self):
        x = torch.randn(4, 64, dtype=torch.float16)
        y = NativeL2Norm().execute(x, 1e-6)
        ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        self.assertEqual(y.dtype, torch.float16)
        self.assertEqual(y, ref.half(), atol=1e-2, rtol=1e-2)

    def test_large_values_do_not_overflow(self):
        # 300**2 > 65504: squaring in fp16 would give inf.
        x = torch.full((1, 32), 300.0, dtype=torch.float16)
        y = NativeL2Norm().execute(x, 1e-6)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y, torch.ones_like(y), atol=1e-2, rtol=1e-2)


class TestNativeRoutersFP16(TestCase):
    def test_softmax_router(self):
        logits = torch.randn(8, 16, dtype=torch.float16)
        ids, w = NativeSoftmaxRouter().execute(logits, topk=3, renormalize=True)
        ref_ids = logits.float().topk(3, dim=-1).indices
        self.assertEqual(ids, ref_ids)
        self.assertEqual(w.dtype, torch.float32)
        self.assertEqual(w.sum(-1), torch.ones(8), atol=1e-5, rtol=1e-5)

    def test_sigmoid_router(self):
        logits = torch.randn(8, 16, dtype=torch.float16)
        ids, w = NativeSigmoidRouter().execute(logits, topk=2)
        self.assertEqual(ids.dtype, torch.int64)
        self.assertEqual(w, torch.sigmoid(logits.float().gather(1, ids)))

    def test_grouped_sigmoid_router(self):
        logits = torch.randn(8, 16, dtype=torch.float16)
        ids, w = NativeGroupedSigmoidRouter().execute(
            logits, topk=4, num_expert_group=4, topk_group=2
        )
        self.assertEqual(ids.shape, (8, 4))
        self.assertTrue(torch.isfinite(w).all())


class TestNativeGatedDeltaNetFP16(TestCase):
    def _inputs(self, dtype, seq_len, scale=1.0):
        b, hk, hv, dk, dv = 1, 2, 4, 16, 16
        return (
            torch.randn(b, seq_len, hk, dk, dtype=dtype) * scale,
            torch.randn(b, seq_len, hk, dk, dtype=dtype) * scale,
            torch.randn(b, seq_len, hv, dv, dtype=dtype),
            -torch.rand(b, seq_len, hv, dtype=dtype),
            torch.rand(b, seq_len, hv, dtype=dtype),
        )

    def test_recurrence_matches_fp32(self):
        torch.manual_seed(0)
        q, k, v, g, beta = self._inputs(torch.float16, seq_len=70)
        out, state = NativeGatedDeltaRecurrence().execute(
            q, k, v, g, beta, None, num_groups=2
        )
        ref, ref_state = NativeGatedDeltaRecurrence().execute(
            *(t.float() for t in (q, k, v, g, beta)), None, num_groups=2
        )
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out, ref.half(), atol=2e-2, rtol=2e-2)
        self.assertEqual(state, ref_state, atol=2e-2, rtol=2e-2)

    def test_recurrence_large_qk_stays_finite(self):
        # |q|,|k| ~ 300 would overflow an fp16 sum of squares.
        q, k, v, g, beta = self._inputs(torch.float16, seq_len=4, scale=300.0)
        out, state = NativeGatedDeltaRecurrence().execute(
            q, k, v, g, beta, None, num_groups=2
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(state).all())

    def test_decode_step(self):
        torch.manual_seed(1)
        q, k, v, g, beta = self._inputs(torch.float16, seq_len=1)
        state = torch.randn(1, 4, 16, 16)
        out, new_state = NativeGatedDeltaRecurrence().execute(
            q, k, v, g, beta, state.clone(), num_groups=2
        )
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(new_state.shape, state.shape)

    def test_conv1d_prefill_and_decode(self):
        torch.manual_seed(2)
        channels, kernel = 32, 4
        weight = torch.randn(channels, kernel, dtype=torch.float16)
        x = torch.randn(1, channels, 9, dtype=torch.float16)
        out, conv_state = NativeCausalConv1dUpdate().execute(x, None, weight)
        ref = F.silu(
            F.conv1d(
                x.float(),
                weight.float().unsqueeze(1),
                None,
                padding=kernel - 1,
                groups=channels,
            )[:, :, :9]
        )
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out, ref.half(), atol=2e-2, rtol=2e-2)

        step = torch.randn(1, channels, 1, dtype=torch.float16)
        out2, _ = NativeCausalConv1dUpdate().execute(step, conv_state, weight)
        self.assertEqual(out2.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out2).all())


if __name__ == "__main__":
    from torch.testing._internal.common_utils import run_tests

    run_tests()
