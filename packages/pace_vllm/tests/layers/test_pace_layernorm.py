# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""`PaceLayerNorm` drop-in + the `replace_layernorms` swap and its gating.

Encoder models (BERT/bge, ModernBERT/mmBERT) use plain `torch.nn.LayerNorm`,
which has no `CustomOp` OOT hook. `replace_layernorms` swaps those to
`PaceLayerNorm` (routing bf16 forwards through `torch.ops.pace.layernorm`); the
caller gates the call on `PACE_VLLM_ACCELERATE_LAYERNORM` (default on for
pooling models, off otherwise).
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import torch

import pace_vllm
from pace_vllm._env import env_flag
from pace_vllm.model_executor.layers.layernorm import (
    _PACE_LAYERNORM_ENV,
    PaceLayerNorm,
    replace_layernorms,
)
from pace_vllm.platform import _cpu_supports_avx512_bf16

# The swap/gating/fp32-fallback tests do not touch the native op; only the
# bf16 parity test does. Load the native lib best-effort so this module
# imports (and the lib-free tests run) even where libpace_cpp.so is unbuilt.
try:
    pace_vllm._load_pace_native()
    _PACE_OP_AVAILABLE = hasattr(torch.ops.pace, "layernorm")
except OSError:
    _PACE_OP_AVAILABLE = False


def _tiny_model() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(16, 16),
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 16),
        torch.nn.LayerNorm(16),
    )


class TestReplaceLayerNorms(unittest.TestCase):
    def test_swaps_all_plain_layernorms(self) -> None:
        model = _tiny_model()
        swapped = replace_layernorms(model)
        self.assertEqual(swapped, 2)
        ln_types = {
            type(m) for m in model.modules() if isinstance(m, torch.nn.LayerNorm)
        }
        self.assertEqual(ln_types, {PaceLayerNorm})

    def test_leaves_layernorm_subclasses_untouched(self) -> None:
        class MyLayerNorm(torch.nn.LayerNorm):
            pass

        model = torch.nn.Sequential(MyLayerNorm(16), torch.nn.LayerNorm(16))
        swapped = replace_layernorms(model)
        self.assertEqual(swapped, 1)  # only the exact nn.LayerNorm is swapped
        types = {type(m) for m in model if isinstance(m, torch.nn.LayerNorm)}
        self.assertEqual(types, {MyLayerNorm, PaceLayerNorm})


class TestLayerNormGating(unittest.TestCase):
    """The caller gates `replace_layernorms` on
    ``env_flag(PACE_VLLM_ACCELERATE_LAYERNORM, default=is_pooling)``: pooling
    models default on, others default off, and an explicit env value wins."""

    def _enabled(self, *, default: bool) -> bool:
        return env_flag(_PACE_LAYERNORM_ENV, default)

    def test_pooling_default_is_on_when_env_unset(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop(_PACE_LAYERNORM_ENV, None)
            self.assertTrue(self._enabled(default=True))

    def test_decoder_default_is_off_when_env_unset(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop(_PACE_LAYERNORM_ENV, None)
            self.assertFalse(self._enabled(default=False))

    def test_explicit_env_overrides_default(self) -> None:
        with patch.dict("os.environ", {_PACE_LAYERNORM_ENV: "0"}, clear=False):
            self.assertFalse(self._enabled(default=True))  # pooling, forced off
        with patch.dict("os.environ", {_PACE_LAYERNORM_ENV: "1"}, clear=False):
            self.assertTrue(self._enabled(default=False))  # decoder, forced on

    def test_invalid_env_raises(self) -> None:
        with patch.dict("os.environ", {_PACE_LAYERNORM_ENV: "maybe"}, clear=False):
            with self.assertRaises(ValueError):
                self._enabled(default=False)


class TestPaceLayerNormForward(unittest.TestCase):
    def test_bf16_conversion_is_cached_for_fp32_weights(self) -> None:
        # The cache used to compare the converted buffer's data_ptr with the
        # source pointer. An fp32 weight is copied by ``.to(bf16)``, so the
        # pointers never matched and every forward allocated a new buffer.
        ln = torch.nn.LayerNorm(8)
        ln.__class__ = PaceLayerNorm
        first = ln._pace_bf16("weight", ln.weight)
        second = ln._pace_bf16("weight", ln.weight)
        self.assertIs(first, second)

        with torch.no_grad():
            ln.weight.add_(0.1)
        refreshed = ln._pace_bf16("weight", ln.weight)
        self.assertIsNot(refreshed, first)

    def test_bias_less_layernorm_uses_cached_zero_bias(self) -> None:
        # A LayerNorm(bias=False) has self.bias is None; the pace op still needs
        # a bias tensor, so the layer serves a cached zero of the weight's shape.
        ln = torch.nn.LayerNorm(8, bias=False)
        ln.__class__ = PaceLayerNorm
        w = ln._pace_bf16("weight", ln.weight)
        first = ln._pace_zero_bias(w)
        second = ln._pace_zero_bias(w)
        self.assertIs(first, second)
        self.assertEqual(first.shape, w.shape)
        self.assertTrue(bool((first == 0).all()))

    def test_fp32_input_falls_back_to_native(self) -> None:
        # Non-bf16 input must use nn.LayerNorm semantics (no pace op call).
        ln = torch.nn.LayerNorm(8)
        ln.__class__ = PaceLayerNorm
        x = torch.randn(3, 8, dtype=torch.float32)
        ref = torch.nn.functional.layer_norm(x, (8,), ln.weight, ln.bias, ln.eps)
        out = ln(x)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    @unittest.skipUnless(
        _cpu_supports_avx512_bf16() and _PACE_OP_AVAILABLE,
        "requires AVX512_BF16 + built libpace_cpp.so for torch.ops.pace.layernorm",
    )
    def test_bf16_matches_reference_within_tolerance(self) -> None:
        torch.manual_seed(0)
        ln = torch.nn.LayerNorm(64)
        with torch.no_grad():
            ln.weight.copy_(torch.randn(64) * 0.1 + 1.0)
            ln.bias.copy_(torch.randn(64) * 0.1)
        x = torch.randn(4, 64, dtype=torch.bfloat16)

        ref = torch.nn.functional.layer_norm(
            x.float(), (64,), ln.weight.float(), ln.bias.float(), ln.eps
        ).to(torch.bfloat16)

        ln.__class__ = PaceLayerNorm
        out = ln(x)

        self.assertEqual(out.dtype, torch.bfloat16)
        # bf16 kernel vs fp32-upcast reference: allow a few bf16 ULP.
        torch.testing.assert_close(out, ref, rtol=0.05, atol=0.05)


if __name__ == "__main__":
    unittest.main()
