# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.testing._internal.common_utils import TestCase
from transformers import Gemma2Config, LlamaConfig, LlamaForCausalLM, MistralConfig
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sliding_window_causal_mask_function

from pace.llm.step import attention
from pace.llm.step.attention import (
    NAME,
    causal_mask_unless_bottom_right,
    grouped_attention,
    grouped_attention_bytes,
    masked_prefill,
    use_grouped_attention,
)
from pace.utils.device import gpu_available
from pace.utils.logging import suppress_logging_cls

HEADS, KV_HEADS, HEAD_DIM, POSITIONS = 8, 2, 16, 40


class Attention(nn.Module):
    num_key_value_groups = HEADS // KV_HEADS
    is_causal = True


def inputs(queries, positions=POSITIONS):
    torch.manual_seed(0)
    query = torch.randn(1, HEADS, queries, HEAD_DIM)
    key = torch.randn(1, KV_HEADS, positions, HEAD_DIM)
    value = torch.randn(1, KV_HEADS, positions, HEAD_DIM)
    return query, key, value


def tree_mask(queries, positions=POSITIONS):
    """Every query sees the context and itself, and each second query its predecessor too."""
    allowed = torch.zeros(1, 1, queries, positions, dtype=torch.bool)
    allowed[..., : positions - queries] = True
    for row in range(queries):
        allowed[..., row, positions - queries + row] = True
        if row % 2:
            allowed[..., row, positions - queries + row - 1] = True
    return allowed


def additive(allowed):
    return torch.zeros(allowed.shape).masked_fill(
        ~allowed, torch.finfo(torch.float32).min
    )


@suppress_logging_cls()
class TestGroupedAttention(TestCase):

    def setUp(self):
        super().setUp()
        self.long_context = patch.object(attention, "_LONG_CONTEXT", 16)
        self.long_context.start()

    def tearDown(self):
        self.long_context.stop()
        super().tearDown()

    def _check(self, queries, mask, **kwargs):
        query, key, value = inputs(queries)
        want, _ = sdpa_attention_forward(Attention(), query, key, value, mask, **kwargs)
        with patch.object(attention, "sdpa_attention_forward") as fallback:
            got, weights = grouped_attention(
                Attention(), query, key, value, mask, **kwargs
            )
        fallback.assert_not_called()
        self.assertIsNone(weights)
        self.assertEqual(got.shape, (1, queries, HEADS, HEAD_DIM))
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_one_query_without_a_mask_matches_sdpa(self):
        self._check(1, None)

    def test_a_boolean_tree_mask_matches_sdpa(self):
        self._check(5, tree_mask(5))

    def test_an_additive_tree_mask_matches_sdpa(self):
        self._check(5, additive(tree_mask(5)))

    def test_a_mask_per_head_matches_sdpa(self):
        self._check(5, tree_mask(5).expand(1, HEADS, 5, POSITIONS).clone())

    def test_a_mask_per_head_broadcast_over_the_queries_matches_sdpa(self):
        allowed = torch.stack(
            [torch.arange(POSITIONS) % (head + 2) != 0 for head in range(HEADS)]
        )
        self._check(5, allowed[None, :, None, :])

    def test_splitting_into_passes_gives_the_same_result(self):
        cases = (
            ("no mask", 1, None),
            ("boolean", 5, tree_mask(5)),
            ("additive", 5, additive(tree_mask(5))),
            ("per head", 5, tree_mask(5).expand(1, HEADS, 5, POSITIONS)),
        )
        # One KV head's pass over 5 queries computes 5760 bytes: 640 a query and 2560 for its keys.
        for bound, passes in ((6000, (1, 5)), (4000, (1, 2))):
            with patch.object(attention, "_PASS_BYTES", bound):
                self.assertEqual(
                    attention._passes(
                        1, KV_HEADS, HEADS // KV_HEADS, 5, POSITIONS, HEAD_DIM
                    ),
                    passes,
                )
            for name, queries, mask in cases:
                with self.subTest(bound=bound, mask=name):
                    query, key, value = inputs(queries)
                    want, _ = grouped_attention(Attention(), query, key, value, mask)
                    with patch.object(attention, "_PASS_BYTES", bound):
                        got, _ = grouped_attention(Attention(), query, key, value, mask)
                    torch.testing.assert_close(got, want)

    def test_an_explicit_scale_is_used(self):
        self._check(5, tree_mask(5), scaling=0.1)

    def test_no_mask_after_cached_positions_is_causal_from_the_bottom_right(self):
        for queries in (2, 5, POSITIONS - 1):
            with self.subTest(queries=queries):
                query, key, value = inputs(queries)
                causal = torch.ones(queries, POSITIONS, dtype=torch.bool).tril(
                    POSITIONS - queries
                )[None, None]
                want, _ = sdpa_attention_forward(Attention(), query, key, value, causal)
                got, _ = grouped_attention(Attention(), query, key, value, None)
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_other_shapes_and_settings_go_to_sdpa(self):
        cases = (
            ("many queries", 65, 130, tree_mask(65, positions=130), {}),
            ("short cache", 5, 15, tree_mask(5, positions=15), {}),
            ("a whole prompt, no mask", POSITIONS, POSITIONS, None, {}),
            ("softcap", 5, POSITIONS, tree_mask(5), {"softcap": 30.0}),
            ("dropout", 5, POSITIONS, tree_mask(5), {"dropout": 0.1}),
        )
        for name, queries, positions, mask, kwargs in cases:
            with self.subTest(case=name):
                query, key, value = inputs(queries, positions)
                with patch.object(attention, "sdpa_attention_forward") as fallback:
                    fallback.return_value = ("sdpa", None)
                    result = grouped_attention(
                        Attention(), query, key, value, mask, **kwargs
                    )
                fallback.assert_called_once()
                self.assertEqual(result, ("sdpa", None))


@unittest.skipUnless(gpu_available(), "needs a GPU")
@suppress_logging_cls()
class TestGroupedAttentionOnGPU(TestCase):
    """Compared with SDPA on the GPU, whose kernels behave differently from the CPU's."""

    def test_a_fully_masked_row_gives_zeros_like_sdpa(self):
        allowed = tree_mask(5)
        allowed[..., 2, :] = False
        blocked = torch.zeros(allowed.shape).masked_fill(~allowed, float("-inf"))
        query, key, value = (tensor.cuda() for tensor in inputs(5))
        for name, mask in (
            ("boolean", allowed),
            ("additive", additive(allowed)),
            ("additive with -inf", blocked),
        ):
            with self.subTest(mask=name), patch.object(attention, "_LONG_CONTEXT", 16):
                mask = mask.cuda()
                want, _ = sdpa_attention_forward(Attention(), query, key, value, mask)
                with patch.object(attention, "sdpa_attention_forward") as fallback:
                    got, _ = grouped_attention(Attention(), query, key, value, mask)
                fallback.assert_not_called()
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_peak_memory_stays_within_grouped_attention_bytes(self):
        # With a single KV head, the scores take most of each pass, not the keys.
        config = LlamaConfig(
            hidden_size=2048,
            num_attention_heads=32,
            num_key_value_heads=1,
            head_dim=64,
            num_hidden_layers=1,
        )
        queries, positions = 63, 131072
        torch.manual_seed(0)
        query = torch.randn(1, 32, queries, 64, device="cuda", dtype=torch.bfloat16)
        key, value = (
            torch.randn(1, 1, positions, 64, device="cuda", dtype=torch.bfloat16)
            for _ in range(2)
        )
        mask = tree_mask(queries, positions).cuda()
        # The first call also allocates the BLAS workspace. The runtime already holds that from startup, so the second call is the one measured.
        grouped_attention(Attention(), query, key, value, mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        grouped_attention(Attention(), query, key, value, mask)
        torch.cuda.synchronize()
        self.assertLessEqual(
            torch.cuda.max_memory_allocated() - before,
            grouped_attention_bytes(config, queries, positions),
        )

    def test_half_precision_after_cached_positions_builds_no_mask_or_scores(self):
        queries, positions = 2048, 8192
        full = [tensor.cuda() for tensor in inputs(queries, positions)]
        causal = torch.ones(queries, positions, dtype=torch.bool, device="cuda").tril(
            positions - queries
        )[None, None]
        want, _ = sdpa_attention_forward(Attention(), *full, causal)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                half = [tensor.to(dtype) for tensor in full]
                sdpa, _ = sdpa_attention_forward(Attention(), *half, causal)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                got, _ = grouped_attention(Attention(), *half, None)
                torch.cuda.synchronize()
                # The mask alone would take a byte for every query and position.
                self.assertLess(
                    torch.cuda.max_memory_allocated() - before, queries * positions
                )

                def error(output):
                    return (output.float() - want).abs().max().item()

                self.assertLessEqual(error(got), 2 * error(sdpa))

    def test_half_precision_is_as_accurate_as_sdpa(self):
        positions = 4096
        for dtype in (torch.bfloat16, torch.float16):
            for queries, mask in ((1, None), (16, tree_mask(16, positions).cuda())):
                with self.subTest(dtype=dtype, queries=queries):
                    full = [tensor.cuda() for tensor in inputs(queries, positions)]
                    want, _ = sdpa_attention_forward(Attention(), *full, mask)
                    half = [tensor.to(dtype) for tensor in full]
                    sdpa, _ = sdpa_attention_forward(Attention(), *half, mask)
                    with patch.object(attention, "sdpa_attention_forward") as fallback:
                        got, _ = grouped_attention(Attention(), *half, mask)
                    fallback.assert_not_called()

                    def error(output):
                        return (output.float() - want).abs().max().item()

                    self.assertLessEqual(error(got), 2 * error(sdpa))


@suppress_logging_cls()
class TestBottomRightMask(TestCase):

    def test_a_plain_causal_forward_after_cached_positions_builds_none(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.assertIsNone(
                    causal_mask_unless_bottom_right(1, 4, 10, q_offset=6, dtype=dtype)
                )

    def test_float32_windowed_padded_and_softcapped_forwards_get_a_mask(self):
        half = dict(dtype=torch.bfloat16)
        for name, settings in (
            ("float32", dict(dtype=torch.float32)),
            (
                "window",
                dict(
                    local_size=3,
                    mask_function=sliding_window_causal_mask_function(3),
                    **half,
                ),
            ),
            (
                "padding",
                dict(attention_mask=torch.tensor([[False] + [True] * 9]), **half),
            ),
            (
                "softcap",
                dict(config=SimpleNamespace(attn_logit_softcapping=50.0), **half),
            ),
        ):
            with self.subTest(name):
                mask = causal_mask_unless_bottom_right(1, 4, 10, q_offset=6, **settings)
                self.assertIsNotNone(mask)


@suppress_logging_cls()
class TestMaskedPrefill(TestCase):

    def test_only_half_precision_on_grouped_attention_prefills_without_a_mask(self):
        config = LlamaConfig(hidden_size=64, num_attention_heads=4)
        for dtype in (torch.bfloat16, torch.float16):
            self.assertFalse(masked_prefill(config, True, dtype))
            self.assertTrue(masked_prefill(config, False, dtype))
        self.assertTrue(masked_prefill(config, True, torch.float32))

    def test_windowed_and_softcapped_models_keep_their_mask(self):
        windowed = MistralConfig(
            hidden_size=64, num_attention_heads=4, sliding_window=8
        )
        softcapped = Gemma2Config(
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
            attn_logit_softcapping=50.0,
        )
        for config in (windowed, softcapped):
            with self.subTest(model=config.model_type):
                self.assertTrue(masked_prefill(config, True, torch.bfloat16))


@suppress_logging_cls()
class TestUseGroupedAttention(TestCase):

    def _model(self, implementation):
        config = LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
        )
        return LlamaForCausalLM._from_config(config, attn_implementation=implementation)

    def test_an_sdpa_decoder_is_switched(self):
        model = self._model("sdpa")
        self.assertTrue(use_grouped_attention(model))
        self.assertEqual(model.config._attn_implementation, NAME)
        self.assertEqual(
            model.model.layers[0].self_attn.config._attn_implementation, NAME
        )

    def test_other_implementations_are_left_alone(self):
        model = self._model("eager")
        self.assertFalse(use_grouped_attention(model))
        self.assertEqual(model.config._attn_implementation, "eager")

    def test_the_switched_model_computes_what_sdpa_does(self):
        model = self._model("sdpa").eval()
        ids = torch.randint(3, 128, (1, 24))
        with torch.no_grad():
            want = model(input_ids=ids).logits
            use_grouped_attention(model)
            with patch.object(attention, "_LONG_CONTEXT", 1):
                cache = model(input_ids=ids[:, :20], use_cache=True).past_key_values
                got = model(input_ids=ids[:, 20:21], past_key_values=cache).logits
        torch.testing.assert_close(got[:, -1], want[:, 20], atol=1e-5, rtol=1e-4)
