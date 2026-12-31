# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import TestCase
from transformers import DynamicCache, Gemma3TextConfig, LlamaConfig, Phi3Config

from pace.llm.step.prefix import PrefixCache, interchangeable_length
from pace.utils.logging import suppress_logging_cls

SPLIT = (64, 64)
SMALL = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=128,
    max_position_embeddings=512,
)


def filled(length, layers=2):
    cache = DynamicCache()
    for layer in range(layers):
        keys = torch.arange(length, dtype=torch.float32).view(1, 1, length, 1)
        cache.update(keys, keys.clone(), layer)
    return cache


@suppress_logging_cls()
class TestPrefixCache(TestCase):

    def _kept(self, tokens, draft_tokens=None, split=SPLIT):
        cache = PrefixCache(enabled=True)
        draft_tokens = len(tokens) if draft_tokens is None else draft_tokens
        cache.keep(
            tokens,
            filled(len(tokens)),
            filled(draft_tokens) if draft_tokens else None,
            draft_tokens,
            split,
            positions=len(tokens),
        )
        return cache

    def test_a_prompt_extending_the_kept_tokens_takes_both_caches(self):
        cache = self._kept([5, 6, 7, 8])
        verify, verify_seen, draft, draft_seen, draft_cached = cache.take(
            [5, 6, 7, 8, 9, 10], SPLIT
        )
        self.assertEqual((verify_seen, draft_seen, draft_cached), (4, 4, 4))
        self.assertEqual(verify.get_seq_length(), 4)
        self.assertEqual(draft.get_seq_length(), 4)
        self.assertEqual(cache.cached_tokens, 0)

    def test_the_caches_are_cropped_to_the_shared_prefix(self):
        cache = self._kept([5, 6, 7, 8, 9])
        verify, verify_seen, draft, draft_seen, _ = cache.take([5, 6, 7, 1, 2], SPLIT)
        self.assertEqual((verify_seen, draft_seen), (3, 3))
        self.assertEqual(verify.get_seq_length(), 3)
        self.assertEqual(verify.layers[1].keys.flatten().tolist(), [0.0, 1.0, 2.0])
        self.assertEqual(draft.get_seq_length(), 3)

    def test_a_cropped_cache_lets_go_of_the_positions_it_dropped(self):
        cache = PrefixCache(enabled=True)
        cache.keep(
            list(range(100)), filled(100), filled(100), 100, SPLIT, positions=100
        )
        verify, _, draft, _, _ = cache.take(list(range(10)) + [500], SPLIT)
        for kept in (verify, draft):
            keys = kept.layers[0].keys
            self.assertEqual(keys.untyped_storage().nbytes(), keys.numel() * 4)

    def test_the_last_prompt_token_is_always_left_to_prefill(self):
        cache = self._kept([5, 6, 7, 8])
        _, verify_seen, _, draft_seen, _ = cache.take([5, 6, 7, 8], SPLIT)
        self.assertEqual((verify_seen, draft_seen), (3, 3))

    def test_an_unrelated_prompt_frees_the_kept_caches(self):
        cache = self._kept([5, 6, 7])
        self.assertEqual(cache.take([1, 2, 3], SPLIT), (None, 0, None, 0, 0))
        self.assertEqual(cache.cached_tokens, 0)
        self.assertEqual(cache.evictions, 1)

    def test_a_draft_cache_filled_under_another_split_is_dropped(self):
        cache = self._kept([5, 6, 7, 8])
        verify, verify_seen, draft, draft_seen, _ = cache.take(
            [5, 6, 7, 8, 9], (32, 64)
        )
        self.assertEqual(verify_seen, 4)
        self.assertEqual(verify.get_seq_length(), 4)
        self.assertEqual((draft, draft_seen), (None, 0))

    def test_a_shorter_draft_cache_is_reused_as_far_as_it_reaches(self):
        cache = self._kept([5, 6, 7, 8, 9], draft_tokens=2)
        _, verify_seen, draft, draft_seen, _ = cache.take([5, 6, 7, 8, 9, 1], SPLIT)
        self.assertEqual((verify_seen, draft_seen), (5, 2))
        self.assertEqual(draft.get_seq_length(), 2)

    def _kept_windowed(self):
        cache = PrefixCache(enabled=True)
        # 20 positions consumed, 8 entries held: the 2-entry sink, then positions 14 to 19.
        cache.keep(
            list(range(20)),
            filled(20),
            filled(8),
            20,
            SPLIT,
            positions=20,
            draft_entries=8,
            draft_sink=2,
        )
        return cache

    def test_a_windowed_draft_cache_is_kept_for_a_prompt_extending_it(self):
        cache = self._kept_windowed()
        _, verify_seen, draft, draft_seen, draft_cached = cache.take(
            list(range(20)) + [99], SPLIT
        )
        self.assertEqual((verify_seen, draft_seen, draft_cached), (20, 20, 8))
        self.assertEqual(draft.get_seq_length(), 8)

    def test_a_windowed_draft_cache_is_cut_inside_its_tail(self):
        cache = self._kept_windowed()
        _, verify_seen, draft, draft_seen, draft_cached = cache.take(
            list(range(17)) + [99], SPLIT
        )
        self.assertEqual((verify_seen, draft_seen, draft_cached), (17, 17, 5))
        self.assertEqual(draft.layers[0].keys.flatten().tolist(), [0, 1, 2, 3, 4])

    def test_a_windowed_draft_cache_cut_before_its_tail_keeps_the_sink(self):
        cache = self._kept_windowed()
        _, verify_seen, draft, draft_seen, draft_cached = cache.take(
            list(range(10)) + [99], SPLIT
        )
        self.assertEqual((verify_seen, draft_seen, draft_cached), (10, 2, 2))
        self.assertEqual(draft.get_seq_length(), 2)

    def test_without_a_draft_cache_only_the_verify_cache_is_taken(self):
        cache = self._kept([5, 6, 7], draft_tokens=0)
        verify, verify_seen, draft, draft_seen, _ = cache.take([5, 6, 7, 1], SPLIT)
        self.assertEqual((verify_seen, draft, draft_seen), (3, None, 0))
        self.assertIsNotNone(verify)

    def test_a_disabled_cache_keeps_nothing(self):
        cache = PrefixCache(enabled=False)
        cache.keep([5, 6, 7], filled(3), None, 0, SPLIT, positions=3)
        self.assertEqual(cache.cached_tokens, 0)
        self.assertEqual(cache.take([5, 6, 7, 8], SPLIT), (None, 0, None, 0, 0))

    def test_a_disabled_cache_counts_no_queries_as_the_pooled_caches_do(self):
        cache = PrefixCache(enabled=False)
        cache.take([5, 6, 7, 8], SPLIT)
        stats = cache.get_stats()["prefix_cache"]
        self.assertFalse(stats["prefix_cache_enabled"])
        self.assertEqual(stats["prefix_cache_queries"], 0)
        self.assertEqual(stats["prefix_cache_hit_rate"], 0.0)

    def test_pace_prefix_cache_turns_it_off(self):
        for value, enabled in (("0", False), ("1", True)):
            with self.subTest(value=value):
                with patch.dict(os.environ, {"PACE_PREFIX_CACHE": value}):
                    self.assertEqual(PrefixCache().enabled, enabled)
        with patch.dict(os.environ):
            os.environ.pop("PACE_PREFIX_CACHE", None)
            self.assertTrue(PrefixCache().enabled)

    def test_statistics_count_prompt_tokens_as_the_pooled_caches_do(self):
        cache = PrefixCache(enabled=True)
        cache.take([5, 6, 7, 8], SPLIT)
        cache.keep([5, 6, 7, 8, 9], filled(5), None, 0, SPLIT, positions=5)
        self.assertEqual(
            cache.get_stats()["prefix_cache"]["prefix_cache_cached_tokens"], 5
        )
        cache.take([5, 6, 7, 8, 9, 10, 11, 12], SPLIT)
        stats = cache.get_stats()["prefix_cache"]
        self.assertEqual(stats["prefix_cache_queries"], 12)
        self.assertEqual(stats["prefix_cache_hits"], 5)
        self.assertEqual(stats["prefix_cache_hit_rate"], round(5 / 12, 4))
        self.assertTrue(stats["prefix_cache_enabled"])
        self.assertEqual(stats["prefix_cache_total_inserts"], 1)
        self.assertEqual(stats["prefix_cache_cached_tokens"], 0)

    def test_clear_frees_the_kept_caches(self):
        cache = self._kept([5, 6, 7])
        cache.clear()
        self.assertEqual(cache.cached_tokens, 0)
        self.assertEqual(cache.take([5, 6, 7, 8], SPLIT), (None, 0, None, 0, 0))

    def test_a_request_whose_forwards_ran_past_the_limit_is_not_kept(self):
        cache = PrefixCache(enabled=True, max_positions=10)
        cache.keep([5, 6, 7], filled(3), None, 0, SPLIT, positions=11)
        self.assertEqual(cache.cached_tokens, 0)
        cache.keep([5, 6, 7], filled(3), None, 0, SPLIT, positions=10)
        self.assertEqual(cache.cached_tokens, 3)

    def test_a_prompt_past_the_limit_reuses_nothing(self):
        cache = PrefixCache(enabled=True, max_positions=6)
        cache.keep([5, 6, 7, 8], filled(4), None, 0, SPLIT, positions=6)
        self.assertEqual(
            cache.take([5, 6, 7, 8, 9, 10, 11], SPLIT), (None, 0, None, 0, 0)
        )
        self.assertEqual(cache.cached_tokens, 0)


@suppress_logging_cls()
class TestInterchangeableLength(TestCase):

    def test_rotary_frequencies_chosen_by_length_bound_it(self):
        longrope = Phi3Config(
            **SMALL,
            pad_token_id=0,
            original_max_position_embeddings=64,
            rope_parameters={
                "rope_type": "longrope",
                "short_factor": [1.0] * 8,
                "long_factor": [2.0] * 8,
                "original_max_position_embeddings": 64,
                "rope_theta": 10000.0,
            },
        )
        dynamic = LlamaConfig(
            **SMALL,
            rope_parameters={"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1e4},
        )
        self.assertEqual(interchangeable_length(longrope), 63)
        self.assertEqual(interchangeable_length(dynamic), 511)

    def test_fixed_rotary_frequencies_need_no_bound(self):
        llama3 = LlamaConfig(
            **SMALL,
            rope_parameters={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
                "rope_theta": 10000.0,
            },
        )
        for config in (LlamaConfig(**SMALL), llama3, Gemma3TextConfig(**SMALL)):
            with self.subTest(model=config.model_type):
                self.assertIsNone(interchangeable_length(config))
