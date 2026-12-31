# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import TestCase
from transformers import (
    AutoModelForCausalLM,
    DynamicCache,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
    Llama4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    OPTConfig,
)

from pace.llm.step.attention import grouped_attention_bytes
from pace.llm.step.budget import (
    _ALLOCATOR_SETTINGS,
    CHANNEL_ALIGNMENT,
    GIB,
    MASK_BYTES_PER_ENTRY,
    PREFILL_MASK_BYTES,
    PREFILL_PIECE_TOKENS,
    VRAM_RESERVE,
    align_channels,
    available_vram_bytes,
    ffn_layout,
    ffn_width,
    kv_bytes_per_token,
    masked_attention_bytes,
    model_memory,
    plan_split,
    prefill_activation_bytes,
    prefill_piece,
    prefill_piece_tokens,
    ratio_from_budget,
    resolve_split,
    use_expandable_segments,
)
from pace.utils.logging import suppress_logging_cls

TINY = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    max_position_embeddings=64,
)


def small_config(**overrides):
    settings = dict(
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        tie_word_embeddings=True,
    )
    settings.update(overrides)
    return LlamaConfig(**settings)


def gemma4_config(**overrides):
    """Full-attention layers with twice the head width and as many KV heads as the sliding ones."""
    settings = dict(
        TINY,
        head_dim=16,
        global_head_dim=32,
        attention_k_eq_v=True,
        num_global_key_value_heads=2,
        sliding_window=8,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
    )
    settings.update(overrides)
    return Gemma4TextConfig(**settings)


@suppress_logging_cls()
class TestExpandableSegments(TestCase):
    """The allocator setting is process-wide, so the call that makes it is checked rather than made."""

    def test_segments_are_made_expandable_unless_the_allocator_was_configured(self):
        unset = {name: "" for name in _ALLOCATOR_SETTINGS}
        with (
            patch.dict(os.environ, unset),
            patch(
                "torch._C._accelerator_getAllocatorSettings",
                create=True,
                return_value="",
            ),
            patch(
                "torch._C._accelerator_setAllocatorSettings", create=True
            ) as configure,
        ):
            use_expandable_segments()
        configure.assert_called_once_with("expandable_segments:True")
        # Settings made in code, which setting expandable segments would reset.
        with (
            patch.dict(os.environ, unset),
            patch(
                "torch._C._accelerator_getAllocatorSettings",
                create=True,
                return_value="max_split_size_mb:128",
            ),
            patch(
                "torch._C._accelerator_setAllocatorSettings", create=True
            ) as configure,
        ):
            use_expandable_segments()
        configure.assert_not_called()
        for name in _ALLOCATOR_SETTINGS:
            configured = dict(unset, **{name: "expandable_segments:False"})
            with self.subTest(variable=name), patch.dict(os.environ, configured):
                with patch(
                    "torch._C._accelerator_setAllocatorSettings", create=True
                ) as configure:
                    use_expandable_segments()
                configure.assert_not_called()


@suppress_logging_cls()
class TestFfnWidth(TestCase):

    def test_dense_llama4_layers_are_as_wide_as_intermediate_size_mlp(self):
        config = Llama4TextConfig(
            **TINY, intermediate_size_mlp=256, num_local_experts=0, moe_layers=[]
        )
        self.assertEqual(ffn_width(config), 256)
        self.assertEqual(ffn_width(LlamaConfig(**TINY)), 128)

    def test_a_width_per_layer_is_refused(self):
        # Gemma 3n lists one width per layer.
        with self.assertRaisesRegex(AssertionError, "FFN width per layer"):
            ffn_width(SimpleNamespace(intermediate_size=[128, 256]))

    def test_gemma4_doubles_the_ffn_of_layers_that_reuse_keys_and_values(self):
        config = gemma4_config(num_kv_shared_layers=2, use_double_wide_mlp=True)
        self.assertEqual(ffn_layout(config)[1], [128, 128, 256, 256])
        self.assertEqual(ffn_layout(gemma4_config())[1], [128] * 4)

    def test_the_ffn_is_counted_as_the_model_holds_it(self):
        opt = OPTConfig(
            hidden_size=64,
            ffn_dim=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=128,
            word_embed_proj_dim=64,
        )
        for name, config, ffn_names in (
            (
                "double-wide gemma4",
                gemma4_config(num_kv_shared_layers=2, use_double_wide_mlp=True),
                (".mlp.",),
            ),
            ("opt, biased and without a gate", opt, (".fc1.", ".fc2.")),
        ):
            with self.subTest(model=name):
                model = AutoModelForCausalLM.from_config(config)
                ffn_parameters = sum(
                    parameter.numel()
                    for key, parameter in model.named_parameters()
                    if any(part in key for part in ffn_names)
                )
                memory = model_memory(config, 64, dtype=torch.float32)
                self.assertEqual(memory.ffn, ffn_parameters * 4)


@suppress_logging_cls()
class TestModelMemory(TestCase):

    def test_components_sum_to_total(self):
        memory = model_memory(small_config(), max_seq_length=4096, workspace=GIB)
        self.assertEqual(
            memory.total,
            memory.attention
            + memory.embedding
            + memory.norm
            + memory.kv_cache
            + memory.activations
            + memory.workspace
            + memory.ffn
            + memory.ffn_activations,
        )
        self.assertEqual(memory.fixed, memory.total - memory.ffn_cost)

    def test_ffn_matches_three_projections(self):
        config = small_config()
        memory = model_memory(config, max_seq_length=1024)
        expected = (
            config.num_hidden_layers
            * 3
            * config.hidden_size
            * config.intermediate_size
            * 2
        )
        self.assertEqual(memory.ffn, expected)

    def test_untied_embeddings_cost_double(self):
        tied = model_memory(small_config(tie_word_embeddings=True), 1024)
        untied = model_memory(small_config(tie_word_embeddings=False), 1024)
        self.assertEqual(untied.embedding, 2 * tied.embedding)

    def test_kv_cache_scales_with_sequence_length(self):
        short = model_memory(small_config(), 1024)
        long = model_memory(small_config(), 4096)
        self.assertEqual(long.kv_cache, 4 * short.kv_cache)
        self.assertEqual(long.ffn, short.ffn)

    def test_float32_doubles_bfloat16(self):
        half = model_memory(small_config(), 1024, dtype=torch.bfloat16)
        full = model_memory(small_config(), 1024, dtype=torch.float32)
        self.assertEqual(full.total, 2 * half.total)

    def test_a_draft_cache_doubles_the_reservation(self):
        one = model_memory(small_config(), 1024)
        two = model_memory(small_config(), 1024, kv_caches=2)
        self.assertEqual(two.kv_cache, 2 * one.kv_cache)
        self.assertEqual(two.ffn, one.ffn)

    def test_prefill_pieces_shrink_as_the_mask_grows(self):
        self.assertEqual(prefill_piece_tokens(4096), PREFILL_PIECE_TOKENS)
        long = prefill_piece_tokens(262144)
        self.assertLess(long, PREFILL_PIECE_TOKENS)
        self.assertLessEqual(MASK_BYTES_PER_ENTRY * long * 262144, PREFILL_MASK_BYTES)
        self.assertEqual(prefill_piece_tokens(10**9), 512)

    def test_a_draft_window_caps_the_second_cache(self):
        one = model_memory(small_config(), 1024)
        windowed = model_memory(small_config(), 1024, kv_caches=2, draft_kv_window=256)
        wide = model_memory(small_config(), 1024, kv_caches=2, draft_kv_window=4096)
        self.assertEqual(windowed.kv_cache, one.kv_cache * 5 // 4)
        self.assertEqual(wide.kv_cache, 2 * one.kv_cache)

    def test_unnamed_weights_count_as_fixed(self):
        memory = model_memory(small_config(), 1024)
        named = memory.fixed
        memory.other = 3 * GIB
        self.assertEqual(memory.fixed, named + 3 * GIB)
        self.assertEqual(memory.total, memory.fixed + memory.ffn_cost)

    def test_prefill_activations_follow_the_sequence_and_the_gpu_share(self):
        config = small_config()
        short, long = model_memory(config, 1024), model_memory(config, 4096)
        self.assertEqual(long.activations, 4 * short.activations)
        self.assertEqual(long.ffn_activations, 4 * short.ffn_activations)
        # The FFN's part is the gate, up and product over every channel.
        self.assertEqual(short.ffn_activations, 1024 * 3 * 8192 * 2)
        self.assertEqual(
            prefill_activation_bytes(config, torch.bfloat16, 1024, 4096),
            short.activations + short.ffn_activations // 2,
        )

    def test_prefill_activations_stop_growing_at_one_piece(self):
        piece = model_memory(small_config(), PREFILL_PIECE_TOKENS)
        longer = model_memory(small_config(), 4 * PREFILL_PIECE_TOKENS)
        self.assertEqual(longer.activations, piece.activations)
        self.assertEqual(longer.kv_cache, 4 * piece.kv_cache)

    def test_a_prompt_that_runs_as_one_forward_keeps_all_of_its_activations(self):
        config, length = small_config(), 4 * PREFILL_PIECE_TOKENS
        pieces = model_memory(config, length)
        whole = model_memory(config, length, whole_prefill_beyond=4096)
        self.assertEqual(whole.activations, 4 * pieces.activations)
        self.assertEqual(whole.ffn_activations, 4 * pieces.ffn_activations)
        # A prompt no longer than that still runs in pieces.
        self.assertEqual(
            model_memory(config, 4096, whole_prefill_beyond=4096).activations,
            model_memory(config, 4096).activations,
        )

    def test_describe_names_unnamed_weights_only_when_present(self):
        memory = model_memory(small_config(), 1024)
        self.assertNotIn("other", memory.describe())
        memory.other = GIB
        self.assertIn("other 1.00 GiB", memory.describe())

    @torch.no_grad()
    def test_kv_bytes_match_what_a_cache_holds(self):
        tokens = 6
        for name, model in (
            ("llama", LlamaForCausalLM(LlamaConfig(**TINY))),
            ("gemma4", Gemma4ForCausalLM(gemma4_config())),
            (
                "gemma4 sharing keys and values",
                Gemma4ForCausalLM(gemma4_config(num_kv_shared_layers=2)),
            ),
        ):
            with self.subTest(model=name):
                cache = DynamicCache()
                model(
                    input_ids=torch.arange(3, 3 + tokens).unsqueeze(0),
                    past_key_values=cache,
                    use_cache=True,
                )
                held = sum(
                    tensor.numel() * tensor.element_size()
                    for layer in cache.layers
                    for tensor in (layer.keys, layer.values)
                )
                self.assertEqual(
                    kv_bytes_per_token(model.config, torch.float32), held // tokens
                )

    def test_the_widest_attention_layer_sets_the_prefill_peak(self):
        # One token: the hidden states, then 4 query and 2 KV heads at the full-attention layers' width of 32.
        self.assertEqual(
            prefill_activation_bytes(gemma4_config(), torch.bfloat16, 1, 0),
            (7 * 64 + 3 * (4 + 2) * 32) * 2,
        )

    def test_the_widest_attention_layer_sets_the_repeated_keys_and_values(self):
        # One query over one key: the mask entry, then a key and a value for each of 4 query heads at the width of 32.
        self.assertEqual(
            masked_attention_bytes(gemma4_config(), torch.bfloat16, 1, 1),
            MASK_BYTES_PER_ENTRY + 2 * 4 * 32 * 2,
        )


@suppress_logging_cls()
class TestRatioFromBudget(TestCase):

    def test_budget_covering_everything_gives_one(self):
        memory = model_memory(small_config(), 4096)
        self.assertEqual(ratio_from_budget(memory, memory.total * 2), 1.0)

    def test_budget_below_fixed_cost_gives_zero(self):
        memory = model_memory(small_config(), 4096)
        self.assertEqual(ratio_from_budget(memory, memory.fixed // 2), 0.0)

    def test_half_the_ffn_gives_half(self):
        memory = model_memory(small_config(), 4096)
        budget = memory.fixed + memory.ffn_cost // 2
        self.assertAlmostEqual(ratio_from_budget(memory, budget), 0.5, places=5)

    def test_unnamed_weights_take_room_from_the_prefix(self):
        memory = model_memory(small_config(), 4096)
        budget = memory.total
        self.assertEqual(ratio_from_budget(memory, budget), 1.0)
        memory.other = memory.ffn_cost // 2
        self.assertAlmostEqual(ratio_from_budget(memory, budget), 0.5, places=5)


@suppress_logging_cls()
class TestAlignChannels(TestCase):

    def test_residual_is_aligned(self):
        total = 8192
        for desired in (1, 63, 100, 4095, 6000, 8191):
            residual = total - align_channels(desired, total)
            self.assertEqual(residual % CHANNEL_ALIGNMENT, 0)

    def test_rounds_down_to_respect_the_budget(self):
        self.assertLessEqual(align_channels(6000, 8192), 6000)

    def test_full_residency_is_preserved(self):
        self.assertEqual(align_channels(8192, 8192), 8192)

    def test_clamps_out_of_range(self):
        self.assertEqual(align_channels(-5, 8192), 0)
        self.assertEqual(align_channels(99999, 8192), 8192)

    def test_tiny_ffn_falls_back_to_no_prefix(self):
        self.assertEqual(align_channels(16, 32), 0)


@suppress_logging_cls()
class TestResolveSplit(TestCase):

    def test_a_wider_block_keeps_the_same_share_of_its_channels(self):
        exact = resolve_split(8192, 0.5, align=False)
        self.assertEqual(exact.channels_for(8192), 4096)
        self.assertEqual(exact.channels_for(16384), 8192)
        aligned = resolve_split(8192, 0.7312)
        wide = aligned.channels_for(16384)
        self.assertEqual((16384 - wide) % CHANNEL_ALIGNMENT, 0)
        self.assertAlmostEqual(wide / 16384, aligned.ratio, delta=0.01)

    def test_explicit_ratio_is_honoured_after_alignment(self):
        split = resolve_split(8192, 0.75)
        self.assertEqual(split.gpu_channels, 6144)
        self.assertEqual(split.cpu_channels, 2048)
        self.assertTrue(split.packable)
        self.assertTrue(split.aligned)

    def test_derived_ratio_fits_the_budget(self):
        config = small_config()
        memory = model_memory(config, 4096)
        budget = memory.fixed + memory.ffn // 2
        split = resolve_split(8192, None, memory=memory, budget_bytes=budget)
        self.assertLessEqual(split.ratio, 0.5)
        self.assertTrue(split.packable)

    def test_budget_below_fixed_cost_is_rejected(self):
        config = small_config()
        memory = model_memory(config, 4096)
        with self.assertRaises(AssertionError):
            resolve_split(8192, None, memory=memory, budget_bytes=memory.fixed // 2)

    def test_an_ffn_too_narrow_to_align_reports_unpackable(self):
        split = resolve_split(32, 0.5)
        self.assertEqual(split.gpu_channels, 0)
        self.assertFalse(split.packable)

    def test_an_awkward_ratio_still_aligns_the_residual(self):
        split = resolve_split(8192, 0.7312)
        self.assertTrue(split.packable)
        self.assertLessEqual(split.ratio, 0.7312)

    def test_alignment_off_honours_the_exact_ratio(self):
        split = resolve_split(8192, 0.7312, align=False)
        self.assertEqual(split.gpu_channels, int(0.7312 * 8192))
        self.assertFalse(split.aligned)
        self.assertFalse(split.packable)

    def test_alignment_off_still_reports_the_requested_ratio(self):
        split = resolve_split(8192, 0.5, align=False)
        self.assertEqual(split.gpu_channels, 4096)
        self.assertTrue(split.packable)

    def test_an_explicit_ratio_outside_the_range_is_rejected(self):
        for ratio in (-0.1, 0.0, 1.5):
            for align in (True, False):
                with self.subTest(ratio=ratio, align=align):
                    with self.assertRaises(AssertionError):
                        resolve_split(8192, ratio, align=align)

    def test_describe_mentions_both_sides(self):
        text = resolve_split(8192, 0.75).describe()
        self.assertIn("6144", text)
        self.assertIn("2048", text)

    def test_generous_budget_reports_gibibytes(self):
        memory = model_memory(small_config(), 4096)
        self.assertGreater(memory.total / GIB, 0.0)


@suppress_logging_cls()
class TestPlanSplit(TestCase):
    """The single planning path the runtime and the planning tool share."""

    def _plan(self, **overrides):
        # About 2.6 GiB in full, so 1.5 GiB leaves part of the FFN on the CPU.
        settings = dict(
            config=small_config(),
            budget_bytes=int(1.5 * GIB),
            max_seq_length=4096,
            dtype=torch.bfloat16,
            speculation="auto",
        )
        settings.update(overrides)
        return plan_split(**settings)

    def test_the_split_is_solved_against_the_whole_budget(self):
        plan = self._plan()
        expected = resolve_split(
            8192, None, memory=plan.memory, budget_bytes=plan.budget_bytes
        )
        self.assertEqual(plan.split.gpu_channels, expected.gpu_channels)
        self.assertLessEqual(
            plan.memory.fixed + plan.split.ratio * plan.memory.ffn_cost,
            plan.budget_bytes,
        )

    def test_the_workspace_takes_room_from_the_prefix(self):
        measured = self._plan(workspace=GIB // 4)
        self.assertEqual(measured.memory.workspace, GIB // 4)
        self.assertLess(measured.split.gpu_channels, self._plan().split.gpu_channels)

    def test_speculation_reserves_a_draft_cache(self):
        drafting = self._plan(speculation="on")
        plain = self._plan(speculation="off")
        self.assertEqual(drafting.memory.kv_cache, 2 * plain.memory.kv_cache)
        self.assertGreater(plain.split.gpu_channels, drafting.split.gpu_channels)

    def test_loaded_weights_beyond_the_named_components_count_as_fixed(self):
        named = self._plan()
        itemsize = 2
        parameters = (
            named.memory.attention
            + named.memory.embedding
            + named.memory.norm
            + named.memory.ffn
        ) // itemsize + int(0.25 * GIB) // itemsize
        counted = self._plan(parameter_count=parameters)
        self.assertEqual(counted.memory.other, int(0.25 * GIB))
        self.assertLess(counted.split.gpu_channels, named.split.gpu_channels)

    def test_an_explicit_ratio_past_the_budget_is_kept_when_its_weights_fit(self):
        plan = self._plan(draft_ratio=0.25, align=False)
        self.assertGreater(
            plan.memory.fixed + 0.25 * plan.memory.ffn_cost, plan.budget_bytes
        )
        self.assertEqual(plan.split.gpu_channels, 2048)

    def test_an_explicit_ratio_whose_weights_do_not_fit_is_derived_instead(self):
        with patch("pace.llm.step.budget.PACE_LLM_WARNING") as warning:
            plan = self._plan(draft_ratio=0.5)
        self.assertGreater(plan.memory.installed(0.5), plan.budget_bytes)
        self.assertEqual(plan.split.gpu_channels, self._plan().split.gpu_channels)
        self.assertIn("derived from the budget", warning.call_args_list[0].args[0])

    def test_the_longest_sequence_is_searched_for_only_when_it_is_read(self):
        with patch("pace.llm.step.budget._longest_sequence", return_value=7) as search:
            plan = self._plan()
            search.assert_not_called()
            self.assertEqual(plan.longest_sequence, 7)
            self.assertEqual(plan.longest_sequence, 7)
        search.assert_called_once()

    def test_the_longest_sequence_is_where_the_fixed_cost_reaches_the_budget(self):
        for speculation, window in (("off", None), ("on", None), ("on", 2048)):
            with self.subTest(speculation=speculation, draft_kv_window=window):
                plan = self._plan(speculation=speculation, draft_kv_window=window)
                fixed = [
                    model_memory(
                        small_config(),
                        length,
                        kv_caches=1 if speculation == "off" else 2,
                        draft_kv_window=window,
                    ).fixed
                    for length in (plan.longest_sequence, plan.longest_sequence + 1)
                ]
                self.assertLess(fixed[0], plan.budget_bytes)
                self.assertGreaterEqual(fixed[1], plan.budget_bytes)

    def test_the_longest_sequence_holds_the_prefill_the_runtime_would_run(self):
        config = small_config()

        def held(plan, length, masked, whole_beyond):
            piece = min(length, prefill_piece(length, masked, whole_beyond))
            masks = (
                masked_attention_bytes(config, torch.bfloat16, piece, length)
                if masked
                else 0
            )
            return (
                plan.memory.installed(0.0)
                + model_memory(config, length, kv_caches=2).kv_cache
                + prefill_activation_bytes(config, torch.bfloat16, piece, 0)
                + masks
            )

        # The whole-prompt forward only costs more than a piece once the sequence is longer than one piece, so that case needs the larger budget.
        for masked, whole_beyond, budget in ((True, None, 1.5), (False, 4096, 6)):
            with self.subTest(masked_prefill=masked, whole_prefill_beyond=whole_beyond):
                plain = self._plan(budget_bytes=int(budget * GIB))
                plan = self._plan(
                    budget_bytes=int(budget * GIB),
                    masked_prefill=masked,
                    whole_prefill_beyond=whole_beyond,
                )
                longest = plan.longest_sequence
                self.assertLess(longest, plain.longest_sequence)
                self.assertLess(
                    held(plan, longest, masked, whole_beyond), plan.budget_bytes
                )
                self.assertGreaterEqual(
                    held(plan, longest + 1, masked, whole_beyond), plan.budget_bytes
                )

    def test_every_sequence_shorter_than_the_longest_also_fits(self):
        # With one KV head the caches are small. Past the length where masked pieces start to shrink, a prefill then needs less memory than a slightly shorter one.
        config = LlamaConfig(
            hidden_size=2048,
            intermediate_size=8192,
            num_hidden_layers=16,
            num_attention_heads=32,
            num_key_value_heads=1,
            vocab_size=32000,
        )
        installed = model_memory(config, 4096).installed(0.0)

        def held(length):
            piece = min(length, prefill_piece(length, True))
            return (
                installed
                + model_memory(config, length).kv_cache
                + prefill_activation_bytes(config, torch.bfloat16, piece, 0)
                + masked_attention_bytes(config, torch.bfloat16, piece, length)
            )

        turn = math.isqrt(PREFILL_MASK_BYTES // MASK_BYTES_PER_ENTRY)
        budget = held(turn) - 1
        self.assertLess(held(2 * turn), budget)
        plan = plan_split(
            config, budget, 4096, torch.bfloat16, "off", masked_prefill=True
        )
        self.assertLess(plan.longest_sequence, turn)
        self.assertLess(held(plan.longest_sequence), budget)

    def test_the_longest_sequence_holds_a_decode_rounds_workspace_too(self):
        # 16 query heads on one KV head. Beyond one prefill piece, grouped attention's scores are larger than a prefill's activations.
        config = LlamaConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=16,
            num_attention_heads=16,
            num_key_value_heads=1,
            vocab_size=32000,
        )
        queries = [1, 2, 4, 63]
        installed = model_memory(config, 4096).installed(0.0)

        def held(length):
            workspace = max(
                grouped_attention_bytes(config, count, length + max(queries))
                for count in queries
            )
            return (
                installed
                + model_memory(config, length, kv_caches=2).kv_cache
                + workspace
            )

        length = 3 * PREFILL_PIECE_TOKENS
        budget = held(length)
        # At that length a round's workspace is more than the prefill activations the plan counts.
        self.assertGreater(budget, model_memory(config, length, kv_caches=2).fixed)
        plain = plan_split(config, budget, 4096, torch.bfloat16, "on")
        plan = plan_split(
            config, budget, 4096, torch.bfloat16, "on", decode_queries=queries
        )
        self.assertLess(plan.longest_sequence, plain.longest_sequence)
        self.assertLess(held(plan.longest_sequence), budget)
        self.assertGreaterEqual(held(plan.longest_sequence + 1), budget)

    def test_a_budget_below_the_fixed_cost_is_refused_for_any_ratio(self):
        fixed = self._plan().memory.fixed
        for draft_ratio in (None, 0.5):
            with self.subTest(draft_ratio=draft_ratio):
                with self.assertRaises(AssertionError):
                    self._plan(budget_bytes=fixed // 2, draft_ratio=draft_ratio)

    def test_a_budget_that_cannot_hold_a_whole_prompt_forward_is_refused(self):
        # Past 4096 tokens the prompt runs as one forward. A plan that assumed pieces would not reserve its activations.
        settings = dict(
            max_seq_length=2 * PREFILL_PIECE_TOKENS,
            speculation="off",
            whole_prefill_beyond=4096,
        )
        config, length = small_config(), settings["max_seq_length"]
        fixed = model_memory(config, length, whole_prefill_beyond=4096).fixed
        in_pieces = model_memory(config, length).fixed
        self.assertGreater(fixed, in_pieces)
        with self.assertRaises(AssertionError):
            self._plan(budget_bytes=(fixed + in_pieces) // 2, **settings)
        plan = self._plan(budget_bytes=fixed + GIB, **settings)
        self.assertGreaterEqual(plan.longest_sequence, length)


@suppress_logging_cls()
class TestAvailableVram(TestCase):

    def test_the_default_budget_is_what_the_process_can_use_minus_the_reserve(self):
        with (
            patch("torch.cuda.mem_get_info", return_value=(20 * GIB, 32 * GIB)),
            patch("torch.cuda.memory_reserved", return_value=2 * GIB),
        ):
            self.assertEqual(available_vram_bytes(0), 22 * GIB - VRAM_RESERVE)
