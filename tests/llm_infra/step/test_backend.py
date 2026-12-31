# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import itertools
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

import torch
from pydantic import ValidationError
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.testing._internal.common_utils import TestCase
from transformers import (
    AutoModelForCausalLM,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
    GenerationConfig,
    Llama4TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from pace.llm import LLMModel, SamplingConfig
from pace.llm.attention import AttentionBackendType, KVCacheType
from pace.llm.configs import LLMOperatorType, OperatorConfig, PardSpecDecodeConfig
from pace.llm.generation import GenerationRequest, TerminationReason
from pace.llm.generation.config import resolve_generation_backend_config
from pace.llm.models import hf_utils
from pace.llm.models.model_utils import get_tokenizer
from pace.llm.ops import LLMBackendType
from pace.llm.step import StepGenerationBackend, StepGenerationBackendConfig, StepStats
from pace.llm.step import attention
from pace.llm.step.attention import grouped_attention_bytes
from pace.llm.step.budget import (
    masked_attention_bytes,
    plan_split,
    prefill_activation_bytes,
)
from pace.llm.step.support import supported_config
from pace.utils.device import gpu_available
from pace.utils.logging import suppress_logging_cls

VOCAB = 128
PROMPT = torch.tensor([[2, 5, 9, 17, 33, 64, 3, 71]])


def device_gives_the_budget(backend):
    """Pin the device's headroom to the plan, for tests that fake PyTorch's allocated memory."""
    return patch(
        "pace.llm.step.backend.available_vram_bytes",
        return_value=backend.plan.budget_bytes,
    )


def maskless_in_float32():
    """Let the float32 test models prefill without masks, the way half precision does. PyTorch then builds the mask itself, which is fine at this size."""
    return patch.object(attention, "_MASKLESS_DTYPES", (torch.float32,))


@suppress_logging_cls()
class TestStepStats(TestCase):

    def test_tokens_per_step_divides_committed_rather_than_returned_tokens(self):
        stats = StepStats(steps=4, committed=12, generated=10)
        self.assertEqual(stats.tokens_per_step, 3.0)

    def test_an_empty_run_reports_zero_rather_than_dividing(self):
        stats = StepStats()
        self.assertEqual(stats.tokens_per_step, 0.0)
        self.assertEqual(stats.decode_tokens_per_second, 0.0)

    def test_decode_throughput_leaves_out_the_prefill_token(self):
        self.assertEqual(
            StepStats(generated=11, decode_seconds=2.0).decode_tokens_per_second, 5.0
        )

    def test_describe_reports_fallback_eviction_and_reuse_only_when_they_happened(self):
        quiet = StepStats(steps=2, committed=6, generated=6).describe()
        self.assertNotIn("plain steps", quiet)
        self.assertNotIn("evictions", quiet)
        self.assertNotIn("reused", quiet)
        busy = StepStats(
            steps=3, committed=7, plain_steps=1, evictions=2, cached_prompt_tokens=40
        ).describe()
        self.assertIn("1 plain steps", busy)
        self.assertIn("2 evictions", busy)
        self.assertIn("40 prompt tokens reused", busy)


@suppress_logging_cls()
class TestStepGenerationBackendConfig(TestCase):

    def test_nonsense_is_rejected(self):
        for override in (
            {"draft_ratio": 0.0},
            {"draft_ratio": 1.5},
            {"tree_width": 0},
            {"tree_depth": 0},
            {"tree_mode": "bushy"},
            {"residual_backend": "cuda"},
            {"speculation": "maybe"},
            {"min_tokens_per_step": 0.5},
            {"speculation_window": 0},
            {"draft_kv_window": 2},
            {"vram_budget_gb": 0.0},
            {"vram_budget_gb": -1.0},
            {"max_seq_length": 0},
            {"cpu_threads": 0},
            {"gpu_index": -1},
            {"temperature": 0.6},
        ):
            with self.subTest(override=override), self.assertRaises(ValidationError):
                StepGenerationBackendConfig(**override)

    def test_pace_kernels_drive_alignment(self):
        config = StepGenerationBackendConfig()
        self.assertTrue(config.uses_pace_kernels(torch.bfloat16))
        with patch("torch.ops.pace.cpu_has_avx512fp16", return_value=True):
            self.assertTrue(config.uses_pace_kernels(torch.float16))
        with patch("torch.ops.pace.cpu_has_avx512fp16", return_value=False):
            self.assertFalse(config.uses_pace_kernels(torch.float16))
        self.assertFalse(config.uses_pace_kernels(torch.float32))
        self.assertFalse(
            StepGenerationBackendConfig(residual_backend="torch").uses_pace_kernels(
                torch.bfloat16
            )
        )

    def test_a_pace_residual_needs_bf16_or_fp16(self):
        pace = StepGenerationBackendConfig(residual_backend="pace")
        pace.check_residual_backend(torch.bfloat16)
        with patch("torch.ops.pace.cpu_has_avx512fp16", return_value=True):
            pace.check_residual_backend(torch.float16)
        with patch("torch.ops.pace.cpu_has_avx512fp16", return_value=False):
            with self.assertRaises(AssertionError):
                pace.check_residual_backend(torch.float16)
        StepGenerationBackendConfig(residual_backend="auto").check_residual_backend(
            torch.float32
        )
        with self.assertRaises(AssertionError):
            pace.check_residual_backend(torch.float32)

    def test_server_json_resolves_through_the_shared_registry(self):
        config = resolve_generation_backend_config(
            {"type": "step", "draft_ratio": 0.6, "tree_mode": "full"}
        )
        self.assertIsInstance(config, StepGenerationBackendConfig)
        self.assertEqual(config.draft_ratio, 0.6)
        self.assertEqual(config.model_dump(mode="json")["type"], "step")


def server_operator_config():
    """The operator config the engine builds when no op_config is given."""
    return OperatorConfig(
        **{
            LLMOperatorType.Norm: LLMBackendType.NATIVE,
            LLMOperatorType.QKVProjection: LLMBackendType.TPP,
            LLMOperatorType.Attention: AttentionBackendType.SLAB,
            LLMOperatorType.OutProjection: LLMBackendType.TPP,
            LLMOperatorType.MLP: LLMBackendType.TPP,
            LLMOperatorType.LMHead: LLMBackendType.NATIVE,
        }
    )


@suppress_logging_cls()
class TestSharedSettings(TestCase):
    """Every setting `LLMModel` and the server pass is either accepted or refused, never ignored."""

    def _check(self, **overrides):
        settings = dict(
            serving=False,
            dtype=torch.bfloat16,
            kv_cache_type=KVCacheType.SLAB_POOL,
            spec_config=None,
            opconfig=None,
            cache_kwargs=None,
        )
        settings.update(overrides)
        StepGenerationBackendConfig.check_shared_settings(**settings)

    def test_the_offline_defaults_are_accepted(self):
        self._check()

    def test_the_default_layout_for_each_dtype_is_accepted(self):
        for dtype, layout in (
            (torch.bfloat16, KVCacheType.SLAB_POOL),
            (torch.float32, KVCacheType.PAGED),
            (torch.float32, None),
        ):
            with self.subTest(dtype=dtype, layout=layout):
                self._check(dtype=dtype, kv_cache_type=layout)

    def test_what_the_server_passes_is_accepted(self):
        self._check(
            serving=True,
            opconfig=server_operator_config(),
            cache_kwargs={"dtype": torch.bfloat16},
        )

    def test_settings_with_nothing_to_act_on_are_refused(self):
        for override in (
            {"spec_config": PardSpecDecodeConfig(model_name_or_path="draft")},
            {"kv_cache_type": KVCacheType.PAGED},
            {"kv_cache_type": KVCacheType.DYNAMIC},
            {"dtype": torch.float32, "kv_cache_type": KVCacheType.SLAB_POOL},
            {"opconfig": OperatorConfig()},
            {"cache_kwargs": {"kv_cache_memory_gb": 4.0}},
            {"cache_kwargs": {"dtype": torch.float16}},
            {"eviction_config": object()},
        ):
            with self.subTest(override=override), self.assertRaises(AssertionError):
                self._check(**override)


def finalized(**settings):
    config = SamplingConfig(max_new_tokens=8, eos_token_id=[1], **settings)
    config.finalize()
    return config


@suppress_logging_cls()
class TestSamplingChecks(TestCase):

    def test_settings_applied_per_position_are_accepted(self):
        for settings in (
            {"do_sample": False},
            {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "min_p": 0.05},
            {"temperature": 0.6, "seed": 3},
            {"do_sample": False, "return_logprobs": True, "return_probs": True},
        ):
            with self.subTest(settings=settings):
                StepGenerationBackend._check_sampling(finalized(**settings))

    def test_settings_that_depend_on_each_candidates_history_are_refused(self):
        for settings in (
            {"repetition_penalty": 1.05},
            {"frequency_penalty": 0.5},
            {"min_new_tokens": 4},
            {"return_input_logprobs": True},
        ):
            with self.subTest(settings=settings), self.assertRaises(AssertionError):
                StepGenerationBackend._check_sampling(finalized(**settings))

    def test_only_settings_the_request_passed_survive(self):
        config = SamplingConfig(
            repetition_penalty=1.1, frequency_penalty=0.5, min_new_tokens=4
        )
        dropped = StepGenerationBackend._drop_inherited_settings(
            config, frozenset({"frequency_penalty"})
        )
        self.assertEqual(
            dropped, [("repetition_penalty", 1.1, 1.0), ("min_new_tokens", 4, 0)]
        )
        self.assertEqual(config.repetition_penalty, 1.0)
        self.assertEqual(config.min_new_tokens, 0)
        self.assertEqual(config.frequency_penalty, 0.5)


def greedy(max_new_tokens=32, **settings):
    return SamplingConfig(max_new_tokens=max_new_tokens, do_sample=False, **settings)


def word_tokenizer():
    vocab = {f"t{index}": index for index in range(VOCAB)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="t0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="t0",
        pad_token="t0",
        eos_token="t1",
        bos_token="t2",
    )


def huggingface_greedy(directory, max_new_tokens=32, prompt=PROMPT):
    reference = AutoModelForCausalLM.from_pretrained(
        directory, dtype=torch.float32
    ).cuda()
    generated = reference.generate(
        prompt.cuda(), max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=0
    )
    del reference
    torch.cuda.empty_cache()
    return generated[0, prompt.shape[1] :].cpu().tolist()


def sliding_window_models():
    """Random models whose sliding layers see 8 tokens, so generating after the 8-token prompt soon runs past the window."""
    small = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        max_position_embeddings=512,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
    )
    alternating = ["sliding_attention", "full_attention"] * 2
    return {
        "multimodal gemma4": lambda: Gemma4ForConditionalGeneration(
            Gemma4Config(
                text_config=Gemma4TextConfig(
                    **small,
                    head_dim=16,
                    global_head_dim=32,
                    attention_k_eq_v=True,
                    num_global_key_value_heads=1,
                    sliding_window=8,
                    layer_types=alternating,
                    num_kv_shared_layers=0,
                    hidden_size_per_layer_input=0,
                    use_bidirectional_attention="vision",
                )
            )
        ),
        "qwen3": lambda: Qwen3ForCausalLM(
            Qwen3Config(
                **small,
                head_dim=16,
                use_sliding_window=True,
                sliding_window=8,
                layer_types=alternating,
            )
        ),
        "mistral": lambda: MistralForCausalLM(MistralConfig(**small, sliding_window=8)),
    }


class RecordingStreamer:
    def __init__(self):
        self.puts = []

    def put(self, value):
        self.puts.append(value.reshape(-1).tolist())

    def end(self):
        pass


@unittest.skipUnless(gpu_available(), "STeP needs a GPU")
@suppress_logging_cls()
class TestStepGeneration(TestCase):
    """
    End to end on a tiny random Llama, in float32 so the split's reassociation cannot flip a greedy token.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.directory = tempfile.mkdtemp()
        torch.manual_seed(0)
        config = LlamaConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=VOCAB,
            max_position_embeddings=512,
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )
        LlamaForCausalLM(config).save_pretrained(cls.directory)
        word_tokenizer().save_pretrained(cls.directory)
        cls.expected = huggingface_greedy(cls.directory)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)
        super().tearDownClass()

    def _model(self, **settings):
        settings.setdefault("residual_backend", "torch")
        settings.setdefault("max_seq_length", 256)
        return LLMModel(
            self.directory,
            dtype=torch.float32,
            generation_backend_config=StepGenerationBackendConfig(**settings),
        )

    def _generated(self, model, sampling=None, streamer=None):
        output = model.generate(PROMPT, sampling or greedy(), text_streamer=streamer)
        return output, output.output_token_ids[0, PROMPT.shape[1] :].tolist()

    def test_greedy_output_matches_huggingface(self):
        for settings in (
            {"draft_ratio": 0.5, "speculation": "on"},
            {"draft_ratio": 0.5, "speculation": "off"},
            {"draft_ratio": 1.0, "speculation": "on", "tree_mode": "full"},
        ):
            with self.subTest(settings=settings):
                _, generated = self._generated(self._model(**settings))
                self.assertEqual(generated, self.expected)

    def test_grouped_attention_matches_huggingface(self):
        with patch("pace.llm.step.attention._LONG_CONTEXT", 1):
            for settings in (
                {"draft_ratio": 0.5, "speculation": "on"},
                {"draft_ratio": 0.5, "speculation": "off"},
                {
                    "draft_ratio": 0.5,
                    "speculation": "on",
                    "draft_kv_window": 12,
                    "draft_kv_sink": 2,
                },
            ):
                with self.subTest(settings=settings):
                    _, generated = self._generated(self._model(**settings))
                    self.assertEqual(generated, self.expected)

    def test_a_hub_id_is_checked_from_its_config_and_tokenizer_before_its_weights(self):
        order = []

        def checked(name):
            order.append(("config", name))
            return supported_config(self.directory)

        def tokenized(name, tokenizer_name=None):
            order.append(("tokenizer", name))
            return get_tokenizer(self.directory, tokenizer_name)

        def downloaded(name, **_):
            order.append(("weights", name))
            return self.directory

        with (
            tempfile.TemporaryDirectory() as cache,
            patch.multiple(
                hf_utils, snapshot_download=DEFAULT, hf_hub_download=DEFAULT
            ) as hub,
            patch.multiple(hf_utils.constants, HF_HUB_CACHE=cache, HF_HUB_OFFLINE=True),
            patch("pace.llm.step.backend.supported_config", side_effect=checked),
            patch("pace.llm.step.backend.get_tokenizer", side_effect=tokenized),
        ):
            hub["snapshot_download"].side_effect = downloaded
            model = LLMModel(
                "someone/any-architecture",
                dtype=torch.float32,
                generation_backend_config=StepGenerationBackendConfig(
                    draft_ratio=0.5, residual_backend="torch", max_seq_length=256
                ),
            )
        hub["hf_hub_download"].assert_not_called()
        self.assertEqual(
            order[:3],
            [
                ("config", "someone/any-architecture"),
                ("tokenizer", "someone/any-architecture"),
                ("weights", "someone/any-architecture"),
            ],
        )
        _, generated = self._generated(model)
        self.assertEqual(generated, self.expected)

    def test_a_hub_id_that_cannot_be_split_downloads_no_weights(self):
        with (
            patch.multiple(
                hf_utils, snapshot_download=DEFAULT, hf_hub_download=DEFAULT
            ) as hub,
            patch(
                "pace.llm.step.backend.supported_config",
                side_effect=AssertionError("routes to experts"),
            ),
        ):
            with self.assertRaisesRegex(AssertionError, "routes to experts"):
                LLMModel(
                    "someone/mixture-of-experts",
                    generation_backend_config=StepGenerationBackendConfig(
                        draft_ratio=0.5
                    ),
                )
        hub["snapshot_download"].assert_not_called()

    def test_the_whole_ffn_on_the_gpu_accepts_every_draft_token(self):
        output, _ = self._generated(
            self._model(draft_ratio=1.0, speculation="on", tree_depth=3)
        )
        stats = output.speculative_stats
        self.assertGreater(stats.steps, 0)
        self.assertEqual(stats.accepted_per_step, 3.0)
        self.assertEqual(stats.tokens_per_step, 4.0)
        self.assertEqual(stats.mean_accepted_tokens, 4.0)
        self.assertEqual(stats.generated, len(self.expected))

    def test_each_round_reaches_the_streamer_in_one_put(self):
        streamer = RecordingStreamer()
        output, generated = self._generated(
            self._model(draft_ratio=1.0, speculation="on", tree_depth=3),
            streamer=streamer,
        )
        prompt, first, *rounds = streamer.puts
        self.assertEqual(prompt, PROMPT.reshape(-1).tolist())
        self.assertEqual(first + [t for tokens in rounds for t in tokens], generated)
        self.assertEqual(len(rounds), output.speculative_stats.steps)
        # With the whole FFN on the GPU the draft is the full model, so every round before the last, which the length limit may cut, is three accepted tokens and the bonus.
        for tokens in rounds[:-1]:
            self.assertEqual(len(tokens), 4)

    def test_eviction_keeps_the_output_lossless(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        backend = model._backend
        # Prefill reads as empty, the first round one byte over the budget, and the rest as empty again.
        readings = itertools.chain(
            [0, backend.plan.budget_bytes + 1], itertools.repeat(0)
        )
        with (
            patch("torch.cuda.memory_allocated", side_effect=lambda *_: next(readings)),
            device_gives_the_budget(backend),
        ):
            output, generated = self._generated(model)
        self.assertEqual(output.speculative_stats.evictions, 1)
        self.assertLess(backend.blocks[0].gpu_channels, backend.split.gpu_channels)
        self.assertEqual(generated, self.expected)

    def test_a_prompt_makes_room_before_its_caches_are_built(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        backend = model._backend
        # One byte under the budget, so only the prompt's caches can push it over.
        with (
            patch(
                "torch.cuda.memory_allocated",
                return_value=backend.plan.budget_bytes - 1,
            ),
            device_gives_the_budget(backend),
        ):
            output, generated = self._generated(model)
        self.assertEqual(output.speculative_stats.evictions, 1)
        self.assertLess(backend.blocks[0].gpu_channels, backend.split.gpu_channels)
        self.assertEqual(generated, self.expected)

    def test_an_eviction_makes_room_for_the_sequence_to_double(self):
        backend = self._model(
            draft_ratio=0.5, speculation="off", max_seq_length=64
        )._backend
        block_bytes = sum(backend._block_channel_bytes) * 64
        # Short of max_seq_length the room is for max_seq_length; past it, for twice the length rather than all of max_new_tokens.
        for cached, max_new_tokens, room in ((40, 32, 64), (100, 1000, 200)):
            with self.subTest(cached=cached):
                backend.reset()
                state = SimpleNamespace(
                    prompt_length=8,
                    sampling_config=SimpleNamespace(max_new_tokens=max_new_tokens),
                    backend_state=SimpleNamespace(speculating=False, stats=StepStats()),
                )
                growth = (room - cached) * backend._kv_bytes_per_token
                moved = -(-(growth + 1) // block_bytes) * 64
                self.assertLess(moved, backend.split.gpu_channels)
                with (
                    patch(
                        "torch.cuda.memory_allocated",
                        return_value=backend.plan.budget_bytes + 1,
                    ),
                    device_gives_the_budget(backend),
                ):
                    backend._maybe_evict(state, cached)
                self.assertEqual(state.backend_state.stats.evictions, 1)
                self.assertEqual(
                    backend.blocks[0].gpu_channels, backend.split.gpu_channels - moved
                )

    def test_a_prefill_in_pieces_stays_lossless(self):
        for settings in (
            {"draft_ratio": 0.5, "speculation": "on"},
            {
                "draft_ratio": 0.5,
                "speculation": "on",
                "draft_kv_window": 6,
                "draft_kv_sink": 2,
            },
        ):
            with (
                self.subTest(**settings),
                patch("pace.llm.step.budget.PREFILL_PIECE_TOKENS", 3),
                maskless_in_float32(),
            ):
                _, generated = self._generated(self._model(**settings))
                self.assertEqual(generated, self.expected)

    def test_a_prefill_in_pieces_sizes_eviction_for_one_piece(self):
        with (
            patch("pace.llm.step.budget.PREFILL_PIECE_TOKENS", 3),
            maskless_in_float32(),
        ):
            model = self._model(draft_ratio=0.5, speculation="on")
            backend = model._backend
            with patch.object(
                backend, "_maybe_evict", wraps=backend._maybe_evict
            ) as check:
                self._generated(model)
        self.assertEqual(check.call_args_list[0].kwargs["forward_tokens"], 3)

    def test_a_float32_prefill_after_cached_positions_counts_its_mask(self):
        model = self._model(draft_ratio=0.5, speculation="off")
        backend = model._backend
        first, _ = self._generated(model)
        with patch.object(backend, "_maybe_evict", wraps=backend._maybe_evict) as check:
            second = model.generate(first.output_token_ids, greedy())
        length = first.output_token_ids.shape[1]
        new = length - second.speculative_stats.cached_prompt_tokens
        self.assertLess(new, length)
        activations = prefill_activation_bytes(
            backend.model_config,
            torch.float32,
            new,
            max(block.gpu_channels for block in backend.blocks),
        )
        self.assertEqual(
            check.call_args_list[0].kwargs["transient_bytes"] - activations,
            masked_attention_bytes(backend.model_config, torch.float32, new, length),
        )

    def test_every_grouped_attention_forward_has_room_made_for_it(self):
        attend = attention._attend
        # The full tree's verify takes 63 queries, one short of grouped attention's limit.
        for tree in ({}, {"tree_width": 2, "tree_depth": 5, "tree_mode": "full"}):
            with self.subTest(**tree):
                model = self._model(draft_ratio=0.5, speculation="on", **tree)
                backend = model._backend
                evict = backend._maybe_evict
                events = []

                def attended(query, key, value, mask, scale):
                    events.append((query.shape[2], key.shape[2]))
                    return attend(query, key, value, mask, scale)

                def checked(state, tokens, **room):
                    events.append(room.get("transient_bytes", 0))
                    return evict(state, tokens, **room)

                with (
                    patch("pace.llm.step.attention._LONG_CONTEXT", 1),
                    patch("pace.llm.step.attention._attend", side_effect=attended),
                    patch.object(backend, "_maybe_evict", side_effect=checked),
                ):
                    first, _ = self._generated(model)
                    # Repeating the first request leaves only its last tokens to prefill, over the cache it kept.
                    model.generate(first.output_token_ids, greedy())
                    room, forwards = 0, 0
                    for event in events:
                        if isinstance(event, int):
                            room = event
                            continue
                        queries, positions = event
                        needed = grouped_attention_bytes(
                            backend.model_config, queries, positions
                        )
                        self.assertLessEqual(needed, room)
                        forwards += 1
                self.assertGreater(forwards, 0)

    def test_the_plan_gets_the_forward_sizes_of_a_decode_round(self):
        for speculation, queries in (("on", [1, 2, 3, 4, 3, 6, 16]), ("off", [1])):
            with (
                self.subTest(speculation=speculation),
                patch("pace.llm.step.backend.plan_split", wraps=plan_split) as planned,
            ):
                self._model(draft_ratio=0.5, speculation=speculation)
                self.assertEqual(
                    list(planned.call_args.kwargs["decode_queries"]), queries
                )

    def test_without_grouped_attention_no_round_workspace_is_planned(self):
        with (
            patch("pace.llm.step.backend.use_grouped_attention", return_value=False),
            patch("pace.llm.step.backend.plan_split", wraps=plan_split) as planned,
        ):
            self._model(draft_ratio=0.5, speculation="on")
        self.assertEqual(list(planned.call_args.kwargs["decode_queries"]), [])

    def test_the_runtime_never_searches_for_the_longest_sequence(self):
        with patch("pace.llm.step.budget._longest_sequence") as search:
            self._generated(self._model(draft_ratio=0.5, speculation="on"))
        search.assert_not_called()

    def test_memory_held_outside_pytorch_counts_against_the_budget(self):
        backend = self._model(draft_ratio=0.5, speculation="off")._backend
        state = SimpleNamespace(
            prompt_length=8,
            sampling_config=SimpleNamespace(max_new_tokens=1),
            backend_state=SimpleNamespace(speculating=False, stats=StepStats()),
        )
        # Within the plan by PyTorch's count, but the device can give one block less than the plan assumed.
        with (
            patch(
                "torch.cuda.memory_allocated",
                return_value=backend.plan.budget_bytes - 1,
            ),
            patch(
                "pace.llm.step.backend.available_vram_bytes",
                return_value=backend.plan.budget_bytes
                - sum(backend._block_channel_bytes) * 64,
            ),
        ):
            backend._maybe_evict(state, 8)
        self.assertEqual(state.backend_state.stats.evictions, 1)
        self.assertLess(backend.blocks[0].gpu_channels, backend.split.gpu_channels)

    def test_a_prefill_eviction_counts_the_activations_each_block_frees(self):
        backend = self._model(draft_ratio=0.5, speculation="off")._backend
        block_bytes = sum(backend._block_channel_bytes) * 64
        state = SimpleNamespace(
            prompt_length=256,
            sampling_config=SimpleNamespace(max_new_tokens=1),
            backend_state=SimpleNamespace(speculating=False, stats=StepStats()),
        )
        # In this model a block in a forward over 256 tokens frees as many activation bytes as weight bytes, so one clears an excess of one and a half. Over the last 8 of the 256, the rest reused, it takes two.
        for forward_tokens, moved in ((256, 64), (8, 128)):
            with self.subTest(forward_tokens=forward_tokens):
                backend.reset()
                with (
                    patch(
                        "torch.cuda.memory_allocated",
                        return_value=backend.plan.budget_bytes,
                    ),
                    device_gives_the_budget(backend),
                ):
                    backend._maybe_evict(
                        state,
                        256,
                        transient_bytes=block_bytes * 3 // 2,
                        forward_tokens=forward_tokens,
                    )
                self.assertEqual(
                    backend.blocks[0].gpu_channels, backend.split.gpu_channels - moved
                )

    def test_an_eviction_takes_from_the_wider_prefixes_what_a_narrower_one_lacks(self):
        state = SimpleNamespace(
            prompt_length=8,
            sampling_config=SimpleNamespace(max_new_tokens=1),
            backend_state=SimpleNamespace(speculating=False, stats=StepStats()),
        )
        # Over by 200 channels with 64 and 256 held, which takes three aligned blocks; over by 65 with nothing in the first prefix, which takes two.
        for narrow, over, left in ((64, 200, 64), (0, 65, 128)):
            with self.subTest(narrow=narrow):
                backend = self._model(draft_ratio=1.0, speculation="off")._backend
                first, second = backend.blocks
                first.evict(first.gpu_channels - narrow)
                state.backend_state.stats = StepStats()
                excess = over * backend._block_channel_bytes[1]
                with (
                    patch(
                        "torch.cuda.memory_allocated",
                        return_value=backend.plan.budget_bytes + excess,
                    ),
                    device_gives_the_budget(backend),
                ):
                    backend._maybe_evict(state, backend.config.max_seq_length)
                self.assertEqual(state.backend_state.stats.evictions, 1)
                self.assertEqual((first.gpu_channels, second.gpu_channels), (0, left))

    def test_a_prefill_counts_the_activations_of_the_widest_prefix(self):
        model = self._model(draft_ratio=0.5, speculation="off")
        backend = model._backend
        backend.blocks[0].evict(64)
        with patch.object(backend, "_maybe_evict", wraps=backend._maybe_evict) as check:
            self._generated(model)
        widest = max(block.gpu_channels for block in backend.blocks)
        self.assertEqual(
            check.call_args_list[0].kwargs["transient_bytes"],
            prefill_activation_bytes(
                backend.model_config, torch.float32, PROMPT.shape[1], widest
            ),
        )

    def test_a_tokenizer_past_the_embedding_is_refused_before_the_weights_resolve(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        shutil.copy(f"{self.directory}/config.json", directory)
        tokenizer = word_tokenizer()
        tokenizer.add_tokens([f"extra{index}" for index in range(VOCAB)])
        tokenizer.save_pretrained(directory)
        with (
            patch("pace.llm.step.backend.resolve_model_path") as resolve,
            self.assertRaisesRegex(AssertionError, "index past the embedding"),
        ):
            LLMModel(
                directory,
                dtype=torch.float32,
                generation_backend_config=StepGenerationBackendConfig(
                    residual_backend="torch"
                ),
            )
        resolve.assert_not_called()

    def test_chunked_attention_refuses_a_draft_window_before_the_weights_resolve(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        Llama4TextConfig(
            hidden_size=128,
            intermediate_size_mlp=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=VOCAB,
            num_local_experts=0,
            moe_layers=[],
            interleave_moe_layer_step=0,
            attention_chunk_size=16,
        ).save_pretrained(directory)
        with (
            patch("pace.llm.step.backend.resolve_model_path") as resolve,
            self.assertRaisesRegex(AssertionError, "chunked attention"),
        ):
            LLMModel(
                directory,
                dtype=torch.float32,
                generation_backend_config=StepGenerationBackendConfig(
                    residual_backend="torch", draft_kv_window=12, draft_kv_sink=2
                ),
            )
        resolve.assert_not_called()

    def test_an_explicit_budget_is_capped_at_what_the_device_can_give(self):
        backend = self._model(draft_ratio=0.5, vram_budget_gb=1e6)._backend
        self.assertLess(backend.plan.budget_bytes, torch.cuda.mem_get_info()[1])

    def test_reset_restores_the_planned_split_and_frees_the_kept_caches(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        backend = model._backend
        planned = backend.split.gpu_channels
        self._generated(model)
        backend.reset()
        self.assertGreater(backend.cache_backend.cached_tokens, 0)
        for block in backend.blocks:
            block.evict(64)
        self.assertEqual(backend.blocks[0].gpu_channels, planned - 64)
        backend.reset()
        self.assertEqual(
            [block.gpu_channels for block in backend.blocks],
            [planned] * len(backend.blocks),
        )
        self.assertEqual(backend.cache_backend.cached_tokens, 0)
        _, generated = self._generated(model)
        self.assertEqual(generated, self.expected)

    def test_reset_between_requests_starts_each_from_the_plan(self):
        model = self._model(
            draft_ratio=0.5, speculation="on", reset_between_requests=True
        )
        backend = model._backend
        for block in backend.blocks:
            block.evict(64)
        self._generated(model)
        self.assertEqual(backend.blocks[0].gpu_channels, backend.split.gpu_channels)

    def test_the_auto_fallback_persists_until_reset(self):
        # No round can reach five tokens with a depth of three, so auto always gives up.
        model = self._model(
            draft_ratio=0.5,
            speculation="auto",
            min_tokens_per_step=5.0,
            speculation_window=1,
        )
        backend = model._backend
        first, generated = self._generated(model)
        self.assertIsNotNone(first.speculative_stats.speculation_stopped_at)
        self.assertTrue(backend.speculation_abandoned)
        self.assertEqual(generated, self.expected)

        second, _ = self._generated(model)
        self.assertEqual(
            second.speculative_stats.plain_steps, second.speculative_stats.steps
        )

        backend.reset()
        third, _ = self._generated(model)
        self.assertIsNotNone(third.speculative_stats.speculation_stopped_at)

    def test_auto_does_not_draft_with_the_whole_ffn_on_the_gpu(self):
        output, generated = self._generated(
            self._model(draft_ratio=1.0, speculation="auto")
        )
        stats = output.speculative_stats
        self.assertEqual(stats.plain_steps, stats.steps)
        self.assertEqual(stats.proposed, 0)
        self.assertEqual(generated, self.expected)

    def test_auto_drafts_once_an_eviction_puts_channels_on_the_cpu(self):
        model = self._model(draft_ratio=1.0, speculation="auto")
        backend = model._backend
        # Prefill reads as empty, the first round one byte over the budget, and the rest as empty again.
        readings = itertools.chain(
            [0, backend.plan.budget_bytes + 1], itertools.repeat(0)
        )
        with (
            patch("torch.cuda.memory_allocated", side_effect=lambda *_: next(readings)),
            device_gives_the_budget(backend),
        ):
            first, _ = self._generated(model)
        self.assertEqual(first.speculative_stats.evictions, 1)
        self.assertEqual(first.speculative_stats.proposed, 0)

        second, generated = self._generated(model)
        self.assertGreater(second.speculative_stats.proposed, 0)
        self.assertEqual(generated, self.expected)

    def test_a_batch_is_refused(self):
        with self.assertRaises(AssertionError):
            self._model(draft_ratio=0.5).generate(torch.cat([PROMPT, PROMPT]), greedy())

    def test_a_tree_wider_than_the_vocabulary_is_refused(self):
        with self.assertRaises(AssertionError):
            self._model(draft_ratio=0.5, tree_width=VOCAB + 1)

    def test_a_pace_residual_in_float32_is_refused_before_loading(self):
        with patch("pace.llm.step.backend.load_model") as load:
            with self.assertRaises(AssertionError):
                self._model(residual_backend="pace")
        load.assert_not_called()

    def test_a_second_request_waits_for_the_first(self):
        backend = self._model(draft_ratio=0.5)._backend

        def request(name):
            return backend.create_request(
                GenerationRequest(
                    request_id=name, input_ids=PROMPT, sampling_config=greedy()
                )
            )

        first = request("first")
        with self.assertRaises(AssertionError):
            request("second")
        backend.release(first, TerminationReason.CANCELLED)
        backend.release(request("second"), TerminationReason.CANCELLED)

    def test_unsupported_sampling_is_refused_before_anything_runs(self):
        model = self._model(draft_ratio=0.5)
        with self.assertRaises(AssertionError):
            model.generate(PROMPT, greedy(repetition_penalty=1.1))
        _, generated = self._generated(model)
        self.assertEqual(generated, self.expected)

    def test_a_penalty_the_checkpoint_sets_is_switched_off_with_one_warning(self):
        directory = tempfile.mkdtemp()
        try:
            shutil.copytree(self.directory, directory, dirs_exist_ok=True)
            GenerationConfig(
                bos_token_id=2, eos_token_id=1, pad_token_id=0, repetition_penalty=1.1
            ).save_pretrained(directory)
            model = LLMModel(
                directory,
                dtype=torch.float32,
                generation_backend_config=StepGenerationBackendConfig(
                    draft_ratio=0.5,
                    speculation="on",
                    residual_backend="torch",
                    max_seq_length=256,
                ),
            )
            with patch("pace.llm.step.backend.PACE_LLM_WARNING") as warning:
                for _ in range(2):
                    _, generated = self._generated(model)
                    self.assertEqual(generated, self.expected)
            self.assertEqual(warning.call_count, 1)
            self.assertIn("repetition_penalty=1.1", warning.call_args.args[0])
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def test_seeded_sampling_is_reproducible(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        sampling = SamplingConfig(
            max_new_tokens=24, do_sample=True, temperature=0.8, seed=7
        )
        _, first = self._generated(model, sampling)
        _, second = self._generated(model, sampling)
        self.assertEqual(first, second)

    def test_logprobs_cover_every_generated_token(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        output, generated = self._generated(model, greedy(return_logprobs=True))
        self.assertEqual(output.logprobs.shape, (1, len(generated) * VOCAB))
        rows = output.logprobs.reshape(len(generated), VOCAB)
        self.assertEqual(rows.argmax(dim=-1).tolist(), generated)

    def test_a_trimmed_round_leaves_the_last_kept_token_for_the_next(self):
        backend = self._model(draft_ratio=1.0, speculation="on")._backend
        state = backend.create_request(
            GenerationRequest(
                request_id="trimmed",
                input_ids=PROMPT,
                sampling_config=greedy(max_new_tokens=3),
            )
        )
        state.defer_release = True
        backend.prefill([state])
        backend.decode([state])
        request = state.backend_state
        self.assertEqual(state.generated_count, 3)
        self.assertEqual(request.verify_seen, state.token_count - 1)
        self.assertEqual(request.verify_cache.get_seq_length(), state.token_count - 1)
        backend.release(state, TerminationReason.COMPLETED)

    def _follow_up(self, model, first):
        follow_up = torch.cat(
            [first.output_token_ids, torch.tensor([[40, 41, 42]])], dim=1
        )
        return follow_up, model.generate(follow_up, greedy())

    def _fresh(self, prompt, **settings):
        return self._model(**settings).generate(prompt, greedy()).output_token_ids

    def test_a_follow_up_prefills_only_what_it_adds(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        first, generated = self._generated(model)
        self.assertEqual(generated, self.expected)
        self.assertEqual(first.speculative_stats.cached_prompt_tokens, 0)
        follow_up, second = self._follow_up(model, first)
        self.assertEqual(
            second.speculative_stats.cached_prompt_tokens,
            first.output_token_ids.shape[1] - 1,
        )
        self.assertEqual(
            second.output_token_ids.tolist(),
            self._fresh(follow_up, draft_ratio=0.5, speculation="on").tolist(),
        )

    def test_an_eviction_between_requests_keeps_the_follow_up_lossless(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        first, _ = self._generated(model)
        for block in model._backend.blocks:
            block.evict(64)
        follow_up, second = self._follow_up(model, first)
        self.assertGreater(second.speculative_stats.cached_prompt_tokens, 0)
        self.assertEqual(
            second.output_token_ids.tolist(),
            self._fresh(follow_up, draft_ratio=0.5, speculation="on").tolist(),
        )

    def test_after_an_eviction_only_the_verify_cache_is_kept(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        backend = model._backend
        readings = itertools.chain(
            [0, backend.plan.budget_bytes + 1], itertools.repeat(0)
        )
        with (
            patch("torch.cuda.memory_allocated", side_effect=lambda *_: next(readings)),
            device_gives_the_budget(backend),
        ):
            output, _ = self._generated(model)
        self.assertEqual(output.speculative_stats.evictions, 1)
        kept = backend.cache_backend._kept
        self.assertIsNotNone(kept.verify_cache)
        self.assertIsNone(kept.draft_cache)

    def test_a_windowed_draft_cache_is_kept_and_the_follow_up_stays_lossless(self):
        settings = dict(
            draft_ratio=0.5, speculation="on", draft_kv_window=12, draft_kv_sink=2
        )
        model = self._model(**settings)
        first, _ = self._generated(model)
        kept = model._backend.cache_backend._kept
        self.assertIsNotNone(kept.draft_cache)
        self.assertLess(kept.draft_entries, kept.draft_tokens)
        follow_up, second = self._follow_up(model, first)
        self.assertEqual(
            second.speculative_stats.cached_prompt_tokens,
            first.output_token_ids.shape[1] - 1,
        )
        # Trimmed to the window as each round starts, so it ends at most one round's accepted path and bonus past it.
        self.assertLessEqual(
            model._backend.cache_backend._kept.draft_entries,
            12 + model._backend.config.tree_depth + 1,
        )
        for fresh in (settings, dict(draft_ratio=0.5, speculation="on")):
            with self.subTest(**fresh):
                self.assertEqual(
                    second.output_token_ids.tolist(),
                    self._fresh(follow_up, **fresh).tolist(),
                )

    def test_a_follow_up_past_a_window_without_a_sink_refills_the_draft(self):
        settings = dict(
            draft_ratio=0.5, speculation="on", draft_kv_window=12, draft_kv_sink=0
        )
        model = self._model(**settings)
        first, _ = self._generated(model)
        # More new tokens than the window, so none of the kept draft entries stay in it.
        follow_up = torch.cat(
            [first.output_token_ids, torch.arange(40, 56).unsqueeze(0)], dim=1
        )
        second = model.generate(follow_up, greedy())
        self.assertGreater(second.speculative_stats.cached_prompt_tokens, 0)
        self.assertEqual(
            second.output_token_ids.tolist(),
            self._fresh(follow_up, **settings).tolist(),
        )

    def test_a_cancelled_request_is_kept_and_a_failed_one_is_not(self):
        backend = self._model(draft_ratio=0.5)._backend
        for reason, kept in (
            (TerminationReason.CANCELLED, PROMPT.shape[1]),
            (TerminationReason.ERROR, 0),
        ):
            with self.subTest(reason=reason):
                backend.cache_backend.clear()
                state = backend.create_request(
                    GenerationRequest(
                        request_id=str(reason),
                        input_ids=PROMPT,
                        sampling_config=greedy(),
                    )
                )
                backend.prefill([state])
                backend.release(state, reason)
                self.assertEqual(backend.cache_backend.cached_tokens, kept)

    def test_prefix_statistics_count_every_prompt_token_and_the_reused_ones(self):
        model = self._model(draft_ratio=0.5, speculation="on")
        first, _ = self._generated(model)
        follow_up, second = self._follow_up(model, first)
        stats = model._backend.cache_backend.get_stats()["prefix_cache"]
        self.assertEqual(
            stats["prefix_cache_queries"], PROMPT.shape[1] + follow_up.shape[1]
        )
        self.assertEqual(
            stats["prefix_cache_hits"], second.speculative_stats.cached_prompt_tokens
        )


@unittest.skipUnless(gpu_available(), "STeP needs a GPU")
@suppress_logging_cls()
class TestPrefixReuseWithLongRope(TestCase):
    """
    Phi-3's long-context rotary scaling picks its frequencies by the length of each forward, so a cache filled by shorter forwards only matches a fresh prefill within the original context.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.directory = tempfile.mkdtemp()
        torch.manual_seed(0)
        config = Phi3Config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=VOCAB,
            max_position_embeddings=512,
            original_max_position_embeddings=48,
            rope_parameters={
                "rope_type": "longrope",
                "short_factor": [1.0] * 16,
                "long_factor": [4.0] * 16,
                "original_max_position_embeddings": 48,
                "rope_theta": 10000.0,
            },
            bos_token_id=2,
            eos_token_id=1,
            pad_token_id=0,
        )
        Phi3ForCausalLM(config).save_pretrained(cls.directory)
        word_tokenizer().save_pretrained(cls.directory)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)
        super().tearDownClass()

    def _turns(self, new_tokens):
        model = LLMModel(
            self.directory,
            dtype=torch.float32,
            generation_backend_config=StepGenerationBackendConfig(
                draft_ratio=0.5, residual_backend="torch", max_seq_length=256
            ),
        )
        first = model.generate(PROMPT, greedy(new_tokens))
        follow_up = torch.cat(
            [first.output_token_ids, torch.tensor([[40, 41, 42]])], dim=1
        )
        second = model.generate(follow_up, greedy(8))
        model._backend.cache_backend.clear()
        fresh = model.generate(follow_up, greedy(8))
        return first, second, fresh

    def test_caches_within_the_original_context_are_reused(self):
        first, second, fresh = self._turns(new_tokens=24)
        self.assertLess(first.output_token_ids.shape[1] + 3, 48)
        self.assertEqual(
            second.speculative_stats.cached_prompt_tokens,
            first.output_token_ids.shape[1] - 1,
        )
        self.assertEqual(
            second.output_token_ids.tolist(), fresh.output_token_ids.tolist()
        )

    def test_a_request_that_ran_past_it_is_not_reused(self):
        first, second, _ = self._turns(new_tokens=60)
        self.assertGreater(first.output_token_ids.shape[1], 48)
        self.assertEqual(second.speculative_stats.cached_prompt_tokens, 0)

    def test_a_prompt_past_it_prefills_as_one_forward(self):
        prompt = torch.arange(3, 63).unsqueeze(0)
        expected = huggingface_greedy(self.directory, 8, prompt)
        model = LLMModel(
            self.directory,
            dtype=torch.float32,
            generation_backend_config=StepGenerationBackendConfig(
                draft_ratio=0.5, residual_backend="torch", max_seq_length=256
            ),
        )
        backend = model._backend
        with (
            patch("pace.llm.step.budget.PREFILL_PIECE_TOKENS", 16),
            patch.object(backend, "_maybe_evict", wraps=backend._maybe_evict) as check,
        ):
            output = model.generate(prompt, greedy(8))
        self.assertEqual(check.call_args_list[0].kwargs["forward_tokens"], 60)
        self.assertEqual(output.output_token_ids[0, 60:].tolist(), expected)


@unittest.skipUnless(gpu_available(), "STeP needs a GPU")
@suppress_logging_cls()
class TestSlidingWindowGeneration(TestCase):
    """
    End to end on tiny random sliding-window models in float32, generating well past the window.
    """

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.directory = tempfile.mkdtemp()
        cls.models = {}
        for index, (name, build) in enumerate(sliding_window_models().items()):
            path = f"{cls.directory}/{index}"
            torch.manual_seed(0)
            build().save_pretrained(path)
            word_tokenizer().save_pretrained(path)
            cls.models[name] = (path, huggingface_greedy(path))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)
        super().tearDownClass()

    def _generated(self, path, **settings):
        model = LLMModel(
            path,
            dtype=torch.float32,
            generation_backend_config=StepGenerationBackendConfig(
                residual_backend="torch", max_seq_length=256, **settings
            ),
        )
        output = model.generate(PROMPT, greedy())
        return output, output.output_token_ids[0, PROMPT.shape[1] :].tolist()

    def test_greedy_output_matches_huggingface(self):
        for name, (path, expected) in self.models.items():
            for settings in (
                {"draft_ratio": 0.5, "speculation": "on"},
                {"draft_ratio": 0.5, "speculation": "off"},
                {
                    "draft_ratio": 0.5,
                    "speculation": "on",
                    "draft_kv_window": 12,
                    "draft_kv_sink": 2,
                },
            ):
                with self.subTest(model=name, settings=settings):
                    _, generated = self._generated(path, **settings)
                    self.assertEqual(generated, expected)

    def test_the_whole_ffn_on_the_gpu_accepts_every_draft_token(self):
        for name, (path, expected) in self.models.items():
            with self.subTest(model=name):
                output, generated = self._generated(
                    path, draft_ratio=1.0, speculation="on", tree_depth=3
                )
                self.assertEqual(generated, expected)
                self.assertEqual(output.speculative_stats.accepted_per_step, 3.0)

    def test_grouped_attention_matches_huggingface_through_the_windows(self):
        with patch("pace.llm.step.attention._LONG_CONTEXT", 1):
            for name, (path, expected) in self.models.items():
                for speculation in ("on", "off"):
                    with self.subTest(model=name, speculation=speculation):
                        _, generated = self._generated(
                            path, draft_ratio=0.5, speculation=speculation
                        )
                        self.assertEqual(generated, expected)

    def test_a_first_forward_through_windowed_layers_counts_its_mask(self):
        tokens = PROMPT.shape[1]
        for name, (path, _) in self.models.items():
            with self.subTest(model=name):
                model = LLMModel(
                    path,
                    dtype=torch.float32,
                    generation_backend_config=StepGenerationBackendConfig(
                        residual_backend="torch",
                        max_seq_length=256,
                        draft_ratio=0.5,
                        speculation="off",
                    ),
                )
                backend = model._backend
                with patch.object(
                    backend, "_maybe_evict", wraps=backend._maybe_evict
                ) as check:
                    model.generate(PROMPT, greedy())
                activations = prefill_activation_bytes(
                    backend.model_config,
                    torch.float32,
                    tokens,
                    max(block.gpu_channels for block in backend.blocks),
                )
                self.assertEqual(
                    check.call_args_list[0].kwargs["transient_bytes"] - activations,
                    masked_attention_bytes(
                        backend.model_config, torch.float32, tokens, tokens
                    ),
                )

    def test_a_masked_prefill_in_pieces_matches_huggingface(self):
        with patch("pace.llm.step.budget.prefill_piece_tokens", return_value=3):
            for name, (path, expected) in self.models.items():
                with self.subTest(model=name):
                    _, generated = self._generated(
                        path, draft_ratio=0.5, speculation="on"
                    )
                    self.assertEqual(generated, expected)
