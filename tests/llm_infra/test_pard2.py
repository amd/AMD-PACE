# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

from types import SimpleNamespace
from unittest import mock

import torch
from torch.testing._internal.common_utils import TestCase

from pace.llm.attention import KVCacheType
from pace.llm.configs import PardSpecDecodeConfig
from pace.llm.models.llama import LlamaModel
from pace.llm.models.qwen import QwenModel
from pace.llm.outputs import ModelOutput
from pace.ops.enum import BackendType
from pace.ops.linear import Linear
from pace.llm.speculative import (
    Pard2SpeculativeDecoder,
    PardSpeculativeDecoder,
    create_speculative_decoder,
)


class MockPard2Config:
    max_position_embeddings = 128
    num_hidden_layers = 2
    num_attention_heads = 2
    num_key_value_heads = 2
    hidden_size = 4
    vocab_size = 100
    pard_token = 99
    pard2 = True
    spd_type = "pard2"
    pard2_target_layers = [-1, -2]
    pard2_target_dim = 6
    pard2_scale = 0.5
    pard2_proj_bias = True
    model_type = "qwen3"


class LegacyPard2Config:
    max_position_embeddings = 128
    num_hidden_layers = 2
    num_attention_heads = 2
    num_key_value_heads = 2
    hidden_size = 4
    vocab_size = 100
    pard_token = 99
    pard2 = True
    pard2_target_layers = [-1, -2]
    pard_target_dim = 6
    feat_scale = 0.25
    proj_bias = False
    model_type = "qwen3"


class MockPard2Model:
    supports_embedding_residual = True

    def __init__(self):
        self.config = MockPard2Config()
        self.param = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.last_embedding_residual = None

    def parameters(self):
        return iter([self.param])

    def __call__(self, input_ids, positions, kv_cache, **kwargs):
        self.last_embedding_residual = kwargs.get("embedding_residual")
        return ModelOutput(
            logits=torch.zeros(
                input_ids.shape[0], input_ids.shape[1], self.config.vocab_size
            )
        )


class DummyEmbedding(torch.nn.Module):
    def forward(self, input_ids):
        return input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)


class DummyLayer(torch.nn.Module):
    def forward(
        self,
        hidden_states,
        residual,
        position_embeddings,
        kv_cache,
        positions,
        **kwargs,
    ):
        return hidden_states + 1, residual + 2


class DummyCache:
    def __init__(self, num_layers):
        self.cache_objects = [object() for _ in range(num_layers)]


class ModelHarness(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = DummyEmbedding()
        self.layers = torch.nn.ModuleList([DummyLayer(), DummyLayer()])
        self.norm = torch.nn.Identity()
        self.rotary_emb = lambda hidden_states, positions: None


class TestPard2ModelFeatures(TestCase):
    def _run_model(self, forward):
        model = ModelHarness()
        input_ids = torch.tensor([[3, 4]])
        positions = torch.tensor([[0, 1]])
        final_state, selected = forward(
            model,
            input_ids,
            positions,
            DummyCache(2),
            selected_hidden_layers=[-1, -2, -3],
        )
        embeddings = model.embed_tokens(input_ids)
        self.assertTrue(torch.equal(final_state, embeddings + 6))
        self.assertTrue(
            torch.equal(
                selected,
                torch.cat(
                    [embeddings + 6, embeddings + 3, embeddings],
                    dim=-1,
                ),
            )
        )

    def test_qwen_selected_hidden_state_order(self):
        self._run_model(QwenModel.forward)

    def test_llama_selected_hidden_state_order(self):
        self._run_model(LlamaModel.forward)

    def test_embedding_residual_is_applied_before_layers(self):
        model = ModelHarness()
        input_ids = torch.tensor([[3]])
        residual = torch.tensor([[[10.0, 20.0]]])
        _, selected = QwenModel.forward(
            model,
            input_ids,
            torch.tensor([[0]]),
            DummyCache(2),
            selected_hidden_layers=[-3],
            embedding_residual=residual,
        )
        self.assertTrue(torch.equal(selected, model.embed_tokens(input_ids) + residual))


class TestPard2Decoder(TestCase):
    def setUp(self):
        self.model = MockPard2Model()
        weight = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)
        bias = torch.arange(4, dtype=torch.bfloat16)
        config = PardSpecDecodeConfig(
            model_name_or_path="amd/mock-pard2",
            num_speculative_tokens=4,
        )
        patches = [
            mock.patch("pace.llm.speculative.validate_model_inputs", return_value=None),
            mock.patch(
                "pace.llm.speculative.resolve_model_path", return_value="/mock/path"
            ),
            mock.patch("pace.llm.speculative.init_model", return_value=self.model),
            mock.patch(
                "pace.llm.speculative.hf_hub_download",
                return_value="/mock/warp_model.bin",
            ),
            mock.patch("pace.llm.speculative.os.path.getsize", return_value=1024),
            mock.patch(
                "pace.llm.speculative.torch.load",
                return_value={
                    "target_proj.weight": weight,
                    "target_proj.bias": bias,
                },
            ),
        ]
        self.addCleanup(lambda: [patch.stop() for patch in reversed(patches)])
        for patch in patches:
            patch.start()
        self.decoder = Pard2SpeculativeDecoder(config, dtype=torch.bfloat16)

    def test_target_model_validation(self):
        target_model = SimpleNamespace(
            supports_selected_hidden_states=True,
            config=SimpleNamespace(
                model_type="qwen3",
                vocab_size=100,
                hidden_size=3,
                num_hidden_layers=2,
                max_position_embeddings=128,
            ),
        )
        self.decoder.validate_target_model(target_model)

    def test_target_context_must_fit_in_draft_context(self):
        target_model = SimpleNamespace(
            supports_selected_hidden_states=True,
            config=SimpleNamespace(
                vocab_size=100,
                hidden_size=3,
                num_hidden_layers=2,
                max_position_embeddings=256,
            ),
        )
        with self.assertRaisesRegex(AssertionError, "must cover the target context"):
            self.decoder.validate_target_model(target_model)

    def test_paged_draft_cache_uses_the_metadata_block_size(self):
        for block_size, expected in ((None, 16), (32, 32)):
            decoder = Pard2SpeculativeDecoder.__new__(Pard2SpeculativeDecoder)
            decoder.model = MockPard2Model()
            decoder._draft_cache_backend = None
            decoder.config = SimpleNamespace(draft_kv_cache_memory_gb=None)
            if block_size is not None:
                decoder.model.config.block_size = block_size
            with self.subTest(block_size=block_size):
                with mock.patch("pace.llm.attention.create_cache") as create_cache:
                    decoder._ensure_draft_cache_backend(KVCacheType.PAGED)
                self.assertEqual(create_cache.call_args.kwargs["block_size"], expected)

    def test_non_paged_draft_cache_keeps_its_own_block_size(self):
        decoder = Pard2SpeculativeDecoder.__new__(Pard2SpeculativeDecoder)
        decoder.model = MockPard2Model()
        decoder._draft_cache_backend = None
        decoder.config = SimpleNamespace(draft_kv_cache_memory_gb=None)
        with mock.patch("pace.llm.attention.create_cache") as create_cache:
            decoder._ensure_draft_cache_backend(KVCacheType.SLAB_POOL)
        self.assertNotIn("block_size", create_cache.call_args.kwargs)

    def test_target_model_requires_hidden_state_capability(self):
        target_model = SimpleNamespace(
            supports_selected_hidden_states=False,
            config=SimpleNamespace(
                vocab_size=100,
                hidden_size=3,
                num_hidden_layers=2,
            ),
        )
        with self.assertRaisesRegex(
            AssertionError,
            "selected hidden-state extraction",
        ):
            self.decoder.validate_target_model(target_model)

    def test_factory_selects_pard2_decoder(self):
        config = PardSpecDecodeConfig(model_name_or_path="amd/mock-pard2")
        with mock.patch(
            "pace.llm.speculative.AutoConfig.from_pretrained",
            return_value=MockPard2Config(),
        ):
            decoder = create_speculative_decoder(config, dtype=torch.bfloat16)
        self.assertIsInstance(decoder, Pard2SpeculativeDecoder)

    def test_independent_mode_skips_projection(self):
        config = PardSpecDecodeConfig(
            model_name_or_path="amd/mock-pard2",
            num_speculative_tokens=4,
            pard2_mode="independent",
        )
        with (
            mock.patch("pace.llm.speculative.validate_model_inputs", return_value=None),
            mock.patch(
                "pace.llm.speculative.resolve_model_path", return_value="/mock/path"
            ),
            mock.patch(
                "pace.llm.speculative.init_model", return_value=MockPard2Model()
            ),
            mock.patch("pace.llm.speculative.torch.load") as load_projection,
        ):
            decoder = create_speculative_decoder(config, dtype=torch.bfloat16)
        self.assertIsInstance(decoder, PardSpeculativeDecoder)
        self.assertNotIsInstance(decoder, Pard2SpeculativeDecoder)
        load_projection.assert_not_called()

    def test_legacy_projection_metadata_fallbacks(self):
        model = MockPard2Model()
        model.config = LegacyPard2Config()
        config = PardSpecDecodeConfig(model_name_or_path="amd/mock-pard2")
        weight = torch.ones(4, 6, dtype=torch.bfloat16)
        with (
            mock.patch("pace.llm.speculative.validate_model_inputs", return_value=None),
            mock.patch(
                "pace.llm.speculative.resolve_model_path", return_value="/mock/path"
            ),
            mock.patch("pace.llm.speculative.init_model", return_value=model),
            mock.patch(
                "pace.llm.speculative.hf_hub_download",
                return_value="/mock/warp_model.bin",
            ),
            mock.patch("pace.llm.speculative.os.path.getsize", return_value=1024),
            mock.patch(
                "pace.llm.speculative.torch.load",
                return_value={"target_proj.weight": weight},
            ),
        ):
            decoder = Pard2SpeculativeDecoder(config, dtype=torch.bfloat16)
        self.assertEqual(decoder._target_dim, 6)
        self.assertEqual(decoder._target_projection_scale, 0.25)
        self.assertIsNone(decoder._target_projection.bias)

    def test_prompt_features_are_shifted_and_projected(self):
        target_states = torch.arange(12, dtype=torch.bfloat16).reshape(1, 2, 6)
        pending = self.decoder.draft_prefill(
            torch.tensor([[10, 11]]),
            torch.tensor([[0, 1]]),
            draft_kv_cache=object(),
            target_hidden_states=target_states,
        )
        shifted = torch.cat(
            [torch.zeros_like(target_states[:, :1]), target_states[:, :-1]], dim=1
        )
        expected = self.decoder._project_target_features(shifted)
        self.assertTrue(torch.equal(self.model.last_embedding_residual, expected))
        self.assertTrue(
            torch.equal(
                pending,
                self.decoder._project_target_features(target_states[:, -1:]),
            )
        )

    def test_single_token_prompt_projects_through_packed_linear(self):
        projection = Linear(
            64, 32, bias=False, dtype=torch.bfloat16, backend_impl=BackendType.TPP
        )
        projection.weight.data.normal_()
        projection.backend.preprocess(projection)
        self.assertEqual(projection.weight.dim(), 5)
        self.decoder._target_projection = projection

        target_states = torch.randn(1, 1, 64).to(torch.bfloat16)
        residual, pending = self.decoder._prefill_embedding_residual(
            target_states, None
        )

        zero_feature = self.decoder._project_target_features(
            torch.zeros_like(target_states)
        )
        self.assertTrue(torch.equal(residual, zero_feature))
        self.assertTrue(
            torch.equal(pending, self.decoder._project_target_features(target_states))
        )

    def test_pending_feature_does_not_pin_the_prompt_projection(self):
        target_states = torch.randn(1, 64, 6).to(torch.bfloat16)
        _, pending = self.decoder._prefill_embedding_residual(target_states, None)
        self.assertEqual(
            pending.untyped_storage().nbytes(), pending.numel() * pending.element_size()
        )

    def test_speculation_repeats_latest_target_feature(self):
        kv_cache = mock.Mock()
        num_computed = torch.zeros(1, dtype=torch.long)
        target_features = torch.arange(8, dtype=torch.bfloat16).reshape(1, 2, 4)
        self.decoder.speculate(
            torch.tensor([[10, 11]]),
            draft_kv_cache=kv_cache,
            draft_num_computed=num_computed,
            request_data=target_features,
        )
        expected = torch.cat(
            [target_features, target_features[:, -1:].expand(-1, 3, -1)], dim=1
        )
        self.assertTrue(torch.equal(self.model.last_embedding_residual, expected))

    def test_verification_keeps_matching_target_features(self):
        kv_cache = mock.Mock()
        num_computed = torch.tensor([5])
        speculated_input = torch.tensor([[10, 1, 2, 3, 4]])
        sampled_tokens = torch.tensor([[1, 2, 9, 8, 7]])
        target_states = torch.arange(30, dtype=torch.bfloat16).reshape(1, 5, 6)
        result = self.decoder.verify(
            sampled_tokens,
            speculated_input,
            draft_kv_cache=kv_cache,
            draft_num_computed=num_computed,
            target_hidden_states=target_states,
        )
        self.assertTrue(torch.equal(result.accepted_tokens, sampled_tokens[:, :3]))
        self.assertTrue(
            torch.equal(
                result.commit_data,
                self.decoder._project_target_features(target_states[:, :3]),
            )
        )
        kv_cache.remove_cache.assert_called_once_with(3)


if __name__ == "__main__":
    import unittest

    unittest.main()
