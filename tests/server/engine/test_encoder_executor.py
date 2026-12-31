#!/usr/bin/env python3
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the engine's encoder executor and its HTTP endpoints.

Each engine process binds exactly one concrete executor. These tests cover
``EncoderExecutor``, the factory and the model-family guard on ``/config_server``,
encoder backend defaults, and the engine encode endpoints (``input`` and packed
``batch`` forms).
"""

import unittest
from unittest.mock import MagicMock, patch

import torch
from fastapi import HTTPException

from pace.llm.attention import AttentionBackendType
from pace.llm.configs import LLMOperatorType
from pace.llm.ops import LLMBackendType
from pace.llm.outputs import ClassifierOutput
from pace.server.engine import server as engine
from pace.server.engine.decode_executor import DecodeExecutor
from pace.server.engine.encoder_executor import (
    EncoderExecutor,
    UnknownEncoderModelError,
    normalize_encoder_key,
)
from pace.server.engine.executor import ModelFamilyConflictError
from pace.server.engine.server import _is_encoder_arch
from pace.server.engine.utils import ModelConfig, ServerConfig, StepRequest


class _TaggedEncoder:
    """Minimal stand-in for EmbeddingModel that stamps its own tag on outputs."""

    max_length = None

    def __init__(self, tag: float, num_labels: int = 3):
        self.tag = float(tag)
        self.num_labels = num_labels
        self.forwards: list = []

    def get_tokenizer(self):
        return None

    def encode(self, enc, pooling=None, normalize=None):
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        lengths = mask.sum(dim=-1).tolist()
        self.forwards.append(ids.tolist())
        return torch.tensor(
            [[self.tag, float(n)] for n in lengths], dtype=torch.float32
        )

    def classify(self, enc, return_probabilities=True):
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        lengths = mask.sum(dim=-1).tolist()
        self.forwards.append(ids.tolist())
        rows = []
        for n in lengths:
            row = [0.0] * self.num_labels
            row[0] = self.tag
            row[int(n) % self.num_labels] += 10.0
            rows.append(row)
        logits = torch.tensor(rows, dtype=torch.float32)
        probabilities = torch.softmax(logits, dim=-1) if return_probabilities else None
        return ClassifierOutput(
            logits=logits,
            probabilities=probabilities,
            predicted_class_ids=logits.argmax(dim=-1),
        )


class _FakeConfig:
    def __init__(self, id2label):
        self.id2label = id2label
        self.num_labels = len(id2label)


_MODELS = {
    "llm-semantic-router/intent_bert": (1.0, {0: "math", 1: "code", 2: "other"}),
    "llm-semantic-router/pii_bert": (2.0, {0: "O", 1: "EMAIL", 2: "SSN"}),
}


def _encoder(name="llm-semantic-router/intent_bert") -> EncoderExecutor:
    tag, id2label = _MODELS[name]
    return EncoderExecutor(
        name, _TaggedEncoder(tag), config=_FakeConfig(id2label), tokenizer=None
    )


def _embedding_from_models(model_id, dtype=None, opconfig=None):
    """EmbeddingModel stand-in that builds the stub registered for ``model_id``."""
    tag, id2label = _MODELS[model_id]
    stub = _TaggedEncoder(tag)
    stub.get_config = lambda cfg=_FakeConfig(id2label): cfg
    stub.get_tokenizer = lambda: None
    return stub


def _arch_patch(*architectures):
    cfg = MagicMock()
    cfg.architectures = list(architectures)
    return patch(
        "pace.server.engine.utils.AutoConfig.from_pretrained", return_value=cfg
    )


def _embedding_patch(side_effect=_embedding_from_models):
    return patch(
        "pace.server.engine.encoder_executor.EmbeddingModel", side_effect=side_effect
    )


def _handler(endpoint):
    return getattr(endpoint, "__wrapped__", endpoint)


def _decoder(name) -> DecodeExecutor:
    """A decode executor marked resident on ``name`` without loading a model."""
    dec = DecodeExecutor()
    dec.name = name
    dec.key = normalize_encoder_key(name)
    return dec


class TestKeyNormalization(unittest.TestCase):
    def test_normalize_strips_and_lowercases(self):
        self.assertEqual(normalize_encoder_key("  Org/Model  "), "org/model")


class TestUnknownEncoderModelError(unittest.TestCase):
    def test_error_is_a_lookup_error(self):
        with self.assertRaises(LookupError):
            raise UnknownEncoderModelError("nope", ["a"])

    def test_no_models_message(self):
        err = UnknownEncoderModelError("x", [])
        self.assertIn("No encoder model is loaded", str(err))

    def test_named_model_message(self):
        err = UnknownEncoderModelError("bad", ["good"])
        self.assertIn("bad", str(err))
        self.assertIn("good", str(err))

    def test_no_name_message(self):
        err = UnknownEncoderModelError(None, ["a", "b"])
        self.assertIn("No model was specified", str(err))


class TestEncoderExecutorPacking(unittest.TestCase):
    """A packed call is one forward; each request gets back only its own rows."""

    def test_embed_many_runs_one_forward_and_scatters(self):
        encoder = _encoder()
        results = encoder.embed_many([[[1]], [[1, 2], [1, 2, 3]], [[1, 2, 3, 4]]])

        self.assertEqual([len(r["embeddings"]) for r in results], [1, 2, 1])
        self.assertEqual(results[1]["embeddings"], [[1.0, 2.0], [1.0, 3.0]])
        self.assertEqual([r["prompt_tokens"] for r in results], [1, 5, 4])
        self.assertTrue(all(r["dim"] == 2 for r in results))

    def test_classify_many_labels_each_request(self):
        encoder = _encoder("llm-semantic-router/pii_bert")
        results = encoder.classify_many([[[1]], [[1, 2]]], return_probabilities=False)

        self.assertEqual(len(encoder.model.forwards), 1)
        self.assertEqual(results[0]["predicted_class_ids"], [1])
        self.assertEqual(results[0]["labels"], ["EMAIL"])
        self.assertEqual(results[1]["labels"], ["SSN"])
        self.assertIsNone(results[0]["probabilities"])
        self.assertEqual(results[0]["num_labels"], 3)

    def test_describe_reports_labels(self):
        info = _encoder().describe()
        self.assertEqual(info["key"], "llm-semantic-router/intent_bert")
        self.assertEqual(info["num_labels"], 3)


class TestIsEncoderArchDetection(unittest.TestCase):
    def test_modern_bert_classification_arch_is_encoder(self):
        with _arch_patch("ModernBertForSequenceClassification"):
            self.assertTrue(_is_encoder_arch("org/modern-bert-cls"))

    def test_decoder_arch_is_not_encoder(self):
        with _arch_patch("LlamaForCausalLM"):
            self.assertFalse(_is_encoder_arch("org/llama"))


class TestExecutorFactory(unittest.TestCase):
    """create_executor binds the concrete family; the holder starts empty."""

    def setUp(self):
        engine.reset_executor()
        self.addCleanup(engine.reset_executor)

    def test_holder_starts_empty(self):
        self.assertIsNone(engine.get_executor())

    def test_factory_builds_encoder_for_encoder_arch(self):
        with (
            patch("pace.server.engine.server._is_encoder_arch", return_value=True),
            _embedding_patch(),
        ):
            built = engine.create_executor(
                ModelConfig(modelId="llm-semantic-router/intent_bert")
            )
        self.assertIsInstance(built, EncoderExecutor)
        self.assertEqual(built.key, "llm-semantic-router/intent_bert")

    def test_factory_builds_decoder_for_decoder_arch(self):
        with (
            patch("pace.server.engine.server._is_encoder_arch", return_value=False),
            patch.object(DecodeExecutor, "load_model", autospec=True) as load,
        ):
            built = engine.create_executor(ModelConfig(modelId="org/llama"))
        self.assertIsInstance(built, DecodeExecutor)
        load.assert_called_once()


class TestModelFamilyGuard(unittest.TestCase):
    """One engine serves one model; /config_server must not swap it."""

    def setUp(self):
        engine.reset_executor()
        self.addCleanup(engine.reset_executor)

    def _configure(self, model_id, encoder=True):
        with (
            patch("pace.server.engine.server._is_encoder_arch", return_value=encoder),
            _embedding_patch() as build,
        ):
            engine.configure_executor(ModelConfig(modelId=model_id))
        return build

    def test_same_encoder_again_is_a_no_op(self):
        with (
            patch("pace.server.engine.server._is_encoder_arch", return_value=True),
            _embedding_patch() as build,
        ):
            engine.configure_executor(
                ModelConfig(modelId="llm-semantic-router/intent_bert")
            )
            engine.configure_executor(
                ModelConfig(modelId="LLM-Semantic-Router/Intent_BERT")
            )
        self.assertEqual(build.call_count, 1)
        self.assertEqual(engine.get_executor().key, "llm-semantic-router/intent_bert")

    def test_other_encoder_is_rejected(self):
        self._configure("llm-semantic-router/intent_bert")
        with self.assertRaises(ModelFamilyConflictError):
            self._configure("llm-semantic-router/pii_bert")
        self.assertEqual(engine.get_executor().key, "llm-semantic-router/intent_bert")

    def test_decoder_on_an_encoder_engine_is_rejected(self):
        self._configure("llm-semantic-router/intent_bert")
        with self.assertRaises(ModelFamilyConflictError):
            self._configure("org/llama", encoder=False)

    def test_encoder_on_a_decoder_engine_is_rejected(self):
        engine.set_executor(_decoder("org/llama"))
        with self.assertRaises(ModelFamilyConflictError):
            self._configure("llm-semantic-router/intent_bert")
        self.assertIsInstance(engine.get_executor(), DecodeExecutor)

    def test_other_decoder_on_a_decoder_engine_is_rejected(self):
        engine.set_executor(_decoder("org/llama"))
        with self.assertRaises(ModelFamilyConflictError):
            self._configure("org/mistral", encoder=False)

    def test_same_decoder_again_is_a_no_op(self):
        engine.set_executor(_decoder("org/llama"))
        with patch("pace.server.engine.server._is_encoder_arch", return_value=False):
            engine.configure_executor(ModelConfig(modelId="Org/Llama"))
        self.assertEqual(engine.get_executor().key, "org/llama")

    def test_config_server_maps_the_conflict_to_409(self):
        import pace.server.engine.frontend as engine_frontend

        self._configure("llm-semantic-router/intent_bert")
        with patch("pace.server.engine.server._is_encoder_arch", return_value=True):
            with self.assertRaises(HTTPException) as ctx:
                _handler(engine_frontend.config_server)(
                    ServerConfig(
                        modelConfig=ModelConfig(modelId="llm-semantic-router/pii_bert")
                    )
                )
        self.assertEqual(ctx.exception.status_code, 409)


class TestEncoderBackendDefaults(unittest.TestCase):
    """EncoderExecutor.load passes explicit overrides to EmbeddingModel and relies
    on finalize_encoder_opconfig for encoder defaults."""

    def _opconfig_passed_for(self, **config_kwargs):
        seen = {}

        def fake_embedding_model(model_id, dtype=None, opconfig=None):
            seen["opconfig"] = opconfig
            stub = _TaggedEncoder(1.0)
            stub.get_config = lambda: _FakeConfig({0: "a"})
            stub.get_tokenizer = lambda: None
            return stub

        with _embedding_patch(side_effect=fake_embedding_model):
            EncoderExecutor.load(ModelConfig(modelId="org/encoder", **config_kwargs))
        return seen["opconfig"]

    def test_omitted_backends_are_not_set(self):
        opconfig = self._opconfig_passed_for()
        self.assertIsNone(opconfig.get(LLMOperatorType.Attention))
        self.assertIsNone(opconfig.get(LLMOperatorType.Norm))

    def test_explicit_attention_backend_is_kept(self):
        opconfig = self._opconfig_passed_for(attention_backend="NATIVE")
        self.assertEqual(
            opconfig[LLMOperatorType.Attention], AttentionBackendType.NATIVE
        )

    def test_explicit_native_norm_is_kept(self):
        opconfig = self._opconfig_passed_for(norm_backend="NATIVE")
        self.assertEqual(opconfig[LLMOperatorType.Norm], LLMBackendType.NATIVE)

    def test_explicit_rope_backend_is_honored(self):
        opconfig = self._opconfig_passed_for(rope_backend="NATIVE")
        self.assertEqual(opconfig[LLMOperatorType.RoPE], LLMBackendType.NATIVE)

    def test_invalid_backend_name_is_rejected(self):
        with self.assertRaises(AssertionError):
            self._opconfig_passed_for(qkv_projection_backend="TPPP")


class TestEngineEncoderEndpoints(unittest.TestCase):
    """The engine HTTP layer validates 'model' against the one resident encoder."""

    def setUp(self):
        import pace.server.engine.frontend as engine_frontend

        self.frontend = engine_frontend
        self.encoder = _encoder()
        engine.set_executor(self.encoder)
        self.addCleanup(engine.reset_executor)

    def _call(self, endpoint, body):
        return _handler(endpoint)(body)

    def _status_of(self, endpoint, body):
        with self.assertRaises(HTTPException) as ctx:
            self._call(endpoint, body)
        return ctx.exception

    def test_config_server_loads_single_encoder(self):
        engine.reset_executor()
        with (
            _arch_patch("ModernBertForSequenceClassification"),
            _embedding_patch() as build,
        ):
            _handler(self.frontend.config_server)(
                ServerConfig(
                    modelConfig=ModelConfig(modelId="llm-semantic-router/intent_bert")
                )
            )
        self.assertEqual(build.call_count, 1)
        self.assertIsInstance(engine.get_executor(), EncoderExecutor)

    def test_single_input_returns_result(self):
        body = self._call(
            self.frontend.embeddings,
            {"input": [7, 8], "model": "llm-semantic-router/intent_bert"},
        )
        self.assertEqual(body["result"]["embeddings"][0][0], 1.0)

    def test_batch_returns_results_in_order_from_one_forward(self):
        body = self._call(
            self.frontend.classify,
            {"batch": [[1], [[1, 2], [1, 2, 3]]], "return_probabilities": True},
        )
        self.assertEqual(len(body["results"]), 2)
        self.assertEqual(len(body["results"][0]["logits"]), 1)
        self.assertEqual(len(body["results"][1]["logits"]), 2)

    def test_model_field_is_optional(self):
        body = self._call(self.frontend.embeddings, {"input": [7, 8]})
        self.assertEqual(body["result"]["embeddings"][0][0], 1.0)

    def test_unknown_model_returns_404(self):
        for endpoint in (
            self.frontend.embeddings,
            self.frontend.classify,
            self.frontend.classify_tokens,
        ):
            with self.subTest(endpoint=endpoint.__name__):
                exc = self._status_of(
                    endpoint, {"input": [7, 8], "model": "not-loaded"}
                )
                self.assertEqual(exc.status_code, 404)
                self.assertIn("not-loaded", exc.detail)

    def test_endpoints_400_when_no_encoder_is_loaded(self):
        engine.set_executor(_decoder("org/llama"))
        for endpoint in (
            self.frontend.embeddings,
            self.frontend.classify,
            self.frontend.classify_tokens,
        ):
            with self.subTest(endpoint=endpoint.__name__):
                exc = self._status_of(endpoint, {"input": [7, 8]})
                self.assertEqual(exc.status_code, 400)
                self.assertIn("not an encoder", exc.detail)

    def test_step_400_when_encoder_is_loaded(self):
        with self.assertRaises(HTTPException) as ctx:
            _handler(self.frontend.step)(StepRequest(is_decode=True))
        self.assertEqual(ctx.exception.status_code, 400)

    def test_missing_input_is_400(self):
        self.assertEqual(self._status_of(self.frontend.embeddings, {}).status_code, 400)

    def test_empty_input_list_is_400(self):
        exc = self._status_of(self.frontend.embeddings, {"input": []})
        self.assertEqual(exc.status_code, 400)
        self.assertIn("at least one", exc.detail)

    def test_empty_batch_is_400(self):
        exc = self._status_of(self.frontend.embeddings, {"batch": []})
        self.assertEqual(exc.status_code, 400)

    def test_non_int_input_is_400(self):
        exc = self._status_of(self.frontend.embeddings, {"input": ["not", "ints"]})
        self.assertEqual(exc.status_code, 400)

    def test_encoder_models_lists_the_resident_model(self):
        body = _handler(self.frontend.encoder_models)()
        self.assertEqual(
            [m["key"] for m in body["models"]], ["llm-semantic-router/intent_bert"]
        )

    def test_encoder_models_empty_for_decoder(self):
        engine.set_executor(_decoder("org/llama"))
        body = _handler(self.frontend.encoder_models)()
        self.assertEqual(body["models"], [])


if __name__ == "__main__":
    unittest.main()
