# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Token-classification (NER / PII) models on the pace_vllm plugin path.

A token classifier (`BertForTokenClassification` / `ModernBertForTokenClassification`,
served with `pooling_task="token_classify"`) is an *encoder-only pooling model*:
bidirectional, cacheless, one label per token. It is NOT a special case in the
plugin -- it rides the exact same generic path as embeddings and
sequence-classification:

  1. Attention: encoder-only / non-causal -> vLLM's native CPU backend
     (PACE's SlabPool decode backend only accepts AttentionType.DECODER).
  2. KV cache: only EncoderOnlyAttentionSpec groups -> no SlabPool allocated.
  3. LayerNorm: runner_type == "pooling" -> PACE LayerNorm accel auto-enabled,
     which also covers the ModernBERT prediction-head norm used by the
     token-classification head.

These tests pin that routing so a future refactor can't silently break PII
serving through the plugin. They are lib-free (no libpace_cpp.so needed).
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.v1.attention.backend import AttentionType

from pace_vllm._env import env_flag
from pace_vllm.model_executor.layers.layernorm import (
    _PACE_LAYERNORM_ENV,
    PaceLayerNorm,
    replace_layernorms,
)
from pace_vllm.platform import _PACE_BACKEND_CLS, PacePlatform
from pace_vllm.v1.worker.cpu_model_runner import PaceModelRunner


def _selector_config(attn_type: str, use_non_causal: bool = False):
    return SimpleNamespace(
        head_size=64,
        attn_type=attn_type,
        use_non_causal=use_non_causal,
        use_mla=False,
        use_sparse=False,
        kv_cache_dtype="auto",
    )


def _encoder_only_kv_config():
    """A KV config as produced for an encoder-only token classifier."""
    from vllm.v1.kv_cache_interface import (
        EncoderOnlyAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    spec = EncoderOnlyAttentionSpec(
        block_size=16, num_kv_heads=12, head_size=64, dtype=torch.bfloat16
    )
    group = KVCacheGroupSpec(
        layer_names=["encoder.layer.0", "encoder.layer.1"], kv_cache_spec=spec
    )
    return KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[group])


class TestTokenClassificationAttentionRouting(unittest.TestCase):
    def test_encoder_only_token_classifier_uses_native_attention(self) -> None:
        # Token classifiers are encoder-only; their bidirectional attention must
        # fall through to vLLM native, never the causal SlabPool backend.
        backend = PacePlatform.get_attn_backend_cls(
            None, _selector_config(AttentionType.ENCODER_ONLY)
        )
        self.assertNotEqual(backend, _PACE_BACKEND_CLS)
        self.assertIn("attention", backend.lower())


class TestTokenClassificationKVCache(unittest.TestCase):
    def test_token_classifier_needs_no_slab_pool(self) -> None:
        cfg = _encoder_only_kv_config()
        # Pure encoder-only config -> cacheless path, no SlabPool serviceable.
        self.assertFalse(PaceModelRunner._has_slab_serviceable_groups(cfg))


class TestTokenClassificationHeadLayerNorm(unittest.TestCase):
    def _head_like_model(self) -> torch.nn.Module:
        # Mimics a ModernBERT prediction head (dense -> act -> norm) feeding a
        # per-token classifier, the structure the token-classification head adds
        # on top of the encoder.
        return torch.nn.Sequential(
            torch.nn.Linear(32, 32),
            torch.nn.GELU(),
            torch.nn.LayerNorm(32),  # head norm
            torch.nn.Linear(32, 9),  # per-token classifier (num_labels=9)
        )

    def test_pooling_default_accelerates_head_norm(self) -> None:
        # runner_type == "pooling" makes the gate default on; with the env var
        # unset the head LayerNorm must be accelerated (auto-on), same as for
        # embed / sequence-classify pooling models.
        model = self._head_like_model()
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop(_PACE_LAYERNORM_ENV, None)
            self.assertTrue(env_flag(_PACE_LAYERNORM_ENV, default=True))
            swapped = replace_layernorms(model)
        self.assertEqual(swapped, 1)
        self.assertTrue(any(type(m) is PaceLayerNorm for m in model.modules()))


def _group_entities():
    path = (
        Path(__file__).resolve().parents[2] / "examples" / "token_classification_pii.py"
    )
    spec = importlib.util.spec_from_file_location("token_classification_pii", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module._group_entities


class TestPiiEntityGrouping(unittest.TestCase):
    def test_b_tag_starts_a_new_span(self) -> None:
        group = _group_entities()
        tokens = [
            {"label": "B-EMAIL", "start": 0, "end": 4, "score": 0.9},
            {"label": "B-EMAIL", "start": 5, "end": 9, "score": 0.8},
            {"label": "I-PER", "start": 10, "end": 12, "score": 0.7},
            {"label": "I-PER", "start": 13, "end": 16, "score": 0.4},
        ]
        entities = group(tokens)
        self.assertEqual(
            [item["label"] for item in entities], ["EMAIL", "EMAIL", "PER"]
        )
        self.assertEqual(entities[0]["end"], 4)
        self.assertEqual(entities[1]["start"], 5)
        self.assertEqual(entities[2]["end"], 16)
        self.assertEqual(entities[2]["score"], 0.4)


if __name__ == "__main__":
    unittest.main()
