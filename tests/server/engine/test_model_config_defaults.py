# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Server default-path tests for operator and dtype-dependent cache defaults."""

import unittest

import torch  # noqa: F401  (ensures torch loads before pace)
import pace  # noqa: F401

from pace.server.engine.utils import ModelConfig
from pace.server.engine.server import build_operator_config, resolve_kv_cache_type
from pace.llm.ops import LLMBackendType
from pace.llm.attention import AttentionBackendType, KVCacheType


class TestServerConfigDefaults(unittest.TestCase):

    def test_modelconfig_backend_fields_default_to_none(self):
        mc = ModelConfig(modelId="dummy")
        for field in (
            "kvCacheType",
            "norm_backend",
            "qkv_projection_backend",
            "attention_backend",
            "gated_deltanet_backend",
            "out_projection_backend",
            "mlp_backend",
            "lm_head_backend",
            "rope_backend",
        ):
            self.assertIsNone(getattr(mc, field), f"{field} should default to None")

    def test_default_server_config_resolves_to_best_path(self):
        """No --op_config / no kv cache type -> AVX512 / TPP / SLAB / SLAB_POOL."""
        mc = ModelConfig(modelId="dummy")
        cache_type = resolve_kv_cache_type(mc, torch.bfloat16)
        self.assertEqual(cache_type, KVCacheType.SLAB_POOL)

        cfg = build_operator_config(mc).finalize(cache_type=cache_type)
        self.assertEqual(cfg.norm, LLMBackendType.AVX512)
        self.assertEqual(cfg.qkv_projection, LLMBackendType.TPP)
        self.assertEqual(cfg.out_projection, LLMBackendType.TPP)
        self.assertEqual(cfg.mlp, LLMBackendType.TPP)
        self.assertEqual(cfg.lm_head, LLMBackendType.TPP)
        self.assertEqual(cfg.rope, LLMBackendType.AVX512)
        self.assertEqual(cfg.attention, AttentionBackendType.SLAB)
        self.assertEqual(cfg.gated_deltanet, LLMBackendType.NATIVE)

    def test_float32_defaults_to_paged_cache(self):
        mc = ModelConfig(modelId="dummy", dataType="float32")
        self.assertEqual(resolve_kv_cache_type(mc, torch.float32), KVCacheType.PAGED)

    def test_explicit_backends_are_honored(self):
        mc = ModelConfig(
            modelId="dummy",
            norm_backend="native",
            attention_backend="onednn",
            mlp_backend="native",
            rope_backend="native",
            kvCacheType="bmc",
        )
        self.assertEqual(resolve_kv_cache_type(mc, torch.bfloat16), KVCacheType.BMC)
        cfg = build_operator_config(mc).finalize(cache_type=KVCacheType.BMC)
        self.assertEqual(cfg.norm, LLMBackendType.NATIVE)  # explicit
        self.assertEqual(cfg.attention, AttentionBackendType.ONEDNN)  # explicit
        self.assertEqual(cfg.mlp, LLMBackendType.NATIVE)  # explicit
        self.assertEqual(cfg.rope, LLMBackendType.NATIVE)  # explicit
        self.assertEqual(cfg.qkv_projection, LLMBackendType.TPP)  # default filled

    def test_invalid_backend_fails_fast(self):
        mc = ModelConfig(modelId="dummy", norm_backend="NOT_A_BACKEND")
        with self.assertRaises(AssertionError):
            build_operator_config(mc)

    def test_invalid_attention_backend_fails_fast(self):
        mc = ModelConfig(modelId="dummy", attention_backend="jit")
        with self.assertRaises(AssertionError):
            build_operator_config(mc)


if __name__ == "__main__":
    unittest.main()
