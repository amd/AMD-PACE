# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Encoder-only (pooling) model handling in the KV-cache layer.

`EncoderOnlyAttentionSpec` is a runner-only, cacheless bidirectional group
(BERT/bge, ModernBERT/mmBERT). It subclasses `AttentionSpec`, so both
`PaceModelRunner._has_slab_serviceable_groups` and
`PaceKVCache.from_kv_cache_config` must filter it out rather than build a
SlabPool for it.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

import pace_vllm
from pace_vllm.v1.kv_cache import PaceKVCache
from pace_vllm.v1.worker.cpu_model_runner import PaceModelRunner

# `_has_slab_serviceable_groups` is lib-free; `from_kv_cache_config`
# constructs SlabPool objects and needs the native lib. Load best-effort so
# the lib-free tests still run where libpace_cpp.so is unbuilt.
try:
    pace_vllm._load_pace_native()
    _SLABPOOL_AVAILABLE = hasattr(torch.classes.pace, "SlabPool")
except OSError:
    _SLABPOOL_AVAILABLE = False


def _full_spec():
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    return FullAttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=None,
        attention_chunk_size=None,
    )


def _encoder_spec():
    from vllm.v1.kv_cache_interface import EncoderOnlyAttentionSpec

    return EncoderOnlyAttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _cross_spec():
    from vllm.v1.kv_cache_interface import CrossAttentionSpec

    return CrossAttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
    )


def _config(*groups):
    from vllm.v1.kv_cache_interface import KVCacheConfig

    return KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=list(groups)
    )


def _group(layer_names, spec):
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    return KVCacheGroupSpec(layer_names=list(layer_names), kv_cache_spec=spec)


class TestHasSlabServiceableGroups(unittest.TestCase):
    def test_encoder_only_group_is_not_serviceable(self) -> None:
        cfg = _config(_group(["enc.0", "enc.1"], _encoder_spec()))
        self.assertFalse(PaceModelRunner._has_slab_serviceable_groups(cfg))

    def test_full_attention_group_is_serviceable(self) -> None:
        cfg = _config(_group(["dec.0"], _full_spec()))
        self.assertTrue(PaceModelRunner._has_slab_serviceable_groups(cfg))

    def test_empty_groups_is_not_serviceable(self) -> None:
        cfg = _config()
        self.assertFalse(PaceModelRunner._has_slab_serviceable_groups(cfg))

    def test_mixed_groups_are_serviceable(self) -> None:
        cfg = _config(
            _group(["enc.0"], _encoder_spec()),
            _group(["dec.0"], _full_spec()),
        )
        self.assertTrue(PaceModelRunner._has_slab_serviceable_groups(cfg))

    def test_cross_attention_group_is_not_serviceable(self) -> None:
        cfg = _config(_group(["cross.0"], _cross_spec()))
        self.assertFalse(PaceModelRunner._has_slab_serviceable_groups(cfg))

    def test_decoder_plus_cross_is_serviceable(self) -> None:
        cfg = _config(
            _group(["dec.0"], _full_spec()),
            _group(["cross.0"], _cross_spec()),
        )
        self.assertTrue(PaceModelRunner._has_slab_serviceable_groups(cfg))


@unittest.skipUnless(
    _SLABPOOL_AVAILABLE, "requires built libpace_cpp.so (torch.classes.pace.SlabPool)"
)
class TestFromKVCacheConfigEncoderFilter(unittest.TestCase):
    _BUDGET_BYTES = 2 * 1024**3

    def _vllm_config(self):
        return SimpleNamespace(
            cache_config=SimpleNamespace(kv_cache_memory_bytes=self._BUDGET_BYTES)
        )

    def test_encoder_layers_excluded_from_pools(self) -> None:
        cfg = _config(
            _group(["enc.0", "enc.1"], _encoder_spec()),
            _group(["dec.0"], _full_spec()),
        )
        kv = PaceKVCache.from_kv_cache_config(cfg, self._vllm_config())
        # Only the real decoder layer gets a SlabPool.
        self.assertEqual(kv.layer_names, ["dec.0"])
        self.assertEqual(kv.num_layers, 1)

    def test_cross_layers_excluded_from_pools(self) -> None:
        cfg = _config(
            _group(["cross.0"], _cross_spec()),
            _group(["dec.0"], _full_spec()),
        )
        kv = PaceKVCache.from_kv_cache_config(cfg, self._vllm_config())
        self.assertEqual(kv.layer_names, ["dec.0"])

    def test_pure_encoder_config_raises_no_attention_layer(self) -> None:
        # In production PaceModelRunner.initialize_kv_cache short-circuits
        # before reaching here, but the filter must still leave per_layer
        # empty (no SlabPool for a bidirectional cacheless model).
        cfg = _config(_group(["enc.0", "enc.1"], _encoder_spec()))
        with self.assertRaises(ValueError) as cm:
            PaceKVCache.from_kv_cache_config(cfg, self._vllm_config())
        self.assertIn("no attention layer", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
