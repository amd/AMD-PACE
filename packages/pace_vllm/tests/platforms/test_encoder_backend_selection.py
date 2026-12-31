# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""`PacePlatform.get_attn_backend_cls` routing for encoder vs decoder.

Decoder (causal) attention is forced onto the SlabPool-backed
`PaceAttentionBackend`. Encoder-only / non-causal attention (BERT/bge,
ModernBERT/mmBERT pooling models) must fall through to vLLM's native CPU
backend, since `PaceAttentionBackend.supports_attn_type` only accepts
`AttentionType.DECODER`.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from vllm.v1.attention.backend import AttentionType

from pace_vllm.platform import _PACE_BACKEND_CLS, PacePlatform


def _selector_config(attn_type: str, use_non_causal: bool = False):
    """Minimal `AttentionSelectorConfig`-shaped stub.

    `get_attn_backend_cls` reads `attn_type` / `use_non_causal` via getattr;
    the native `CpuPlatform` fall-through additionally reads `use_mla`,
    `use_sparse`, and `kv_cache_dtype`.
    """
    return SimpleNamespace(
        head_size=64,
        attn_type=attn_type,
        use_non_causal=use_non_causal,
        use_mla=False,
        use_sparse=False,
        kv_cache_dtype="auto",
    )


class TestGetAttnBackendCls(unittest.TestCase):
    def test_decoder_forces_pace_slab(self) -> None:
        backend = PacePlatform.get_attn_backend_cls(
            None, _selector_config(AttentionType.DECODER)
        )
        self.assertEqual(backend, _PACE_BACKEND_CLS)

    def test_encoder_only_falls_through_to_native(self) -> None:
        backend = PacePlatform.get_attn_backend_cls(
            None, _selector_config(AttentionType.ENCODER_ONLY)
        )
        self.assertNotEqual(backend, _PACE_BACKEND_CLS)
        # vLLM's CPU platform resolves to its CPU_ATTN backend path.
        self.assertIn("attention", backend.lower())

    def test_encoder_falls_through_to_native(self) -> None:
        backend = PacePlatform.get_attn_backend_cls(
            None, _selector_config(AttentionType.ENCODER)
        )
        self.assertNotEqual(backend, _PACE_BACKEND_CLS)

    def test_cross_attention_falls_through_to_native(self) -> None:
        backend = PacePlatform.get_attn_backend_cls(
            None, _selector_config(AttentionType.ENCODER_DECODER)
        )
        self.assertNotEqual(backend, _PACE_BACKEND_CLS)

    def test_dflash_use_non_causal_is_rejected(self) -> None:
        # vLLM sets use_non_causal for every layer when the speculative method
        # is dflash. SlabPool is causal-only and PACE does not support dflash,
        # so the platform rejects it explicitly rather than silently serving a
        # different attention.
        with self.assertRaises(NotImplementedError):
            PacePlatform.get_attn_backend_cls(
                None, _selector_config(AttentionType.DECODER, use_non_causal=True)
            )


if __name__ == "__main__":
    unittest.main()
