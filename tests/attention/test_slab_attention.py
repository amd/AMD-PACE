# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""
Tests for SLAB attention kernel correctness: causal, sliding window,
sinks, combined sliding+sinks, multi-token decode, GQA, and MHA.

Run: python -m unittest -v tests.attention.test_slab_attention
"""

import math
import os
from unittest.mock import MagicMock, patch

import torch
from torch.testing._internal.common_utils import TestCase

import pace  # noqa: F401
from pace.llm.attention import Attention, AttentionBackendType

# BF16 attention tolerance: 2 ULPs absolute, PyTorch's bf16 default relative
BF16_ATOL = 0.016
BF16_RTOL = 1.6e-2


def _create_pool(
    total_blocks=64,
    num_kv_heads=4,
    head_dim=64,
    block_size=16,
    dtype=torch.bfloat16,
):
    return torch.classes.pace.SlabPool(
        total_blocks, num_kv_heads, head_dim, block_size, dtype
    )


def _reference_causal_attention(q, k, v, scale):
    """PyTorch FP32 reference for causal attention with proper offset mask.

    When q_len < kv_len (decode/MTD), the Q positions are at the END
    of the sequence: [kv_len - q_len, ..., kv_len - 1]. is_causal=True
    doesn't handle this offset, so we build an explicit mask.
    """
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]

    q_f = q.transpose(1, 2).float()
    k_f = k.transpose(1, 2).float()
    v_f = v.transpose(1, 2).float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale

    q_positions = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_positions = torch.arange(kv_len).unsqueeze(0)
    mask = kv_positions > q_positions
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_f)
    return out.transpose(1, 2).to(torch.bfloat16)


def _reference_chunked_attention(q, k, v, scale, chunk_size):
    """FP32 reference for chunked (local) causal attention.

    A query at absolute position q attends only to keys in its own chunk,
    i.e. floor(q / C) == floor(k / C), on top of the causal mask.
    """
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]

    q_f = q.transpose(1, 2).float()
    k_f = k.transpose(1, 2).float()
    v_f = v.transpose(1, 2).float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale

    q_positions = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_positions = torch.arange(kv_len).unsqueeze(0)
    causal = kv_positions > q_positions
    diff_chunk = (q_positions // chunk_size) != (kv_positions // chunk_size)
    mask = causal | diff_chunk
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_f)
    return out.transpose(1, 2).to(torch.bfloat16)


def _setup_pool_with_kv(bs, seq_len, h_kv, d, blk_size=16, max_seq=None):
    """Create pool, sequences, and fill with random KV data."""
    if max_seq is None:
        max_seq = seq_len + 256
    bps = (max_seq + blk_size - 1) // blk_size
    total_blocks = bps * bs + 64
    pool = _create_pool(total_blocks, h_kv, d, blk_size)
    seq_ids = list(range(bs))
    for sid in seq_ids:
        pool.create_sequence(sid, max_seq)
    k = torch.randn(bs, seq_len, h_kv, d, dtype=torch.bfloat16)
    v = torch.randn(bs, seq_len, h_kv, d, dtype=torch.bfloat16)
    pool.cache_update(seq_ids, k, v, [])
    return pool, seq_ids, k, v


class TestSlabCausalAttention(TestCase):
    def test_prefill_accuracy(self):
        """Prefill matches PyTorch SDPA within BF16 tolerance."""
        BS, S, H_q, H_kv, D = 1, 32, 8, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)

        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_causal_attention(q, k_exp, v_exp, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_prefill_accuracy_gqa_hd128(self):
        """Llama-3.1-8B config: NQ=32, NKV=8, HD=128, block_size=64."""
        BS, S, H_q, H_kv, D = 1, 128, 32, 8, 128
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D, blk_size=64)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [S], [], scale, 0, torch.tensor([]), 0)

        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_causal_attention(q, k_exp, v_exp, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_prefill_chunked_attention(self):
        """Chunked (local) prefill: q attends only within its own chunk."""
        BS, S, H_q, H_kv, D = 1, 48, 8, 4, 64
        CHUNK = 16
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), CHUNK)

        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_chunked_attention(q, k_exp, v_exp, scale, CHUNK)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_decode_after_prefill(self):
        """Decode step matches reference after prefill."""
        BS, S, H_q, H_kv, D = 1, 64, 8, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(BS, S, H_kv, D)

        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_dec, v_dec, [])

        q_dec = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q_dec, [], [], scale, 0, torch.tensor([]), 0)

        k_full = torch.cat([k_pf, k_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        v_full = torch.cat([v_pf, v_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_causal_attention(q_dec, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_decode_accuracy_bs8_gqa(self):
        """BS=8 decode with GQA (n_rep=4)."""
        BS, S, H_q, H_kv, D = 8, 64, 32, 8, 128
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(BS, S, H_kv, D, blk_size=64)

        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_dec, v_dec, [])

        q_dec = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q_dec, [], [], scale, 0, torch.tensor([]), 0)

        k_full = torch.cat([k_pf, k_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        v_full = torch.cat([v_pf, v_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_causal_attention(q_dec, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_decode_accuracy_mha(self):
        """MHA (n_rep=1), triggers DECODE_HEAD dispatch path."""
        BS, S, H_q, H_kv, D = 2, 32, 8, 8, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(BS, S, H_kv, D)

        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_dec, v_dec, [])

        q_dec = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q_dec, [], [], scale, 0, torch.tensor([]), 0)

        k_full = torch.cat([k_pf, k_dec], dim=1)
        v_full = torch.cat([v_pf, v_dec], dim=1)
        ref_out = _reference_causal_attention(q_dec, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_decode_accuracy_head_dim_256(self):
        """head_dim=256 exercises non-128 fallback paths in SV accumulation."""
        BS, S, H_q, H_kv, D = 1, 32, 4, 4, 256
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(BS, S, H_kv, D)

        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_dec, v_dec, [])

        q_dec = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q_dec, [], [], scale, 0, torch.tensor([]), 0)

        k_full = torch.cat([k_pf, k_dec], dim=1)
        v_full = torch.cat([v_pf, v_dec], dim=1)
        ref_out = _reference_causal_attention(q_dec, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_multi_token_decode_accuracy(self):
        """MTD path (1 < q_len <= 64) matches reference."""
        BS, H_q, H_kv, D = 1, 8, 4, 64
        MTD_LEN = 8
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(BS, 32, H_kv, D)

        k_mtd = torch.randn(BS, MTD_LEN, H_kv, D, dtype=torch.bfloat16)
        v_mtd = torch.randn(BS, MTD_LEN, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_mtd, v_mtd, [])

        q_mtd = torch.randn(BS, MTD_LEN, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(
            seq_ids, q_mtd, [MTD_LEN], [], scale, 0, torch.tensor([]), 0
        )

        k_full = torch.cat([k_pf, k_mtd], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        v_full = torch.cat([v_pf, v_mtd], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        ref_out = _reference_causal_attention(q_mtd, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_batched_decode_no_nan(self):
        """Multiple sequences in a single decode call produce valid output."""
        BS, H_q, H_kv, D = 4, 8, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool = _create_pool(total_blocks=256, num_kv_heads=H_kv, head_dim=D)
        seq_ids = list(range(BS))
        for sid in seq_ids:
            pool.create_sequence(sid, 256)
            pool.cache_update(
                [sid],
                torch.randn(1, 32, H_kv, D, dtype=torch.bfloat16),
                torch.randn(1, 32, H_kv, D, dtype=torch.bfloat16),
                [],
            )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        out = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        self.assertEqual(out.shape, (BS, 1, H_q, D))
        self.assertFalse(torch.isnan(out).any())

    def test_long_decode_across_blocks(self):
        """Decode across multiple block boundaries stays within BF16 bounds."""
        BS, H_q, H_kv, D = 1, 4, 4, 64
        scale = 1.0 / math.sqrt(D)
        PREFILL = 16
        DECODE_STEPS = 64

        pool, seq_ids, k_pf, v_pf = _setup_pool_with_kv(
            BS, PREFILL, H_kv, D, blk_size=16, max_seq=PREFILL + DECODE_STEPS + 64
        )

        all_k, all_v = [k_pf], [v_pf]
        for _ in range(DECODE_STEPS):
            k_new = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
            v_new = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
            pool.cache_update(seq_ids, k_new, v_new, [])
            all_k.append(k_new)
            all_v.append(v_new)

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)

        k_full = torch.cat(all_k, dim=1)
        v_full = torch.cat(all_v, dim=1)
        ref_out = _reference_causal_attention(q, k_full, v_full, scale)

        self.assertEqual(slab_out, ref_out, atol=BF16_ATOL, rtol=BF16_RTOL)


def _reference_causal_attention_f32(q, k, v, scale):
    """FP32 reference returning fp32 (for fp16 comparison)."""
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]
    q_f, k_f, v_f = (
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
    )
    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
    q_pos = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_pos = torch.arange(kv_len).unsqueeze(0)
    scores = scores.masked_fill(
        (kv_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf")
    )
    out = torch.matmul(torch.softmax(scores, dim=-1), v_f)
    return out.transpose(1, 2)


def _fp16_simd_ok():
    return bool(torch.ops.pace.cpu_has_avx512fp16())


class TestSlabFp16PrefillAccuracy(TestCase):
    """FP16 prefill numerical correctness vs an FP32 reference (oneDNN BRGeMM)."""

    FP16_ATOL = 0.02
    FP16_RTOL = 2e-2

    def _run_prefill(self, S, H_q, H_kv, D, blk_size):
        if not _fp16_simd_ok():
            self.skipTest("CPU lacks AVX512_FP16; FP16 SLAB path unsupported")
        scale = 1.0 / math.sqrt(D)
        bps = (S + 256 + blk_size - 1) // blk_size
        pool = _create_pool(bps + 64, H_kv, D, blk_size, dtype=torch.float16)
        pool.create_sequence(0, S + 256)
        k = torch.randn(1, S, H_kv, D, dtype=torch.float16)
        v = torch.randn(1, S, H_kv, D, dtype=torch.float16)
        pool.cache_update([0], k, v, [])
        q = torch.randn(1, S, H_q, D, dtype=torch.float16)
        slab_out = pool.attention([0], q, [S], [], scale, 0, torch.tensor([]))

        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_causal_attention_f32(q, k_exp, v_exp, scale)
        self.assertEqual(
            slab_out.float(), ref, atol=self.FP16_ATOL, rtol=self.FP16_RTOL
        )

    def test_fp16_prefill_gqa_hd128(self):
        """Llama-3.1-8B config: NQ=32, NKV=8, HD=128, block_size=64."""
        self._run_prefill(S=128, H_q=32, H_kv=8, D=128, blk_size=64)

    def test_fp16_prefill_gqa_hd64(self):
        """HD=64 (e.g. Qwen2.5) prefill across multiple blocks."""
        self._run_prefill(S=192, H_q=8, H_kv=2, D=64, blk_size=64)

    def _run_decode(self, S, H_q, H_kv, D, blk_size):
        if not _fp16_simd_ok():
            self.skipTest("CPU lacks AVX512_FP16; FP16 SLAB path unsupported")
        scale = 1.0 / math.sqrt(D)
        bps = (S + 256 + blk_size - 1) // blk_size
        pool = _create_pool(bps + 64, H_kv, D, blk_size, dtype=torch.float16)
        pool.create_sequence(0, S + 256)
        k_pf = torch.randn(1, S, H_kv, D, dtype=torch.float16)
        v_pf = torch.randn(1, S, H_kv, D, dtype=torch.float16)
        pool.cache_update([0], k_pf, v_pf, [])

        k_dec = torch.randn(1, 1, H_kv, D, dtype=torch.float16)
        v_dec = torch.randn(1, 1, H_kv, D, dtype=torch.float16)
        pool.cache_update([0], k_dec, v_dec, [])
        q_dec = torch.randn(1, 1, H_q, D, dtype=torch.float16)
        slab_out = pool.attention([0], q_dec, [], [], scale, 0, torch.tensor([]))

        k_full = torch.cat([k_pf, k_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        v_full = torch.cat([v_pf, v_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_causal_attention_f32(q_dec, k_full, v_full, scale)
        self.assertEqual(
            slab_out.float(), ref, atol=self.FP16_ATOL, rtol=self.FP16_RTOL
        )

    def test_fp16_decode_gqa_hd128(self):
        """FP16 decode after prefill (GQA, HD=128)."""
        self._run_decode(S=64, H_q=32, H_kv=8, D=128, blk_size=64)

    def test_fp16_decode_mha_hd64(self):
        """FP16 decode MHA path (n_rep=1)."""
        self._run_decode(S=32, H_q=8, H_kv=8, D=64, blk_size=16)


class TestSlabSlidingWindowAttention(TestCase):
    def test_sliding_window_changes_output(self):
        BS, H_q, H_kv, D = 1, 4, 4, 64
        window = 8
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, 40, H_kv, D, blk_size=16)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        out_full = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        out_windowed = pool.attention(
            seq_ids, q, [], [], scale, window, torch.tensor([]), 0
        )

        self.assertEqual(out_full.shape, out_windowed.shape)
        self.assertFalse(
            torch.allclose(out_full.float(), out_windowed.float(), atol=1e-3)
        )

    def test_sliding_window_prefill(self):
        BS, S, H_q, H_kv, D = 1, 64, 4, 4, 64
        window = 16
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D, blk_size=16)

        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        out_full = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        out_windowed = pool.attention(
            seq_ids, q, [], [], scale, window, torch.tensor([]), 0
        )

        self.assertFalse(
            torch.allclose(out_full.float(), out_windowed.float(), atol=1e-3)
        )

    def test_sliding_window_decode_no_nan(self):
        BS, H_q, H_kv, D = 1, 4, 4, 64
        window = 8
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, 40, H_kv, D, blk_size=16)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        out = pool.attention(seq_ids, q, [], [], scale, window, torch.tensor([]), 0)
        self.assertFalse(torch.isnan(out).any())


class TestSlabSinksAttention(TestCase):
    def test_sinks_changes_output(self):
        BS, S, H_q, H_kv, D = 1, 16, 4, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        sinks = torch.ones(H_q, dtype=torch.float32) * 5.0

        out_no_sinks = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        out_with_sinks = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)

        self.assertFalse(
            torch.allclose(out_no_sinks.float(), out_with_sinks.float(), atol=1e-3)
        )

    def test_sinks_during_prefill(self):
        BS, S, H_q, H_kv, D = 1, 32, 4, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)

        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        sinks = torch.ones(H_q, dtype=torch.float32) * 5.0

        out_no_sinks = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        out_with_sinks = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)

        self.assertFalse(
            torch.allclose(out_no_sinks.float(), out_with_sinks.float(), atol=1e-3)
        )


class TestSlabCombinedSlidingAndSinks(TestCase):
    def test_combined_sliding_and_sinks(self):
        BS, H_q, H_kv, D = 1, 4, 4, 64
        window = 8
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, 20, H_kv, D)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        sinks = torch.ones(H_q, dtype=torch.float32) * 3.0
        out = pool.attention(seq_ids, q, [], [], scale, window, sinks, 0)
        self.assertEqual(out.shape, (BS, 1, H_q, D))
        self.assertFalse(torch.isnan(out).any())

    def test_sinks_differ_from_no_sinks(self):
        BS, H_q, H_kv, D = 1, 4, 4, 64
        scale = 1.0 / math.sqrt(D)

        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, 20, H_kv, D)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )

        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        sinks = torch.ones(H_q, dtype=torch.float32) * 3.0

        out_plain = pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0)
        out_sinks = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)

        self.assertFalse(
            torch.allclose(out_plain.float(), out_sinks.float(), atol=1e-3)
        )


class TestSlabAttentionScale(TestCase):
    def test_custom_scale_forwarded_to_pool(self):
        opconfig = MagicMock()
        opconfig.attention = AttentionBackendType.SLAB
        scale = 0.125
        attention = Attention(
            num_heads=4,
            num_kv_heads=2,
            head_dim=64,
            opconfig=opconfig,
            scale=scale,
        )
        layer_view = MagicMock()
        layer_view.query_lens = None
        layer_view.attend.return_value = torch.empty(1, 1, 4, 64)
        Q = torch.randn(1, 1, 4, 64)
        K = torch.randn(1, 1, 2, 64)
        V = torch.randn(1, 1, 2, 64)

        attention(Q, K, V, layer_view, torch.zeros(1, 1, dtype=torch.long))

        self.assertEqual(layer_view.attend.call_args.args[1], scale)


class TestSlabRaggedPadding(TestCase):
    """Test left-padding handling via q_start_offsets and cache_update src_offset."""

    def _run_padded_vs_individual(self, batch_sizes, head_config, blk_size=16):
        """Compare batched padded attention against per-sequence references.

        Creates sequences with random lengths, left-pads to max length,
        runs SLAB attention on the padded batch, and verifies each sequence
        matches a standalone non-padded run.
        """
        H_q, H_kv, D = head_config
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(42)

        for BS in batch_sizes:
            # Random per-sequence lengths between 3 and 20
            seq_lens = [torch.randint(3, 21, (1,)).item() for _ in range(BS)]
            max_len = max(seq_lens)

            # Per-sequence reference: run each independently (no padding)
            ref_outputs = []
            for i in range(BS):
                S = seq_lens[i]
                bps = (S + 256 + blk_size - 1) // blk_size
                pool_i = _create_pool(bps + 4, H_kv, D, blk_size)
                pool_i.create_sequence(0, S + 256)
                k_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
                v_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
                q_i = torch.randn(1, S, H_q, D, dtype=torch.bfloat16)
                pool_i.cache_update([0], k_i, v_i, [S])
                out_i = pool_i.attention(
                    [0], q_i, [S], [], scale, 0, torch.tensor([]), 0
                )
                ref_outputs.append((q_i, k_i, v_i, out_i))

            # Batched padded: left-pad all sequences to max_len
            Q_padded = torch.zeros(BS, max_len, H_q, D, dtype=torch.bfloat16)
            K_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
            V_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
            for i in range(BS):
                S = seq_lens[i]
                q_i, k_i, v_i, _ = ref_outputs[i]
                Q_padded[i, max_len - S :] = q_i[0]
                K_padded[i, max_len - S :] = k_i[0]
                V_padded[i, max_len - S :] = v_i[0]

            # Create batched pool and run with seq_lens (triggers offset logic)
            bps = (max_len + 256 + blk_size - 1) // blk_size
            pool = _create_pool(bps * BS + 64, H_kv, D, blk_size)
            seq_ids = list(range(BS))
            for sid in seq_ids:
                pool.create_sequence(sid, max_len + 256)
            pool.cache_update(seq_ids, K_padded, V_padded, seq_lens)
            batched_out = pool.attention(
                seq_ids, Q_padded, seq_lens, [], scale, 0, torch.tensor([]), 0
            )

            # Verify each sequence matches its standalone reference
            for i in range(BS):
                S = seq_lens[i]
                _, _, _, ref_out = ref_outputs[i]
                slab_seq = batched_out[i, max_len - S :]
                self.assertEqual(
                    slab_seq,
                    ref_out[0],
                    atol=BF16_ATOL,
                    rtol=BF16_RTOL,
                    msg=f"BS={BS}, seq {i} (len={S}) mismatch",
                )

    def test_padded_mha(self):
        """MHA (n_rep=1) with random left-padding, multiple batch sizes."""
        self._run_padded_vs_individual([2, 4, 8], (4, 4, 64))

    def test_padded_gqa(self):
        """GQA (n_rep=4) with random left-padding, multiple batch sizes."""
        self._run_padded_vs_individual([2, 4, 8], (8, 2, 64))

    def test_padded_gqa_hd128(self):
        """GQA with head_dim=128 and random left-padding."""
        self._run_padded_vs_individual([2, 4], (32, 8, 128), blk_size=64)

    def test_padded_extreme_padding(self):
        """Test with extreme padding ratios (short seqs padded to long max)."""
        H_q, H_kv, D = 4, 4, 64
        scale = 1.0 / math.sqrt(D)
        blk_size = 16
        torch.manual_seed(123)

        # seq_lens: 3, 3, 3, 50 → max_len=50, extreme padding for first 3
        seq_lens = [3, 3, 3, 50]
        BS = len(seq_lens)
        max_len = max(seq_lens)

        # Per-sequence references
        ref_outputs = []
        for i in range(BS):
            S = seq_lens[i]
            bps = (S + 256 + blk_size - 1) // blk_size
            pool_i = _create_pool(bps + 4, H_kv, D, blk_size)
            pool_i.create_sequence(0, S + 256)
            k_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
            v_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
            q_i = torch.randn(1, S, H_q, D, dtype=torch.bfloat16)
            pool_i.cache_update([0], k_i, v_i, [S])
            out_i = pool_i.attention([0], q_i, [S], [], scale, 0, torch.tensor([]), 0)
            ref_outputs.append((q_i, k_i, v_i, out_i))

        # Batched padded
        Q_padded = torch.zeros(BS, max_len, H_q, D, dtype=torch.bfloat16)
        K_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
        V_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
        for i in range(BS):
            S = seq_lens[i]
            q_i, k_i, v_i, _ = ref_outputs[i]
            Q_padded[i, max_len - S :] = q_i[0]
            K_padded[i, max_len - S :] = k_i[0]
            V_padded[i, max_len - S :] = v_i[0]

        bps = (max_len + 256 + blk_size - 1) // blk_size
        pool = _create_pool(bps * BS + 64, H_kv, D, blk_size)
        seq_ids = list(range(BS))
        for sid in seq_ids:
            pool.create_sequence(sid, max_len + 256)
        pool.cache_update(seq_ids, K_padded, V_padded, seq_lens)
        batched_out = pool.attention(
            seq_ids, Q_padded, seq_lens, [], scale, 0, torch.tensor([]), 0
        )

        for i in range(BS):
            S = seq_lens[i]
            _, _, _, ref_out = ref_outputs[i]
            slab_seq = batched_out[i, max_len - S :]
            self.assertEqual(
                slab_seq,
                ref_out[0],
                atol=BF16_ATOL,
                rtol=BF16_RTOL,
                msg=f"Extreme padding: seq {i} (len={S}, padded to {max_len})",
            )


def _reference_sliding_window_attention(q, k, v, scale, window):
    """FP32 reference for causal sliding-window attention."""
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]
    q_f = q.transpose(1, 2).float()
    k_f = k.transpose(1, 2).float()
    v_f = v.transpose(1, 2).float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale

    q_positions = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_positions = torch.arange(kv_len).unsqueeze(0)
    causal = kv_positions > q_positions
    outside_window = (q_positions - kv_positions) >= window
    mask = causal | outside_window
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v_f)
    return out.transpose(1, 2).to(torch.bfloat16)


class TestSlabSlidingWindowCorrectness(TestCase):
    """Verify sliding window attention matches a reference implementation."""

    def test_sliding_window_decode_correctness(self):
        """Decode with sliding window matches reference."""
        BS, S, H_q, H_kv, D = 1, 32, 4, 4, 64
        window = 8
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(42)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(
            seq_ids, q, [], [], scale, window, torch.tensor([]), 0
        )

        # Re-seed and regenerate to match pool data
        torch.manual_seed(42)
        pool2, seq_ids2, k2, v2 = _setup_pool_with_kv(BS, S, H_kv, D)
        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        q2 = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)

        full_k = torch.cat([k2, k_dec], dim=1)
        full_v = torch.cat([v2, v_dec], dim=1)
        k_exp = full_k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = full_v.repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_sliding_window_attention(q2, k_exp, v_exp, scale, window)

        self.assertEqual(slab_out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_sliding_window_prefill_correctness(self):
        """Prefill with sliding window matches reference."""
        BS, S, H_q, H_kv, D = 1, 32, 4, 4, 64
        window = 8
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(42)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(
            seq_ids, q, [], [], scale, window, torch.tensor([]), 0
        )

        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_sliding_window_attention(q, k_exp, v_exp, scale, window)

        self.assertEqual(slab_out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)


def _reference_sink_attention(q, k, v, scale, sinks):
    """FP32 reference for causal attention with per-head sink biases.

    The C++ implementation prepends a virtual token with score=sink_bias
    and V=zeros to the online softmax.  In closed form, this is equivalent
    to: attn_weights = softmax([sink_bias, real_scores...]) and
    output = attn_weights[1:] @ V  (virtual token contributes zero to V).
    """
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]
    q_f = q.transpose(1, 2).float()  # [bs, h, q, d]
    k_f = k.transpose(1, 2).float()
    v_f = v.transpose(1, 2).float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale  # [bs, h, q, kv]

    q_pos = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_pos = torch.arange(kv_len).unsqueeze(0)
    causal_mask = kv_pos > q_pos
    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    # Prepend virtual sink score per head: [bs, h, q, 1+kv]
    sink_col = sinks.view(1, h, 1, 1).float().expand(bs, h, q_len, 1)
    scores_with_sink = torch.cat([sink_col, scores], dim=-1)

    attn = torch.softmax(scores_with_sink, dim=-1)  # [bs, h, q, 1+kv]

    # Virtual token V=0, so only the real kv slice contributes
    out = torch.matmul(attn[:, :, :, 1:], v_f)  # [bs, h, q, d]
    return out.transpose(1, 2).to(torch.bfloat16)


class TestSlabSinksCorrectness(TestCase):
    """Verify attention sinks match the reference virtual-token formulation."""

    def test_sinks_decode_correctness(self):
        """Decode with sinks matches reference (virtual zero-V token formulation)."""
        BS, S, H_q, H_kv, D = 1, 32, 4, 4, 64
        scale = 1.0 / math.sqrt(D)
        sinks = torch.ones(H_q, dtype=torch.float32) * 3.0
        torch.manual_seed(42)

        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        pool.cache_update(
            seq_ids,
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16),
            [],
        )
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)

        torch.manual_seed(42)
        _, _, k2, v2 = _setup_pool_with_kv(BS, S, H_kv, D)
        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        q2 = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)

        full_k = torch.cat([k2, k_dec], dim=1)
        full_v = torch.cat([v2, v_dec], dim=1)
        k_exp = full_k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = full_v.repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_sink_attention(q2, k_exp, v_exp, scale, sinks)

        self.assertEqual(slab_out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        zero_sinks = torch.zeros_like(sinks)
        zero_out = pool.attention(seq_ids, q, [], [], scale, 0, zero_sinks, 0)
        zero_ref = _reference_sink_attention(q2, k_exp, v_exp, scale, zero_sinks)
        self.assertEqual(zero_out, zero_ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_sinks_splitk_decode_correctness(self):
        if torch.get_num_threads() < 4:
            self.skipTest("Split-K requires at least four OpenMP threads")

        BS, S, H_q, H_kv, D = 1, 64, 4, 1, 64
        scale = 1.0 / math.sqrt(D)
        sinks = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        torch.manual_seed(42)

        with patch.dict(os.environ, {"SLAB_MAX_SPLITS": "4"}):
            pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)

        k_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        v_dec = torch.randn(BS, 1, H_kv, D, dtype=torch.bfloat16)
        pool.cache_update(seq_ids, k_dec, v_dec, [])
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)

        full_k = torch.cat([k, k_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        full_v = torch.cat([v, v_dec], dim=1).repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_sink_attention(q, full_k, full_v, scale, sinks)

        self.assertEqual(slab_out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        zero_sinks = torch.zeros_like(sinks)
        zero_out = pool.attention(seq_ids, q, [], [], scale, 0, zero_sinks, 0)
        zero_ref = _reference_sink_attention(q, full_k, full_v, scale, zero_sinks)
        self.assertEqual(zero_out, zero_ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_zero_sinks_prefill_correctness(self):
        BS, S, H_q, H_kv, D = 1, 128, 8, 2, 64
        scale = 1.0 / math.sqrt(D)
        sinks = torch.zeros(H_q, dtype=torch.float32)
        torch.manual_seed(43)
        pool, seq_ids, k, v = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)

        slab_out = pool.attention(seq_ids, q, [], [], scale, 0, sinks, 0)
        k_exp = k.repeat_interleave(H_q // H_kv, dim=2)
        v_exp = v.repeat_interleave(H_q // H_kv, dim=2)
        ref = _reference_sink_attention(q, k_exp, v_exp, scale, sinks)

        self.assertEqual(slab_out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_splitk_capacity_boundary(self):
        num_threads = torch.get_num_threads()
        if num_threads < 16:
            self.skipTest("Split-K capacity boundary requires 16 OpenMP threads")

        BS = num_threads // 4 + 1
        S, H_q, H_kv, D = 64, 16, 1, 64
        with patch.dict(os.environ, {"SLAB_MAX_SPLITS": "4"}):
            pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)

        out = pool.attention(seq_ids, q, [], [], D**-0.5, 0, torch.tensor([]), 0)

        self.assertEqual(out.shape, q.shape)


class TestSlabQStartOffsets(TestCase):
    """Test q_start_offsets with non-empty values for 4D padded input."""

    def test_4d_padded_matches_individual(self):
        """4D padded Q with offset-based attention matches per-sequence results."""
        H_q, H_kv, D = 8, 4, 64
        scale = 1.0 / math.sqrt(D)
        blk_size = 16
        torch.manual_seed(42)

        # Two sequences with different lengths
        seq_lens = [5, 12]
        BS = len(seq_lens)
        max_len = max(seq_lens)

        # Per-sequence reference
        ref_outputs = []
        for i in range(BS):
            S = seq_lens[i]
            bps = (S + 256 + blk_size - 1) // blk_size
            pool_i = _create_pool(bps + 4, H_kv, D, blk_size)
            pool_i.create_sequence(0, S + 256)
            k_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
            v_i = torch.randn(1, S, H_kv, D, dtype=torch.bfloat16)
            q_i = torch.randn(1, S, H_q, D, dtype=torch.bfloat16)
            pool_i.cache_update([0], k_i, v_i, [S])
            out_i = pool_i.attention([0], q_i, [S], [], scale, 0, torch.tensor([]), 0)
            ref_outputs.append((q_i, k_i, v_i, out_i))

        # Batched with explicit q_start_offsets
        Q_padded = torch.zeros(BS, max_len, H_q, D, dtype=torch.bfloat16)
        K_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
        V_padded = torch.zeros(BS, max_len, H_kv, D, dtype=torch.bfloat16)
        for i in range(BS):
            S = seq_lens[i]
            q_i, k_i, v_i, _ = ref_outputs[i]
            Q_padded[i, max_len - S :] = q_i[0]
            K_padded[i, max_len - S :] = k_i[0]
            V_padded[i, max_len - S :] = v_i[0]

        bps = (max_len + 256 + blk_size - 1) // blk_size
        pool = _create_pool(bps * BS + 64, H_kv, D, blk_size)
        pool_seq_ids = list(range(BS))
        for sid in pool_seq_ids:
            pool.create_sequence(sid, max_len + 256)
        pool.cache_update(pool_seq_ids, K_padded, V_padded, seq_lens)

        # Pass non-empty q_start_offsets explicitly
        q_offsets = [i * max_len + (max_len - seq_lens[i]) for i in range(BS)]
        batched_out = pool.attention(
            pool_seq_ids,
            Q_padded.reshape(BS * max_len, H_q, D),
            seq_lens,
            q_offsets,
            scale,
            0,
            torch.tensor([]),
            0,
        )
        batched_out = batched_out.reshape(BS, max_len, H_q, D)

        for i in range(BS):
            S = seq_lens[i]
            _, _, _, ref_out = ref_outputs[i]
            slab_seq = batched_out[i, max_len - S :]
            self.assertEqual(
                slab_seq,
                ref_out[0],
                atol=BF16_ATOL,
                rtol=BF16_RTOL,
                msg=f"seq {i} (len={S}) with explicit q_start_offsets",
            )


class TestSlabAttentionOutBuffer(TestCase):
    def _run_pair(
        self,
        q_shape,
        kv_shape,
        *,
        sliding_window=0,
        sinks=None,
        chunk_size=0,
    ):
        bs, q_len, h_q, d = q_shape
        _, kv_len, h_kv, _ = kv_shape
        scale = 1.0 / math.sqrt(d)
        torch.manual_seed(0)
        pool, seq_ids, _, _ = _setup_pool_with_kv(bs, kv_len, h_kv, d)
        q = torch.randn(bs, q_len, h_q, d, dtype=torch.bfloat16)
        sinks_t = sinks if sinks is not None else torch.tensor([])

        ref = pool.attention(
            seq_ids, q, [], [], scale, sliding_window, sinks_t, chunk_size
        )

        out = torch.full(ref.shape, float("nan"), dtype=torch.bfloat16)
        ret = pool.attention(
            seq_ids, q, [], [], scale, sliding_window, sinks_t, chunk_size, out
        )
        return ref, out, ret

    def test_out_buffer_matches_allocate_3d_prefill(self):
        BS, S, H_q, H_kv, D = 1, 32, 8, 4, 64
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(0)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS * S, H_q, D, dtype=torch.bfloat16)

        ref = pool.attention(seq_ids, q, [S], [], scale, 0, torch.tensor([]))
        out = torch.full(ref.shape, float("nan"), dtype=torch.bfloat16)
        ret = pool.attention(seq_ids, q, [S], [], scale, 0, torch.tensor([]), 0, out)

        self.assertEqual(ret.data_ptr(), out.data_ptr())
        self.assertEqual(ret, ref, atol=0, rtol=0)

    def test_out_buffer_skips_zero_for_fully_covered_output(self):
        BS, S, H_q, H_kv, D = 1, 32, 8, 4, 64
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS * S, H_q, D, dtype=torch.bfloat16)
        out = torch.full_like(q, float("nan"))
        sinks = torch.tensor([])

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            acc_events=True,
        ) as profile:
            pool.attention(seq_ids, q, [S], [], scale, 0, sinks, 0, out)

        event_names = {event.key for event in profile.key_averages()}
        self.assertNotIn("aten::zero_", event_names)
        self.assertFalse(torch.isnan(out).any())

    def test_out_buffer_matches_allocate_decode_gqa(self):
        ref, out, ret = self._run_pair((8, 1, 8, 64), (8, 32, 4, 64))
        self.assertEqual(ret.data_ptr(), out.data_ptr())
        self.assertEqual(ret, ref, atol=0, rtol=0)

    def test_out_buffer_matches_allocate_chunked_prefill(self):
        ref, out, ret = self._run_pair((1, 48, 8, 64), (1, 48, 4, 64), chunk_size=16)
        self.assertEqual(ret.data_ptr(), out.data_ptr())
        self.assertEqual(ret, ref, atol=0, rtol=0)

    def test_out_buffer_zeroes_when_kv_is_shorter_than_query(self):
        S, H_q, H_kv, D = 3, 4, 4, 64
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(1, 1, H_kv, D)
        q = torch.randn(S, H_q, D, dtype=torch.bfloat16)

        ref = pool.attention(seq_ids, q, [S], [], scale, 0, torch.tensor([]))
        out = torch.full_like(ref, float("nan"))
        ret = pool.attention(seq_ids, q, [S], [], scale, 0, torch.tensor([]), 0, out)

        self.assertEqual(ret, ref, atol=0, rtol=0)
        self.assertFalse(torch.isnan(ret).any())

    def test_out_buffer_matches_allocate_4d_padded(self):
        BS, S, H_q, H_kv, D = 2, 16, 4, 4, 64
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(0)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, S, H_q, D, dtype=torch.bfloat16)
        query_lens = [S, S // 2]

        ref = pool.attention(seq_ids, q, query_lens, [], scale, 0, torch.tensor([]))
        out = torch.full(ref.shape, float("nan"), dtype=torch.bfloat16)
        ret = pool.attention(
            seq_ids, q, query_lens, [], scale, 0, torch.tensor([]), 0, out
        )

        self.assertEqual(ret.shape, ref.shape)
        self.assertEqual(ret.data_ptr(), out.data_ptr())
        self.assertEqual(ret, ref, atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(ret[1, : S - query_lens[1]]).item(), 0)

    def test_out_buffer_rejects_wrong_dtype(self):
        BS, S, H_q, H_kv, D = 1, 4, 4, 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        bad_out = torch.empty((BS, 1, H_q, D), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "BFloat16"):
            pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0, bad_out)

    def test_out_buffer_rejects_wrong_numel(self):
        BS, S, H_q, H_kv, D = 1, 4, 4, 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        bad_out = torch.empty((BS, 1, H_q, D + 1), dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "numel"):
            pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0, bad_out)

    def test_out_buffer_rejects_non_contiguous(self):
        BS, S, H_q, H_kv, D = 1, 4, 4, 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        bad_out = torch.empty((BS, 1, H_q, D * 2), dtype=torch.bfloat16)[..., ::2]
        self.assertFalse(bad_out.is_contiguous())
        self.assertEqual(bad_out.numel(), BS * 1 * H_q * D)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0, bad_out)

    def test_out_buffer_rejects_non_contiguous_3d(self):
        BS, S, H_q, H_kv, D = 1, 4, 4, 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, H_q, D, dtype=torch.bfloat16)
        bad_out = torch.empty((BS, H_q, D * 2), dtype=torch.bfloat16)[..., ::2]
        self.assertFalse(bad_out.is_contiguous())
        self.assertEqual(bad_out.numel(), BS * H_q * D)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            pool.attention(seq_ids, q, [BS], [], scale, 0, torch.tensor([]), 0, bad_out)

    def test_out_buffer_rejects_non_cpu(self):
        BS, S, H_q, H_kv, D = 1, 4, 4, 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(BS, S, H_kv, D)
        q = torch.randn(BS, 1, H_q, D, dtype=torch.bfloat16)
        bad_out = torch.empty((BS, 1, H_q, D), dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(RuntimeError, "CPU"):
            pool.attention(seq_ids, q, [], [], scale, 0, torch.tensor([]), 0, bad_out)

    def test_out_buffer_rejects_query_overlap(self):
        H, D = 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(1, 1, H, D)

        exact = torch.randn(1, H, D, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "must not overlap query"):
            pool.attention(
                seq_ids, exact, [1], [], scale, 0, torch.tensor([]), 0, exact
            )

        storage = torch.randn(H * D + 1, dtype=torch.bfloat16)
        query = storage[:-1].view(1, H, D)
        out = storage[1:].view(1, H, D)
        self.assertTrue(query.is_contiguous())
        self.assertTrue(out.is_contiguous())
        with self.assertRaisesRegex(RuntimeError, "must not overlap query"):
            pool.attention(seq_ids, query, [1], [], scale, 0, torch.tensor([]), 0, out)

    def test_zero_token_out_buffer_preserves_alias(self):
        H, D = 4, 32
        pool = _create_pool(num_kv_heads=H, head_dim=D)
        pool.create_sequence(0, 1)
        query = torch.empty((0, H, D), dtype=torch.bfloat16)
        out = torch.empty_like(query)

        ret = pool.attention([0], query, [0], [], 1.0, 0, torch.tensor([]), 0, out)

        self.assertEqual(
            ret.untyped_storage()._cdata,
            out.untyped_storage()._cdata,
        )


class TestSlabAttentionInputValidation(TestCase):
    def test_query_must_be_cpu_and_contiguous(self):
        H, D = 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(1, 1, H, D)

        non_contiguous = torch.empty((1, H, D * 2), dtype=torch.bfloat16)[..., ::2]
        with self.assertRaisesRegex(RuntimeError, "query must be contiguous"):
            pool.attention(
                seq_ids,
                non_contiguous,
                [1],
                [],
                scale,
                0,
                torch.tensor([]),
            )

        non_cpu = torch.empty((1, H, D), dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(RuntimeError, "query must be a CPU tensor"):
            pool.attention(seq_ids, non_cpu, [1], [], scale, 0, torch.tensor([]))

    def test_sinks_must_be_cpu_and_contiguous(self):
        H, D = 4, 32
        scale = 1.0 / math.sqrt(D)
        pool, seq_ids, _, _ = _setup_pool_with_kv(1, 1, H, D)
        query = torch.randn(1, H, D, dtype=torch.bfloat16)

        non_contiguous = torch.empty(H * 2, dtype=torch.float32)[::2]
        with self.assertRaisesRegex(RuntimeError, "sinks must be contiguous"):
            pool.attention(seq_ids, query, [1], [], scale, 0, non_contiguous)

        non_cpu = torch.empty(H, dtype=torch.float32, device="meta")
        with self.assertRaisesRegex(RuntimeError, "sinks must be a CPU tensor"):
            pool.attention(seq_ids, query, [1], [], scale, 0, non_cpu)


def _reference_decode_attention(q, k, v, scale, window=0, chunk=0, sinks=None):
    """FP32 reference: causal, with optional sliding window, chunked (local)
    attention and sink column."""
    bs, q_len, h, d = q.shape
    kv_len = k.shape[1]
    q_f = q.transpose(1, 2).float()
    k_f = k.transpose(1, 2).float()
    v_f = v.transpose(1, 2).float()

    scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale

    q_pos = torch.arange(kv_len - q_len, kv_len).unsqueeze(1)
    kv_pos = torch.arange(kv_len).unsqueeze(0)
    mask = kv_pos > q_pos
    if window > 0:
        mask = mask | ((q_pos - kv_pos) >= window)
    if chunk > 0:
        mask = mask | ((q_pos // chunk) != (kv_pos // chunk))
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    if sinks is None:
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v_f).transpose(1, 2).to(torch.bfloat16)

    sink_col = sinks.view(1, h, 1, 1).float().expand(bs, h, q_len, 1)
    attn = torch.softmax(torch.cat([sink_col, scores], dim=-1), dim=-1)
    out = torch.matmul(attn[:, :, :, 1:], v_f)
    return out.transpose(1, 2).to(torch.bfloat16)


class TestSlabSplitKDecode(TestCase):
    """Single-token GQA decode on the split-K path (gpt-oss-20b shape: 64 Q
    heads over 8 KV heads), with sinks, sliding window and chunked attention.
    Split-K needs bs * num_kv < num_threads / 2."""

    H_KV, N_REP, D, BLK = 8, 8, 64, 16
    H_Q = H_KV * N_REP
    S = 512

    def setUp(self):
        if torch.get_num_threads() < 4 * self.H_KV:
            self.skipTest("Split-K at 8 KV heads requires at least 32 OpenMP threads")

    def _run(self, k, v, q, window, sinks, max_splits=None, chunk=0):
        env = {} if max_splits is None else {"SLAB_MAX_SPLITS": str(max_splits)}
        bs, kv_len = k.shape[0], k.shape[1]
        max_seq = kv_len + 64
        bps = (max_seq + self.BLK - 1) // self.BLK
        # SLAB_MAX_SPLITS is latched when the pool is built, so each split
        # count needs its own pool.
        with patch.dict(os.environ, env):
            if max_splits is None:
                os.environ.pop("SLAB_MAX_SPLITS", None)
            pool = _create_pool(bps * bs + 64, self.H_KV, self.D, self.BLK)
        seq_ids = list(range(bs))
        for sid in seq_ids:
            pool.create_sequence(sid, max_seq)
        pool.cache_update(seq_ids, k, v, [])
        sink_arg = sinks if sinks is not None else torch.tensor([])
        scale = 1.0 / math.sqrt(self.D)
        return pool.attention(seq_ids, q, [], [], scale, window, sink_arg, chunk)

    def _inputs(self, bs=1, seq_len=None):
        torch.manual_seed(1234)
        s = seq_len or self.S
        k = torch.randn(bs, s, self.H_KV, self.D, dtype=torch.bfloat16)
        v = torch.randn(bs, s, self.H_KV, self.D, dtype=torch.bfloat16)
        q = torch.randn(bs, 1, self.H_Q, self.D, dtype=torch.bfloat16)
        sinks = torch.randn(self.H_Q, dtype=torch.float32) * 2.0
        k_exp = k.repeat_interleave(self.N_REP, dim=2)
        v_exp = v.repeat_interleave(self.N_REP, dim=2)
        return k, v, q, sinks, k_exp, v_exp

    def _check(self, window, use_sinks, chunk=0, seq_len=None):
        k, v, q, sinks, k_exp, v_exp = self._inputs(seq_len=seq_len)
        sk = sinks if use_sinks else None
        scale = 1.0 / math.sqrt(self.D)
        ref = _reference_decode_attention(q, k_exp, v_exp, scale, window, chunk, sk)
        for max_splits in (2, 3, 4, 8, 16, 32):
            out = self._run(k, v, q, window, sk, max_splits, chunk)
            self.assertEqual(
                out,
                ref,
                atol=BF16_ATOL,
                rtol=BF16_RTOL,
                msg=f"seq_len={k.shape[1]} window={window} chunk={chunk} "
                f"sinks={use_sinks} max_splits={max_splits}",
            )

    def test_splitk_causal(self):
        self._check(window=0, use_sinks=False)

    def test_splitk_sinks(self):
        self._check(window=0, use_sinks=True)

    def test_splitk_sliding_window(self):
        self._check(window=128, use_sinks=False)

    def test_splitk_sliding_window_with_sinks(self):
        self._check(window=128, use_sinks=True)

    def test_splitk_window_partial_blocks(self):
        # q at position 512 sees [386, 513): live blocks 24..32, the first
        # with 2 masked tokens and the last holding 1 token.
        for use_sinks in (False, True):
            self._check(window=127, use_sinks=use_sinks, seq_len=513)

    def test_splitk_chunked(self):
        # q at position 511 sits in chunk [384, 512): 8 live blocks of 16
        self._check(window=0, use_sinks=False, chunk=128)

    def test_short_window_falls_back_to_head(self):
        # window 8 < BLK leaves one live block, too few to split
        self._check(window=8, use_sinks=True)

    def test_splitk_batched(self):
        """Larger batches use fewer splits, then GQA."""
        for bs in (1, 2, 4):
            k, v, q, sinks, k_exp, v_exp = self._inputs(bs)
            ref = _reference_decode_attention(
                q, k_exp, v_exp, 1.0 / math.sqrt(self.D), 0, 0, sinks
            )
            out = self._run(k, v, q, 0, sinks)
            self.assertEqual(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL, msg=f"bs={bs}")

    def test_mixed_batch_with_prefill(self):
        """Split-K decode sharing one call with multi-token or prefill rows:
        every row must match its solo result."""
        k, v, q, sinks, k_exp, v_exp = self._inputs()
        scale = 1.0 / math.sqrt(self.D)
        ref = _reference_decode_attention(q, k_exp, v_exp, scale, 0, 0, sinks)
        max_seq = self.S + 64
        bps = (max_seq + self.BLK - 1) // self.BLK
        for p_len in (2, 128, 512):
            torch.manual_seed(p_len)
            pk = torch.randn(1, p_len, self.H_KV, self.D, dtype=torch.bfloat16)
            pv = torch.randn_like(pk)
            pq = torch.randn(p_len, self.H_Q, self.D, dtype=torch.bfloat16)

            solo = _create_pool(bps + 64, self.H_KV, self.D, self.BLK)
            solo.create_sequence(0, max_seq)
            solo.cache_update([0], pk, pv, [])
            p_ref = solo.attention([0], pq, [p_len], [], scale, 0, sinks, 0)

            pool = _create_pool(2 * bps + 64, self.H_KV, self.D, self.BLK)
            pool.create_sequence(0, max_seq)
            pool.create_sequence(1, max_seq)
            pool.cache_update([0], k, v, [])
            pool.cache_update([1], pk, pv, [])
            q_all = torch.cat([q.view(1, self.H_Q, self.D), pq])
            out = pool.attention([0, 1], q_all, [1, p_len], [], scale, 0, sinks, 0)

            self.assertEqual(
                out[:1].view_as(ref),
                ref,
                atol=BF16_ATOL,
                rtol=BF16_RTOL,
                msg=f"decode row, p_len={p_len}",
            )
            self.assertEqual(out[1:], p_ref, atol=0, rtol=0, msg=f"p_len={p_len}")

    def test_splitk_invariant_to_split_count(self):
        k, v, q, sinks, _, _ = self._inputs()
        base = self._run(k, v, q, 0, sinks, 2)
        for max_splits in (3, 4, 8, 16, 32):
            out = self._run(k, v, q, 0, sinks, max_splits)
            self.assertEqual(
                out,
                base,
                atol=BF16_ATOL,
                rtol=BF16_RTOL,
                msg=f"max_splits={max_splits} disagrees with max_splits=2",
            )
