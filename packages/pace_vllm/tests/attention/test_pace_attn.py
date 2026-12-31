# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for `PaceAttentionBackend` static configuration, `PaceAttentionImpl`
constructor validation, and `PaceAttentionMetadata` dataclass shape."""

from __future__ import annotations

import unittest
from typing import Optional

import torch
from vllm.v1.attention.backend import AttentionType

from pace_vllm.v1.attention.backends.pace_attn import (
    PaceAttentionBackend,
    PaceAttentionImpl,
    PaceAttentionMetadata,
    PaceAttentionMetadataBuilder,
)


class TestPaceAttentionBackend(unittest.TestCase):
    def test_get_name_shadows_cpu_attn(self) -> None:
        # Lets vLLM's `AttentionBackendEnum[...]` lookup resolve without
        # adding a new PACE_SLAB enum value upstream.
        self.assertEqual(PaceAttentionBackend.get_name(), "CPU_ATTN")

    def test_supported_dtypes_is_bf16(self) -> None:
        self.assertEqual(
            PaceAttentionBackend.supported_dtypes,
            [torch.bfloat16, torch.float16],
        )

    def test_supports_decoder_only(self) -> None:
        self.assertTrue(PaceAttentionBackend.supports_attn_type(AttentionType.DECODER))
        # Encoder / cross-attention not in scope.
        self.assertFalse(PaceAttentionBackend.supports_attn_type(AttentionType.ENCODER))

    def test_supports_sink(self) -> None:
        self.assertTrue(PaceAttentionBackend.supports_sink())

    def test_supports_sliding_window(self) -> None:
        self.assertTrue(PaceAttentionBackend.supports_sliding_window())

    def test_get_supported_head_sizes(self) -> None:
        sizes = PaceAttentionBackend.get_supported_head_sizes()
        self.assertIn(64, sizes)
        self.assertIn(128, sizes)
        self.assertIn(256, sizes)

    def test_get_impl_cls(self) -> None:
        self.assertIs(PaceAttentionBackend.get_impl_cls(), PaceAttentionImpl)

    def test_get_builder_cls(self) -> None:
        self.assertIs(
            PaceAttentionBackend.get_builder_cls(), PaceAttentionMetadataBuilder
        )


class TestPaceAttentionImplInit(unittest.TestCase):
    def _make(self, **overrides) -> PaceAttentionImpl:
        kwargs = dict(num_heads=8, head_size=128, scale=0.1)
        kwargs.update(overrides)
        return PaceAttentionImpl(**kwargs)

    def test_num_kv_heads_defaults_to_num_heads(self) -> None:
        impl = self._make()
        self.assertEqual(impl.num_kv_heads, 8)
        self.assertEqual(impl.num_queries_per_kv, 1)

    def test_explicit_num_kv_heads_for_gqa(self) -> None:
        impl = self._make(num_kv_heads=2)
        self.assertEqual(impl.num_kv_heads, 2)
        self.assertEqual(impl.num_queries_per_kv, 4)

    def test_sliding_window_none_normalised_to_zero(self) -> None:
        impl = self._make(sliding_window=None)
        self.assertEqual(impl.sliding_window, 0)

    def test_sliding_window_int_passes_through(self) -> None:
        impl = self._make(sliding_window=512)
        self.assertEqual(impl.sliding_window, 512)

    def test_sinks_shape_must_match_num_heads(self) -> None:
        # 4 != num_heads=8 → ValueError.
        sinks = torch.zeros(4, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            self._make(sinks=sinks)

    def test_num_kv_heads_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "num_kv_heads must be positive"):
            self._make(num_kv_heads=0)
        with self.assertRaisesRegex(ValueError, "num_kv_heads must be positive"):
            self._make(num_kv_heads=-1)

    def test_num_kv_heads_must_divide_num_heads(self) -> None:
        # num_heads=8, num_kv_heads=3 -> 8 % 3 != 0 -> ValueError.
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            self._make(num_kv_heads=3)

    def test_sinks_correct_shape_accepted(self) -> None:
        sinks = torch.zeros(8, dtype=torch.bfloat16)
        impl = self._make(sinks=sinks)
        self.assertIs(impl.sinks, sinks)

    def test_no_sinks_default(self) -> None:
        self.assertIsNone(self._make().sinks)

    def test_logits_soft_cap_default_zero(self) -> None:
        self.assertEqual(self._make().logits_soft_cap, 0.0)

    def test_pool_starts_unbound(self) -> None:
        # _pace_pool is resolved on first forward; before that, None.
        self.assertIsNone(self._make()._pace_pool)


class TestPaceAttentionMetadata(unittest.TestCase):
    def test_full_construction(self) -> None:
        md = PaceAttentionMetadata(
            num_actual_tokens=10,
            query_start_loc=torch.tensor([0, 5, 10]),
            seq_lens=torch.tensor([5, 5]),
            num_reqs=2,
            query_lens=[5, 5],
            seq_ids=[1, 2],
        )
        self.assertEqual(md.num_actual_tokens, 10)
        self.assertEqual(md.num_reqs, 2)
        self.assertEqual(md.query_lens, [5, 5])
        self.assertEqual(md.seq_ids, [1, 2])

    def test_seq_ids_none_signals_warmup(self) -> None:
        md = PaceAttentionMetadata(
            num_actual_tokens=0,
            query_start_loc=torch.tensor([0]),
            seq_lens=torch.tensor([]),
            num_reqs=0,
            query_lens=[],
            seq_ids=None,
        )
        self.assertIsNone(md.seq_ids)


class TestPaceAttentionImplOutputBuffer(unittest.TestCase):
    """vLLM 0.20+ pre-allocates `output` and discards the return value;
    PaceAttentionImpl.forward must write into it in-place. Stub the
    SlabPool dependency so this is a pure shape/buffer test."""

    def _make_impl(self) -> PaceAttentionImpl:
        return PaceAttentionImpl(num_heads=4, head_size=8, scale=0.1)

    def _make_layer(self):
        class _Layer:
            layer_name = "test_layer"

        return _Layer()

    def _make_pool(self, attn_value: torch.Tensor):
        class _Pool:
            def __init__(self) -> None:
                self.cache_update_called = False
                self.last_out_arg: Optional[torch.Tensor] = None

            def cache_update(self, *_args, **_kwargs) -> None:
                self.cache_update_called = True

            def attention(self, *args, **_kwargs) -> torch.Tensor:
                out_buf = args[8] if len(args) >= 9 else None
                self.last_out_arg = out_buf
                if out_buf is not None and out_buf.numel() > 0:
                    out_buf.copy_(attn_value.view_as(out_buf))
                    return out_buf
                return attn_value

        return _Pool()

    def _make_metadata(self, num_tokens: int) -> PaceAttentionMetadata:
        return PaceAttentionMetadata(
            num_actual_tokens=num_tokens,
            query_start_loc=torch.tensor([0, num_tokens]),
            seq_lens=torch.tensor([num_tokens]),
            num_reqs=1,
            query_lens=[num_tokens],
            seq_ids=[0],
        )

    def test_output_buffer_is_filled_in_place_when_provided(self) -> None:
        impl = self._make_impl()
        attn_value = torch.full((3, 4, 8), 7.0, dtype=torch.bfloat16)
        pool = self._make_pool(attn_value)
        impl._pace_pool = pool

        query = torch.zeros((3, 32), dtype=torch.bfloat16)
        key = torch.zeros((3, 32), dtype=torch.bfloat16)
        value = torch.zeros((3, 32), dtype=torch.bfloat16)
        kv_cache = torch.empty(0)
        # Sentinel value so we can prove the buffer was overwritten (not
        # just returned untouched as garbage).
        output = torch.full_like(query, float("nan"))

        ret = impl.forward(
            self._make_layer(),
            query,
            key,
            value,
            kv_cache,
            self._make_metadata(3),
            output=output,
        )

        self.assertIs(ret, output)
        self.assertTrue(torch.equal(output, attn_value.view_as(query)))
        self.assertIsNotNone(pool.last_out_arg)
        self.assertEqual(pool.last_out_arg.shape, (3, 4, 8))
        self.assertEqual(pool.last_out_arg.data_ptr(), output.data_ptr())

    def test_incompatible_output_uses_allocate_and_copy_fallback(self) -> None:
        impl = self._make_impl()
        attn_value = torch.arange(96, dtype=torch.bfloat16).view(3, 4, 8)
        query = torch.zeros((3, 32), dtype=torch.bfloat16)
        key = torch.zeros_like(query)
        value = torch.zeros_like(query)

        outputs = {
            "float32": torch.empty_like(query, dtype=torch.float32),
            "strided": torch.empty((3, 64), dtype=torch.bfloat16)[:, ::2],
            "overlapping": query,
        }
        for name, output in outputs.items():
            with self.subTest(name=name):
                pool = self._make_pool(attn_value)
                impl._pace_pool = pool

                ret = impl.forward(
                    self._make_layer(),
                    query,
                    key,
                    value,
                    torch.empty(0),
                    self._make_metadata(3),
                    output=output,
                )

                self.assertIs(ret, output)
                torch.testing.assert_close(
                    output,
                    attn_value.view_as(query).to(output.dtype),
                    atol=0,
                    rtol=0,
                )
                self.assertIsNone(pool.last_out_arg)

    def test_returns_fresh_tensor_when_output_is_none(self) -> None:
        impl = self._make_impl()
        attn_value = torch.full((2, 4, 8), 3.0, dtype=torch.bfloat16)
        pool = self._make_pool(attn_value)
        impl._pace_pool = pool

        query = torch.zeros((2, 32), dtype=torch.bfloat16)
        key = torch.zeros((2, 32), dtype=torch.bfloat16)
        value = torch.zeros((2, 32), dtype=torch.bfloat16)
        kv_cache = torch.empty(0)

        ret = impl.forward(
            self._make_layer(),
            query,
            key,
            value,
            kv_cache,
            self._make_metadata(2),
            output=None,
        )

        self.assertTrue(torch.equal(ret, attn_value.view_as(query)))
        self.assertIsNone(pool.last_out_arg)

    def test_shared_kv_layer_skips_cache_update(self) -> None:
        impl = self._make_impl()
        attn_value = torch.full((2, 4, 8), 5.0, dtype=torch.bfloat16)
        pool = self._make_pool(attn_value)
        impl._pace_pool = pool
        query = torch.zeros((2, 32), dtype=torch.bfloat16)
        output = torch.empty_like(query)

        ret = impl.forward(
            self._make_layer(),
            query,
            None,
            None,
            torch.empty(0),
            self._make_metadata(2),
            output=output,
        )

        self.assertFalse(pool.cache_update_called)
        self.assertIs(ret, output)
        self.assertTrue(torch.equal(output, attn_value.view_as(query)))

    def test_warmup_returns_output_buffer_when_provided(self) -> None:
        # During dummy_run / warmup, attn_metadata is None. We must not
        # allocate a fresh tensor on the hot path and must return the
        # caller-provided buffer as-is.
        impl = self._make_impl()
        query = torch.zeros((2, 32), dtype=torch.bfloat16)
        key = torch.zeros((2, 32), dtype=torch.bfloat16)
        value = torch.zeros((2, 32), dtype=torch.bfloat16)
        kv_cache = torch.empty(0)
        output = torch.full_like(query, 9.0)

        ret = impl.forward(
            self._make_layer(),
            query,
            key,
            value,
            kv_cache,
            attn_metadata=None,
            output=output,
        )

        self.assertIs(ret, output)


class TestPaceAttentionImplLayerRegistryMissRaises(unittest.TestCase):
    """C1 regression: a layer-registry miss in steady state is a config
    error (PaceModelRunner.initialize_kv_cache forgot a layer or KV-sharing
    follower). forward() must raise rather than return uninitialised memory
    or an untouched output buffer."""

    def setUp(self) -> None:
        from pace_vllm.v1.attention.layer_registry import clear_layer_registry

        clear_layer_registry()

    def tearDown(self) -> None:
        from pace_vllm.v1.attention.layer_registry import clear_layer_registry

        clear_layer_registry()

    def test_forward_raises_when_layer_not_registered(self) -> None:
        impl = PaceAttentionImpl(num_heads=4, head_size=8, scale=0.1)

        class _Layer:
            layer_name = "unregistered_layer"

        query = torch.zeros((3, 32), dtype=torch.bfloat16)
        key = torch.zeros((3, 32), dtype=torch.bfloat16)
        value = torch.zeros((3, 32), dtype=torch.bfloat16)
        kv_cache = torch.empty(0)
        md = PaceAttentionMetadata(
            num_actual_tokens=3,
            query_start_loc=torch.tensor([0, 3]),
            seq_lens=torch.tensor([3]),
            num_reqs=1,
            query_lens=[3],
            seq_ids=[0],
        )

        with self.assertRaisesRegex(RuntimeError, "unregistered_layer"):
            impl.forward(_Layer(), query, key, value, kv_cache, md, output=None)


class TestPaceAttentionMetadataBuilderUnresolvedReqIdRaises(unittest.TestCase):
    def setUp(self) -> None:
        from pace_vllm.v1.attention.layer_registry import (
            get_current_kv_cache,
            set_current_kv_cache,
        )

        self._saved_kv_cache = get_current_kv_cache()
        set_current_kv_cache(None)

    def tearDown(self) -> None:
        from pace_vllm.v1.attention.layer_registry import set_current_kv_cache

        set_current_kv_cache(self._saved_kv_cache)

    def _build(
        self,
        req_idx,
        index_to_req_id,
        sequence_ids,
        *,
        active_req_ids=None,
        num_reqs=None,
        real_batch=False,
    ):
        from pace_vllm.v1.attention.layer_registry import set_current_kv_cache

        class _Owner:
            req_states = type("_RS", (), {"index_to_req_id": dict(index_to_req_id)})()

        _Owner._pace_active_req_ids = active_req_ids
        _Owner._pace_real_batch_active = real_batch

        class _StubKVCache:
            def get_owner(self):
                return _Owner()

            def get_sequence_id(self, rid):
                return sequence_ids.get(rid)

        set_current_kv_cache(_StubKVCache())
        builder = PaceAttentionMetadataBuilder.__new__(PaceAttentionMetadataBuilder)
        common_md = type("_CM", (), {})()
        if num_reqs is None:
            num_reqs = len(req_idx)
        common_md.num_reqs = num_reqs
        common_md.num_actual_tokens = num_reqs
        common_md.query_start_loc = torch.arange(num_reqs + 1)
        common_md.seq_lens = torch.ones(num_reqs, dtype=torch.int32)
        common_md.req_idx = req_idx
        return builder.build(common_prefix_len=0, common_attn_metadata=common_md)

    def test_build_maps_reordered_and_duplicate_request_indices(self) -> None:
        md = self._build(
            req_idx=[3, 1, 3],
            index_to_req_id={1: "a", 3: "b"},
            sequence_ids={"a": 10, "b": 20},
        )
        self.assertEqual(md.seq_ids, [20, 10, 20])

    def test_build_uses_active_request_ids_when_req_idx_is_absent(self) -> None:
        md = self._build(
            req_idx=None,
            index_to_req_id={},
            sequence_ids={"a": 10, "b": 20},
            active_req_ids=("b", "a"),
            num_reqs=2,
            real_batch=True,
        )
        self.assertEqual(md.seq_ids, [20, 10])

    def test_real_batch_without_any_request_mapping_raises(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no active request IDs"):
            self._build(
                req_idx=None,
                index_to_req_id={},
                sequence_ids={},
                num_reqs=1,
                real_batch=True,
            )

    def test_build_raises_when_some_request_indices_are_missing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "indices \\[1\\]"):
            self._build(
                req_idx=[3, 9],
                index_to_req_id={3: "b"},
                sequence_ids={"b": 20},
            )

    def test_build_allows_all_unmapped_dummy_indices(self) -> None:
        md = self._build(req_idx=[7, 8], index_to_req_id={}, sequence_ids={})
        self.assertIsNone(md.seq_ids)

    def test_build_rejects_all_unmapped_real_request_indices(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "indices \\[0, 1\\]"):
            self._build(
                req_idx=[7, 8],
                index_to_req_id={},
                sequence_ids={},
                real_batch=True,
            )

    def test_build_raises_when_slab_sequence_is_missing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "has no slab sequence_id"):
            self._build(
                req_idx=[1],
                index_to_req_id={1: "a"},
                sequence_ids={},
            )


if __name__ == "__main__":
    unittest.main()
