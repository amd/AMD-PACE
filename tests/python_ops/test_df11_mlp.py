# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for DataType.DFLOAT11. TPP's fused MLP stores its weights in DF11 and must match
its BF16 version bit for bit; every other operator runs in BF16."""

from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import TestCase

from pace.ops import BackendType, DataType, Linear, MergedMLP, MoEExperts
from pace.ops.backends import tpp
from pace.ops.base import model_dtype
from pace.ops.moe import MoEConfig
from pace.utils.df11 import DF11Weight


def make_mlp(dtype, hidden=128, inter=256, backend=BackendType.TPP, **kwargs):
    kwargs = {"bias": False, "activation": "silu", "gate": True, **kwargs}
    return MergedMLP(hidden, inter, dtype=dtype, backend_impl=backend, **kwargs)


def make_loaded_pair(**kwargs):
    """The same MLP in DF11 and in BF16, with equal random weights, after preprocess."""
    df11, bf16 = (
        make_mlp(dtype, **kwargs) for dtype in (DataType.DFLOAT11, DataType.BFLOAT16)
    )
    generator = torch.Generator().manual_seed(0)
    for a, b in zip(df11.parameters(), bf16.parameters()):
        a.data.normal_(0, 0.05, generator=generator)
        b.data.copy_(a)
    for mlp in (df11, bf16):
        mlp.backend.preprocess(mlp)
    return df11, bf16


class TestDF11MLP(TestCase):
    def assert_same_bits(self, a, b):
        self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    def test_matches_bf16(self):
        x = torch.randn(2, 3, 128).to(torch.bfloat16)
        for kwargs in (
            {"gate": True, "activation": "silu", "bias": False},
            {"gate": False, "activation": "gelu_new", "bias": True},
        ):
            with self.subTest(**kwargs):
                df11, bf16 = make_loaded_pair(**kwargs)
                for name in ("gate_proj", "up_proj", "down_proj"):
                    if getattr(df11, name) is not None:
                        record = getattr(df11, f"{name}_weight_chunks")
                        packed = getattr(bf16, f"{name}_weight_chunks")
                        self.assertIsInstance(record, DF11Weight)
                        self.assert_same_bits(record.to_bf16(), packed.data)
                bf16_left = sum(
                    param.numel()
                    for name, param in df11.named_parameters()
                    if name.endswith("weight")
                )
                self.assertEqual(bf16_left, 0)
                self.assert_same_bits(df11(x), bf16(x))

    def test_stays_in_bf16_without_the_fused_kernel(self):
        def assert_runs_as_bf16(hidden=128, inter=256):
            df11, bf16 = make_loaded_pair(hidden=hidden, inter=inter)
            x = torch.randn(2, 3, hidden).to(torch.bfloat16)
            self.assertEqual(df11.dtype, DataType.BFLOAT16)
            self.assert_same_bits(df11(x), bf16(x))

        assert_runs_as_bf16(hidden=100, inter=250)  # TPP can't pack these sizes
        with patch.object(tpp, "_FUSED_MLP_ENABLED", False):
            assert_runs_as_bf16()
        native = make_mlp(DataType.DFLOAT11, backend=BackendType.NATIVE)
        self.assertEqual(native.dtype, DataType.BFLOAT16)

    def test_other_tpp_block_sizes(self):
        for block_size, hidden, uses_df11 in (
            (128, 128, True),
            (128, 192, False),  # 192 rows don't divide into tiles of 128
            (1024, 1024, False),  # a 1024 x 64 tile is larger than a DF11 chunk
        ):
            with (
                self.subTest(block_size=block_size, hidden=hidden),
                patch.object(tpp, "_TPP_BLOCK_SIZE", block_size),
            ):
                df11, bf16 = make_loaded_pair(hidden=hidden, inter=1024)
                self.assertEqual(df11.dtype == DataType.DFLOAT11, uses_df11)
                if uses_df11:
                    record = df11.up_proj_weight_chunks
                    self.assertEqual(record.chunk_size, block_size * 64)
                    self.assert_same_bits(
                        record.to_bf16(), bf16.up_proj_weight_chunks.data
                    )

    def test_other_operators_run_in_bf16(self):
        config = MoEConfig(
            hidden_size=64,
            intermediate_size=64,
            num_experts=2,
            topk=1,
            num_shared_experts=1,
        )
        kwargs = {"dtype": DataType.DFLOAT11, "backend_impl": BackendType.TPP}
        moe = MoEExperts(config, **kwargs)
        for op in (Linear(64, 64, **kwargs), moe, moe.shared_mlps[0]):
            self.assertEqual(op.dtype, DataType.BFLOAT16)

    def test_model_dtype_applies_to_operators_without_a_dtype(self):
        with model_dtype(DataType.DFLOAT11):
            self.assertEqual(make_mlp(None).dtype, DataType.DFLOAT11)
            self.assertEqual(make_mlp(DataType.BFLOAT16).dtype, DataType.BFLOAT16)
        self.assertEqual(
            make_mlp(None).dtype, DataType.from_torch(torch.get_default_dtype())
        )
