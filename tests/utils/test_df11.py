# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for DF11Weight. The encoder op is tested in tests/ops/test_df11_encode.py."""

import dataclasses

import torch
from torch.testing._internal.common_utils import TestCase

from pace.utils.df11 import DF11Weight


class TestDF11Weight(TestCase):
    def test_round_trip_is_exact(self):
        g = torch.Generator().manual_seed(0)
        tensors = {
            "every BF16 value": torch.arange(-32768, 32768, dtype=torch.int16).view(
                torch.bfloat16
            ),
            "TPP-packed": torch.randn(4, 3, 32, 32, 2, generator=g) * 0.02,
            "one distinct exponent": torch.full((3000,), 1.5),
            "one value": torch.tensor([-3.0]),
            "empty": torch.empty(0),
        }
        for name, t in tensors.items():
            t = t.to(torch.bfloat16)
            for chunk_size, max_code_length in ((64, 8), (2048, 12)):
                with self.subTest(name, chunk_size=chunk_size):
                    record = DF11Weight.from_bf16(t, chunk_size, max_code_length)
                    decoded = record.to_bf16()
                    self.assertEqual(decoded.shape, t.shape)
                    self.assertTrue(
                        torch.equal(decoded.view(torch.int16), t.view(torch.int16))
                    )

    def test_corrupt_offsets_are_detected(self):
        record = DF11Weight.from_bf16(torch.randn(5000).to(torch.bfloat16))
        for shift in (1, 10**9):
            offsets = record.chunk_bit_offsets.clone()
            offsets[1] += shift
            with self.assertRaisesRegex(ValueError, "corrupt record"):
                dataclasses.replace(record, chunk_bit_offsets=offsets).to_bf16()
