# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the DF11 encoder op, torch.ops.pace.df11_encode (format in
pace/utils/df11.py). The op must write exactly the bytes of reference_encode below, a
pure-torch version of the same algorithm with the same order and tie-breaking."""

import heapq

import pace  # noqa: F401

import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.testing._internal.common_utils import TestCase

from pace.utils.df11 import _canonical_codes

# Values per step of reference_encode; bounds its temporary memory.
_SLAB = 1 << 20


def reference_code_lengths(hist: torch.Tensor, max_len: int) -> torch.Tensor:
    """Code lengths of at most max_len bits with the smallest total size, by
    package-merge: exponents sorted by (count, value); sorted() is stable, so leaves
    come before packages of equal weight."""
    counts = hist.tolist()
    present = sorted(
        (e for e in range(256) if counts[e] > 0), key=lambda e: (counts[e], e)
    )
    lengths = [0] * 256
    if len(present) == 1:
        lengths[present[0]] = 1
    if len(present) >= 2:
        # An item is (weight, exponents in it): a leaf, or a package of two items.
        leaves = [(counts[e], (e,)) for e in present]
        items = leaves
        for _ in range(max_len - 1):
            packages = [
                (items[i][0] + items[i + 1][0], items[i][1] + items[i + 1][1])
                for i in range(0, len(items) - 1, 2)
            ]
            items = sorted(leaves + packages, key=lambda item: item[0])
        for _, exponents in items[: 2 * len(present) - 2]:
            for e in exponents:
                lengths[e] += 1
    return torch.tensor(lengths, dtype=torch.uint8)


def reference_encode(t: torch.Tensor, chunk_size: int, max_code_length: int):
    """Pure-torch DF11 encoder: (sign_mantissa, exponent_bits, chunk_bit_offsets,
    code_lengths), as the op returns them. Works on slabs of whole chunks."""
    flat = t.reshape(-1).view(torch.int16)
    n = flat.numel()
    slab = max(chunk_size, _SLAB // chunk_size * chunk_size)

    sign_mantissa = torch.empty(n, dtype=torch.uint8)
    hist = torch.zeros(256, dtype=torch.int64)
    for start in range(0, n, slab):
        b = flat[start : start + slab].to(torch.int32) & 0xFFFF
        sign_mantissa[start : start + slab] = ((b >> 8) & 0x80) | (b & 0x7F)
        hist += torch.bincount((b >> 7) & 0xFF, minlength=256)

    code_lengths = reference_code_lengths(hist, max_code_length)
    lengths = code_lengths.to(torch.int64)
    codes = _canonical_codes(code_lengths)
    total_bits = int((hist * lengths).sum())
    stream = torch.zeros((total_bits + 7) // 8 + 8, dtype=torch.int32)
    n_chunks = (n + chunk_size - 1) // chunk_size
    chunk_bit_offsets = torch.empty(n_chunks + 1, dtype=torch.int64)
    next_bit = 0
    for start in range(0, n, slab):
        e = ((flat[start : start + slab].to(torch.int64) & 0xFFFF) >> 7) & 0xFF
        length = lengths[e]
        bit = torch.cumsum(length, 0) - length + next_bit
        k = start // chunk_size
        starts = bit[::chunk_size]
        chunk_bit_offsets[k : k + starts.numel()] = starts
        # Each code in the 24-bit window starting at its first byte. Codes never share
        # bits, so adding the windows' bytes is the same as OR-ing them.
        window = codes[e] << (24 - length - (bit & 7))
        for j in range(3):
            byte = ((window >> (16 - 8 * j)) & 0xFF).to(torch.int32)
            stream.index_add_(0, (bit >> 3) + j, byte)
        next_bit = int(bit[-1] + length[-1])
    chunk_bit_offsets[-1] = total_bits
    return sign_mantissa, stream.to(torch.uint8), chunk_bit_offsets, code_lengths


def huffman_bits(counts):
    """Total bits of an optimal prefix code with no length limit, and its depth."""
    heap = [(c, 0) for c in counts]
    heapq.heapify(heap)
    bits = 0
    while len(heap) > 1:
        (a, depth_a), (b, depth_b) = heapq.heappop(heap), heapq.heappop(heap)
        bits += a + b
        heapq.heappush(heap, (a + b, max(depth_a, depth_b) + 1))
    return bits, heap[0][1]


def from_bits(b: torch.Tensor) -> torch.Tensor:
    return torch.where(b >= 0x8000, b - 0x10000, b).to(torch.int16).view(torch.bfloat16)


def with_exponent_counts(counts):
    """BF16 values whose exponents occur {exponent: count} times, shuffled, with random
    signs and mantissas."""
    g = torch.Generator().manual_seed(0)
    e = torch.cat([torch.full((c,), x, dtype=torch.int32) for x, c in counts.items()])
    e = e[torch.randperm(e.numel(), generator=g)]
    rest = torch.randint(0, 256, (e.numel(),), generator=g, dtype=torch.int32)
    return from_bits(((rest & 0x80) << 8) | (e << 7) | (rest & 0x7F))


def edge_inputs():
    g = torch.Generator().manual_seed(0)
    return {
        "every BF16 bit pattern": from_bits(torch.arange(65536, dtype=torch.int32)),
        "one distinct exponent": with_exponent_counts({126: 3000}),
        "n = 5000": (torch.randn(5000, generator=g) * 0.02).to(torch.bfloat16),
        "1 value": torch.tensor([1.5], dtype=torch.bfloat16),
        "0-dim": torch.tensor(-3.0, dtype=torch.bfloat16),
        "empty": torch.empty(0, dtype=torch.bfloat16),
        "MLP-like 1536 x 576": (torch.randn(1536, 576, generator=g) * 0.02).to(
            torch.bfloat16
        ),
        "TPP-packed 5-D": (torch.randn(48, 9, 16, 32, 2, generator=g) * 0.02).to(
            torch.bfloat16
        ),
    }


class TestDF11Encode(TestCase):
    def assert_matches_reference(self, t, chunk_size, max_code_length):
        got = torch.ops.pace.df11_encode(t, chunk_size, max_code_length)
        expected = reference_encode(t, chunk_size, max_code_length)
        for a, b in zip(got, expected):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(torch.equal(a, b))

    def test_matches_reference(self):
        for t in edge_inputs().values():
            for chunk_size in (64, 2048, 4096):
                for max_code_length in (8, 12, 16):
                    self.assert_matches_reference(t, chunk_size, max_code_length)

    @settings(deadline=None, max_examples=20)
    @given(
        rows=st.integers(1, 300),
        cols=st.integers(1, 300),
        scale=st.sampled_from([1e-3, 0.02, 1.0]),
        seed=st.integers(0, 2**31 - 1),
    )
    def test_matches_reference_random(self, rows, cols, scale, seed):
        g = torch.Generator().manual_seed(seed)
        t = (torch.randn(rows, cols, generator=g) * scale).to(torch.bfloat16)
        self.assert_matches_reference(t, 64, 12)

    def test_format(self):
        t = edge_inputs()["MLP-like 1536 x 576"]
        sign_mantissa, stream, offsets, lengths = torch.ops.pace.df11_encode(
            t, 2048, 12
        )
        b = t.reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
        code_bits = lengths.to(torch.int64)[(b >> 7) & 0xFF]
        total = int(code_bits.sum())
        self.assertTrue(
            torch.equal(sign_mantissa.to(torch.int32), ((b >> 8) & 0x80) | (b & 0x7F))
        )
        first_bits = torch.cumsum(code_bits, 0) - code_bits
        self.assertTrue(torch.equal(offsets[:-1], first_bits[::2048]))
        self.assertEqual(int(offsets[-1]), total)
        self.assertEqual(stream.numel(), (total + 7) // 8 + 8)
        # Codes are most significant bit first: what follows the last code is zero.
        self.assertEqual(int(stream[total // 8]) & (0xFF >> (total % 8)), 0)
        self.assertTrue(bool((stream[total // 8 + 1 :] == 0).all()))
        nbytes = sum(a.nbytes for a in (sign_mantissa, stream, offsets, lengths))
        self.assertLess(nbytes / (2 * t.numel()), 0.70)

    def test_code_is_optimal_within_limit(self):
        fits = {120: 5000, 121: 3000, 119: 2000, 122: 1000, 118: 600, 123: 300, 117: 90}
        fibonacci = [1, 1]
        while len(fibonacci) < 20:
            fibonacci.append(fibonacci[-1] + fibonacci[-2])
        too_deep = {100 + i: c for i, c in enumerate(fibonacci)}
        for counts in (fits, too_deep):
            bits, depth = huffman_bits(list(counts.values()))
            for max_code_length in (8, 12, 16):
                t = with_exponent_counts(counts)
                _, _, offsets, lengths = torch.ops.pace.df11_encode(
                    t, 2048, max_code_length
                )
                lengths = lengths.tolist()
                self.assertLessEqual(max(lengths), max_code_length)
                self.assertEqual(sum(2.0 ** -lengths[e] for e in counts), 1.0)
                total = int(offsets[-1])
                self.assertGreaterEqual(total, bits)
                if depth <= max_code_length:
                    self.assertEqual(total, bits)

    def test_same_bytes_for_any_thread_count(self):
        g = torch.Generator().manual_seed(0)
        t = (torch.randn(4099, 1536, generator=g) * 0.02).to(torch.bfloat16)
        expected = torch.ops.pace.df11_encode(t, 2048, 12)
        threads = torch.get_num_threads()
        try:
            for n in (1, 2, 3):
                torch.set_num_threads(n)
                got = torch.ops.pace.df11_encode(t, 2048, 12)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(got, expected)))
        finally:
            torch.set_num_threads(threads)

    def test_rejects_bad_inputs(self):
        t = torch.randn(64, 64).to(torch.bfloat16)
        cases = [
            ((t.float(), 2048, 12), "weight must be BFloat16"),
            ((t.t(), 2048, 12), "weight must be contiguous"),
            ((t, 32, 12), "chunk_size must be a multiple of 64 in [64, 32768]"),
            ((t, 100, 12), "chunk_size must be a multiple of 64 in [64, 32768]"),
            ((t, 32832, 12), "chunk_size must be a multiple of 64 in [64, 32768]"),
            ((t, 2048, 7), "max_code_length must be in [8, 16]"),
            ((t, 2048, 17), "max_code_length must be in [8, 16]"),
        ]
        for args, message in cases:
            with self.assertRaises(RuntimeError) as error:
                torch.ops.pace.df11_encode(*args)
            self.assertIn(message, str(error.exception))

    def test_opcheck(self):
        for shape in ((5000,), (4, 3, 32, 32, 2), (1,)):
            t = torch.randn(shape).to(torch.bfloat16)
            results = torch.library.opcheck(
                torch.ops.pace.df11_encode.default, (t, 2048, 12)
            )
            failed = {name: r for name, r in results.items() if r != "SUCCESS"}
            self.assertFalse(failed, failed)
