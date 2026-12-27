# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""DFloat11 (DF11): lossless compression of BF16 weights (arXiv 2504.11651).

Each BF16 value keeps its sign and 7 mantissa bits as one raw byte. Its 8-bit exponent
carries only about 2.6 bits of information in LLM weights, so it is stored as a
canonical Huffman code. A record is about 67% of the BF16 size and decodes to the
exact original bits.

Format v1. For a tensor of n values taken in physical (contiguous) order, with b the
16 bits of a value and C the chunk size, a record holds:

- ``sign_mantissa``: uint8[n], ``(b >> 8) & 0x80 | b & 0x7F`` for each value.
- ``exponent_bits``: uint8[ceil(total_bits / 8) + 8], the code of each value's
  exponent ``(b >> 7) & 0xFF``, back to back, most significant bit first. Unused bits
  and the 8 tail bytes are 0.
- ``chunk_bit_offsets``: int64[ceil(n / C) + 1], the bit where chunk k (values k*C
  onwards) starts. The first is 0 and the last is total_bits.
- ``code_lengths``: uint8[256], the code length of each exponent value, 0 if absent.

The codes are canonical: values sorted by (code length, value) take consecutive codes,
so the lengths define the code. Chunks decode independently: chunk k reads from bit
``chunk_bit_offsets[k]`` and writes values k*C onwards. A value is rebuilt from its
sign/mantissa byte sm and exponent e as ``(sm & 0x80) << 8 | e << 7 | sm & 0x7F``.
"""

from dataclasses import dataclass
from typing import Tuple

import torch

DF11_FORMAT_VERSION = 1
# Values per chunk: one 32 x 64 TPP weight tile.
DEFAULT_CHUNK_SIZE = 2048
# Largest chunk df11_encode takes.
MAX_CHUNK_SIZE = 32768
# Longest exponent code; the decoder's lookup table has 2**12 entries.
DEFAULT_MAX_CODE_LENGTH = 12


@dataclass(frozen=True, eq=False, repr=False)
class DF11Weight:
    """A BF16 tensor stored losslessly in DF11 form (format in the module docstring).

    ``shape`` is the shape of the encoded tensor. Decoding returns a tensor of that
    shape with the same physical element order.
    """

    sign_mantissa: torch.Tensor
    exponent_bits: torch.Tensor
    chunk_bit_offsets: torch.Tensor
    code_lengths: torch.Tensor
    shape: torch.Size
    chunk_size: int = DEFAULT_CHUNK_SIZE
    max_code_length: int = DEFAULT_MAX_CODE_LENGTH
    version: int = DF11_FORMAT_VERSION

    @classmethod
    def from_bf16(
        cls,
        t: torch.Tensor,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        max_code_length: int = DEFAULT_MAX_CODE_LENGTH,
    ) -> "DF11Weight":
        """Encode a contiguous BF16 CPU tensor of any shape, in its physical order."""
        arrays = torch.ops.pace.df11_encode(t.detach(), chunk_size, max_code_length)
        return cls(
            *arrays,
            shape=t.shape,
            chunk_size=chunk_size,
            max_code_length=max_code_length,
        )

    def to_bf16(self) -> torch.Tensor:
        """Decode to the exact original tensor."""
        return _reference_decode(self)

    @property
    def numel(self) -> int:
        return self.sign_mantissa.numel()

    @property
    def nbytes(self) -> int:
        """Bytes held by the record's four arrays."""
        arrays = (
            self.sign_mantissa,
            self.exponent_bits,
            self.chunk_bit_offsets,
            self.code_lengths,
        )
        return sum(a.nbytes for a in arrays)

    def __repr__(self) -> str:
        # The dataclass repr would print every tensor in full.
        ratio = self.nbytes / max(2 * self.numel, 1)
        return (
            f"DF11Weight(shape={tuple(self.shape)}, nbytes={self.nbytes:,}, "
            f"{ratio:.2%} of BF16)"
        )


def _reference_decode(w: DF11Weight) -> torch.Tensor:
    """Pure-torch decoder behind ``DF11Weight.to_bf16``. Decodes all chunks in
    lockstep, one value of each chunk per step, so it takes chunk_size slow steps."""
    n, chunk_size, max_len = w.numel, w.chunk_size, w.max_code_length
    exponent_of, length_of = _decode_table(w.code_lengths, max_len)
    stream = w.exponent_bits.to(torch.int32)
    offsets = w.chunk_bit_offsets
    n_chunks = offsets.numel() - 1
    bit = offsets[:-1].clone()
    count = (n - torch.arange(n_chunks) * chunk_size).clamp(max=chunk_size)
    exponents = torch.empty(n_chunks, chunk_size, dtype=torch.uint8)
    for i in range(min(chunk_size, n)):
        # Clamped so a corrupt record can't read past the stream; it fails below.
        b = (bit >> 3).clamp(0, stream.numel() - 3)
        window = (stream[b] << 16) | (stream[b + 1] << 8) | stream[b + 2]
        index = (window >> (24 - max_len - (bit & 7))) & ((1 << max_len) - 1)
        exponents[:, i] = exponent_of[index]
        bit += torch.where(i < count, length_of[index], 0)
    if not torch.equal(bit, offsets[1:]):
        raise ValueError(
            "DF11: corrupt record, a chunk doesn't end where the next one starts"
        )
    sm = w.sign_mantissa.to(torch.int32)
    e = exponents.reshape(-1)[:n].to(torch.int32)
    bits = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
    # To two's complement int16 explicitly; a plain cast of values >= 0x8000 may clamp.
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16)
    return bits.view(torch.bfloat16).reshape(w.shape)


def _canonical_codes(code_lengths: torch.Tensor) -> torch.Tensor:
    """Canonical codes: exponents sorted by (code length, value) take consecutive
    codes."""
    lengths = code_lengths.tolist()
    codes = [0] * 256
    code, previous_length = 0, 0
    for e in sorted(
        (e for e in range(256) if lengths[e]), key=lambda e: (lengths[e], e)
    ):
        code <<= lengths[e] - previous_length
        previous_length = lengths[e]
        codes[e] = code
        code += 1
    return torch.tensor(codes, dtype=torch.int64)


def _decode_table(
    code_lengths: torch.Tensor, max_len: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each max_len-bit window of the stream: the exponent whose code starts it,
    and that code's length (0 where no code starts, as in a corrupt record)."""
    codes = _canonical_codes(code_lengths).tolist()
    exponent = torch.zeros(1 << max_len, dtype=torch.int64)
    length = torch.zeros(1 << max_len, dtype=torch.int64)
    for e, n_bits in enumerate(code_lengths.tolist()):
        if n_bits:
            first = codes[e] << (max_len - n_bits)
            last = first + (1 << (max_len - n_bits))
            exponent[first:last] = e
            length[first:last] = n_bits
    return exponent, length
