// ******************************************************************************
// Copyright (c) 2026 Advanced Micro Devices, Inc.
// All rights reserved.
// Portions of this file consist of AI-generated content
// ******************************************************************************

// MXFP4 -> VNNI BF16 tile expansion:
// value = FP4_VALUES[nibble] * 2^(scale - 127), as in pace/utils/mxfp4.py.
// Requires hk % 16 == 0 and scales in 2..252: the scale is added into the BF16
// exponent field, which is exact only while every result is a normal BF16.

#include "mxfp4.h"

#include <cstdint>
#include <cstring>
#include <vector>

#include <ATen/ATen.h>
#include <immintrin.h>

namespace pace {
namespace kernels {
namespace mxfp4 {

using DataType = at::BFloat16;

// Per 64-K block: [2 halves][4 groups][hk/16 column vectors][32 uint16]. Word
// w = 2c + p (column c, VNNI parity p); its nibble i is the code for
// d2 = 16*half + 4*group + i, k = 2*d2 + p. A 64-byte load then holds four VNNI
// rows in output order, each decoded with (x >> 4i) and vpermw.
void repack_codes(uint8_t* nib, long nblocks, long hk) {
  const long nv = hk / 16, bytes = 32 * hk;
#pragma omp parallel
  {
    std::vector<uint8_t> src(bytes);
#pragma omp for schedule(static)
    for (long b = 0; b < nblocks; ++b) {
      uint8_t* blk = nib + b * bytes;
      std::memcpy(src.data(), blk, bytes);
      uint16_t* d = reinterpret_cast<uint16_t*>(blk);
      for (long h = 0; h < 2; ++h)
        for (long g = 0; g < 4; ++g)
          for (long j = 0; j < nv; ++j)
            for (long w = 0; w < 32; ++w) {
              const long c = j * 16 + w / 2, p = w % 2;
              uint16_t v = 0;
              for (long i = 0; i < 4; ++i) {
                const long d2 = h * 16 + g * 4 + i;
                v |= (uint16_t)(((src[d2 * hk + c] >> (4 * p)) & 0xF)
                                << (4 * i));
              }
              *d++ = v;
            }
    }
  }
}

namespace impl {

// The scale is added into the BF16 exponent, except for +-0 ((idx & 7) == 0).
// noinline: inlined into unpack_tile, the kernel is slower and run-to-run
// erratic from DRAM.
__attribute__((noinline)) static void unpack_tile_repacked(
    const uint8_t* nib,
    const uint8_t* exp,
    DataType* dst,
    long ncblk,
    long hk) {
  const __m512i lut_bf16 = _mm512_load_si512(kFp4Bf16Lut);
  const __m512i bias16 = _mm512_set1_epi16(127);
  const __m512i seven = _mm512_set1_epi16(7);
  const long nv = hk / 16;

  for (long nc = 0; nc < ncblk; ++nc) {
    for (long half = 0; half < 2; ++half) {
      const uint8_t* erow = exp + (nc * 2 + half) * hk;
      for (long j = 0; j < nv; ++j) {
        // scale of column c into both words 2c, 2c+1
        const __m128i e8 = _mm_loadu_si128((const __m128i*)(erow + j * 16));
        const __m512i e16 = _mm512_cvtepu8_epi16(_mm256_set_m128i(
            _mm_unpackhi_epi8(e8, e8), _mm_unpacklo_epi8(e8, e8)));
        const __m512i kvec =
            _mm512_slli_epi16(_mm512_sub_epi16(e16, bias16), 7);
        for (long g = 0; g < 4; ++g) {
          const __m512i x = _mm512_loadu_si512(
              (const __m512i*)(nib + nc * 32 * hk +
                               ((half * 4 + g) * nv + j) * 64));
          for (int i = 0; i < 4; ++i) {
            const __m512i idx = i ? _mm512_srli_epi16(x, 4 * i) : x;
            const __m512i vals = _mm512_permutexvar_epi16(idx, lut_bf16);
            const __mmask32 nz = _mm512_test_epi16_mask(idx, seven);
            const long d2 = half * 16 + g * 4 + i;
            _mm512_storeu_si512(
                (__m512i*)(dst + ((nc * 32 + d2) * hk + j * 16) * 2),
                _mm512_mask_add_epi16(vals, nz, vals, kvec));
          }
        }
      }
    }
  }
}

} // namespace impl

void unpack_tile(
    const uint8_t* nib,
    const uint8_t* exp,
    DataType* dst,
    long ncblk,
    long hk) {
  impl::unpack_tile_repacked(nib, exp, dst, ncblk, hk);
}

} // namespace mxfp4
} // namespace kernels
} // namespace pace
