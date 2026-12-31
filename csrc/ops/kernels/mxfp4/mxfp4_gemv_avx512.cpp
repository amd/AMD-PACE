// ******************************************************************************
// Copyright (c) 2026 Advanced Micro Devices, Inc.
// All rights reserved.
// Portions of this file consist of AI-generated content
// ******************************************************************************

// Fused MXFP4 GEMV for small tiles: each 64-byte code line expands in
// registers to four weight vectors that feed vdpbf16ps, with no BF16 scratch.
// The scale is constant over each 32-K half, so each half is accumulated
// unscaled and scaled once. Requires Hc == 64 and scales in 1..254.

#include "mxfp4.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <ATen/ATen.h>
#include <immintrin.h>
#include <ops/kernels/avx512_bf16_utils.h>

namespace pace {
namespace kernels {
namespace mxfp4 {

using DataType = at::BFloat16;

namespace impl {

using kernels::impl::load_bf16_fp32;
using kernels::impl::store_fp32_bf16;

static const bool g_gemv_isa = __builtin_cpu_supports("avx512bf16");

// Past ~48 rows expand + BRGEMM is as fast (Zen5, gpt-oss dims).
static constexpr long kMaxRows = 32;

// PACE_MXFP4_PREFETCH: software prefetch distance in bytes; 0 disables.
// Keep it a runtime value: with a compile-time distance GCC spills about twice
// as much in the 4-row, hk == 32 kernel, which is then ~8% slower.
static const long g_prefetch = [] {
  const char* e = std::getenv("PACE_MXFP4_PREFETCH");
  return e ? std::max(0L, std::atol(e)) : 8192L;
}();

// 2^(e - 127) as fp32 is just e in the exponent field.
static inline __m512 scale_ps(const uint8_t* e) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(
      _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)e)), 23));
}

static inline __m512bh bcast_pair(const DataType* p) {
  int pair;
  std::memcpy(&pair, p, sizeof(pair));
  return (__m512bh)_mm512_set1_epi32(pair);
}

// M token rows; nibble i accumulates into sub-accumulator i % S.
template <int NV, int M, int S>
static void gemv_rows(
    const DataType* a,
    long lda,
    const uint8_t* nib,
    const uint8_t* exp,
    long ncblk,
    const DataType* init,
    DataType* out,
    long ldo) {
  constexpr long hk = NV * 16;
  const __m512i lut = _mm512_load_si512(kFp4Bf16Lut);
  const long pf = g_prefetch;
  __m512 acc[M][NV];
  for (int j = 0; j < NV; ++j) {
    const __m512 v = init ? load_bf16_fp32(init + j * 16) : _mm512_setzero_ps();
    for (int m = 0; m < M; ++m)
      acc[m][j] = v;
  }

  for (long nc = 0; nc < ncblk; ++nc) {
    const uint8_t* nb = nib + nc * 32 * hk;
    for (int h = 0; h < 2; ++h) {
      __m512 t[S][M][NV];
      for (int s = 0; s < S; ++s)
        for (int m = 0; m < M; ++m)
          for (int j = 0; j < NV; ++j)
            t[s][m][j] = _mm512_setzero_ps();
#pragma GCC unroll 4
      for (int g = 0; g < 4; ++g) {
        __m512bh av[4][M];
        for (int i = 0; i < 4; ++i)
          for (int m = 0; m < M; ++m)
            av[i][m] =
                bcast_pair(a + m * lda + nc * 64 + 2 * (h * 16 + g * 4 + i));
        for (int j = 0; j < NV; ++j) {
          const uint8_t* line = nb + ((h * 4 + g) * NV + j) * 64;
          if (pf)
            _mm_prefetch((const char*)line + pf, _MM_HINT_T0);
          const __m512i x = _mm512_loadu_si512(line);
          for (int i = 0; i < 4; ++i) {
            const __m512bh w = (__m512bh)_mm512_permutexvar_epi16(
                i ? _mm512_srli_epi16(x, 4 * i) : x, lut);
            for (int m = 0; m < M; ++m)
              t[i % S][m][j] = _mm512_dpbf16_ps(t[i % S][m][j], av[i][m], w);
          }
        }
      }
      const uint8_t* eb = exp + nc * 2 * hk + h * hk;
      if (pf)
        _mm_prefetch((const char*)eb + pf / 16, _MM_HINT_T0);
      for (int j = 0; j < NV; ++j) {
        const __m512 sc = scale_ps(eb + j * 16);
        for (int m = 0; m < M; ++m) {
          __m512 sum = t[0][m][j];
          for (int s = 1; s < S; ++s)
            sum = _mm512_add_ps(sum, t[s][m][j]);
          acc[m][j] = _mm512_fmadd_ps(sum, sc, acc[m][j]);
        }
      }
    }
  }
  for (int m = 0; m < M; ++m)
    for (int j = 0; j < NV; ++j)
      store_fp32_bf16(out + m * ldo + j * 16, acc[m][j]);
}

// Enough accumulator chains to cover vdpbf16ps latency without spilling.
template <int NV, int M>
static constexpr int subacc() {
  if (M == 1)
    return NV <= 2 ? 4 : 2;
  if (M == 2)
    return 2;
  return NV <= 2 ? 2 : 1;
}

template <int NV>
static void gemv_dispatch(
    const DataType* a,
    long lda,
    const uint8_t* nib,
    const uint8_t* exp,
    long ncblk,
    const DataType* init,
    DataType* out,
    long ldo,
    long rows) {
  switch (rows) {
    case 1:
      gemv_rows<NV, 1, subacc<NV, 1>()>(
          a, lda, nib, exp, ncblk, init, out, ldo);
      break;
    case 2:
      gemv_rows<NV, 2, subacc<NV, 2>()>(
          a, lda, nib, exp, ncblk, init, out, ldo);
      break;
    case 3:
      gemv_rows<NV, 3, subacc<NV, 3>()>(
          a, lda, nib, exp, ncblk, init, out, ldo);
      break;
    default:
      gemv_rows<NV, 4, subacc<NV, 4>()>(
          a, lda, nib, exp, ncblk, init, out, ldo);
      break;
  }
}

} // namespace impl

bool gemv_supported(long hk, long hc) {
  return impl::g_gemv_isa && hc == 64 && hk % 16 == 0 && hk / 16 >= 1 &&
      hk / 16 <= 4;
}

long gemv_max_rows() {
  return impl::kMaxRows;
}

void gemv_tile(
    const DataType* a,
    long lda,
    const uint8_t* nib,
    const uint8_t* exp,
    long ncblk,
    long hk,
    const DataType* init,
    DataType* out,
    long ldo,
    long rows) {
  // Balanced chunks of at most 4 rows.
  const long nchunk = (rows + 3) / 4;
  for (long c = 0, r0 = 0; c < nchunk; ++c) {
    const long m = rows / nchunk + (c < rows % nchunk ? 1 : 0);
    const DataType* ac = a + r0 * lda;
    DataType* oc = out + r0 * ldo;
    switch (hk / 16) {
      case 1:
        impl::gemv_dispatch<1>(ac, lda, nib, exp, ncblk, init, oc, ldo, m);
        break;
      case 2:
        impl::gemv_dispatch<2>(ac, lda, nib, exp, ncblk, init, oc, ldo, m);
        break;
      case 3:
        impl::gemv_dispatch<3>(ac, lda, nib, exp, ncblk, init, oc, ldo, m);
        break;
      default:
        impl::gemv_dispatch<4>(ac, lda, nib, exp, ncblk, init, oc, ldo, m);
        break;
    }
    r0 += m;
  }
}

} // namespace mxfp4
} // namespace kernels
} // namespace pace
