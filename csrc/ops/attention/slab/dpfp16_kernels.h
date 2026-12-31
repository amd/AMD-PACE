/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Native AVX512_FP16 kernels for SlabPool attention (fp16 counterpart to
 * dpbf16_kernels.h). Q·K uses fp16 FMA with periodic fp32 promotion;
 * accumulate_weighted* write fp32 buffers for the shared softmax pipeline.
 *
 * Every function is target("avx512fp16"). Callers must guard with
 * cpu_has_avx512fp16(). SIGILL without AVX512_FP16 (Zen6+ / GNR+).
 ******************************************************************************/

#ifndef PACE_DPFP16_KERNELS_H
#define PACE_DPFP16_KERNELS_H

#include <ATen/ATen.h>
#include <immintrin.h>
#include <ops/kernels/avx512_fp16_utils.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace pace {
namespace kernels {
namespace dpfp16 {

constexpr int64_t kDotFp16AccKb = 256;

PACE_AVX512FP16_FN
inline float dot_product(const at::Half* a, const at::Half* b, int64_t n) {
  float result = 0.f;
  for (int64_t kb = 0; kb < n; kb += kDotFp16AccKb) {
    const int64_t ke = std::min(kb + kDotFp16AccKb, n);
    __m512h acc = _mm512_setzero_ph();
    int64_t i = kb;
    for (; i + 32 <= ke; i += 32) {
      __m512i va = _mm512_loadu_si512(a + i);
      __m512i vb = _mm512_loadu_si512(b + i);
      acc = _mm512_fmadd_ph((__m512h)va, (__m512h)vb, acc);
    }
    alignas(64) _Float16 tmp[32];
    _mm512_storeu_si512(tmp, (__m512i)acc);
    __m512 lo = _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp)));
    __m512 hi = _mm512_cvtph_ps(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp + 16)));
    result += _mm512_reduce_add_ps(_mm512_add_ps(lo, hi));
    for (; i < ke; ++i) {
      _Float16 av, bv;
      std::memcpy(&av, a + i, sizeof(av));
      std::memcpy(&bv, b + i, sizeof(bv));
      result += static_cast<float>(av) * static_cast<float>(bv);
    }
  }
  return result;
}

PACE_AVX512FP16_FN
inline void accumulate_weighted(
    float* output,
    const at::Half* v,
    float weight,
    int64_t n) {
  __m512 w_vec = _mm512_set1_ps(weight);
  int64_t i = 0;

  for (; i + 16 <= n; i += 16) {
    __m256i v_h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i));
    __m512 v_fp32 = _mm512_cvtph_ps(v_h);
    __m512 out_vec = _mm512_loadu_ps(output + i);
    out_vec = _mm512_fmadd_ps(w_vec, v_fp32, out_vec);
    _mm512_storeu_ps(output + i, out_vec);
  }

  for (; i < n; ++i) {
    _Float16 vv;
    std::memcpy(&vv, v + i, sizeof(vv));
    output[i] += weight * static_cast<float>(vv);
  }
}

// 4-row batch amortises output load/store across token rows.
PACE_AVX512FP16_FN
inline void accumulate_weighted_4x(
    float* __restrict__ output,
    const at::Half* v_base,
    const float* weights,
    int64_t n_tokens,
    int64_t head_dim) {
  int64_t t = 0;
  for (; t + 4 <= n_tokens; t += 4) {
    const __m512 vw0 = _mm512_set1_ps(weights[t + 0]);
    const __m512 vw1 = _mm512_set1_ps(weights[t + 1]);
    const __m512 vw2 = _mm512_set1_ps(weights[t + 2]);
    const __m512 vw3 = _mm512_set1_ps(weights[t + 3]);
    const at::Half* v0 = v_base + (t + 0) * head_dim;
    const at::Half* v1 = v_base + (t + 1) * head_dim;
    const at::Half* v2 = v_base + (t + 2) * head_dim;
    const at::Half* v3 = v_base + (t + 3) * head_dim;
    int64_t d = 0;
    for (; d + 16 <= head_dim; d += 16) {
      __m512 out = _mm512_loadu_ps(output + d);
      out = _mm512_fmadd_ps(
          vw0, _mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(v0 + d))), out);
      out = _mm512_fmadd_ps(
          vw1, _mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(v1 + d))), out);
      out = _mm512_fmadd_ps(
          vw2, _mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(v2 + d))), out);
      out = _mm512_fmadd_ps(
          vw3, _mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(v3 + d))), out);
      _mm512_storeu_ps(output + d, out);
    }
    for (; d < head_dim; ++d) {
      _Float16 v0d, v1d, v2d, v3d;
      std::memcpy(&v0d, v0 + d, sizeof(v0d));
      std::memcpy(&v1d, v1 + d, sizeof(v1d));
      std::memcpy(&v2d, v2 + d, sizeof(v2d));
      std::memcpy(&v3d, v3 + d, sizeof(v3d));
      output[d] += weights[t + 0] * static_cast<float>(v0d) +
          weights[t + 1] * static_cast<float>(v1d) +
          weights[t + 2] * static_cast<float>(v2d) +
          weights[t + 3] * static_cast<float>(v3d);
    }
  }
  for (; t < n_tokens; ++t) {
    accumulate_weighted(output, v_base + t * head_dim, weights[t], head_dim);
  }
}

template <int N_CHUNKS>
PACE_AVX512FP16_FN static inline void accumulate_weighted_regblock_t(
    float* __restrict__ output,
    const at::Half* v_base,
    const float* weights,
    int64_t n_tokens,
    int64_t head_dim) {
  __m512 o[N_CHUNKS];
  for (int c = 0; c < N_CHUNKS; ++c)
    o[c] = _mm512_loadu_ps(output + c * 16);

  for (int64_t t = 0; t < n_tokens; ++t) {
    const __m512 w = _mm512_set1_ps(weights[t]);
    const at::Half* vt = v_base + t * head_dim;
    for (int c = 0; c < N_CHUNKS; ++c)
      o[c] = _mm512_fmadd_ps(
          w,
          _mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(vt + c * 16))),
          o[c]);
  }

  for (int c = 0; c < N_CHUNKS; ++c)
    _mm512_storeu_ps(output + c * 16, o[c]);
}

PACE_AVX512FP16_FN
inline void accumulate_weighted_regblock(
    float* __restrict__ output,
    const at::Half* v_base,
    const float* weights,
    int64_t n_tokens,
    int64_t head_dim) {
  switch (head_dim) {
    case 64:
      accumulate_weighted_regblock_t<4>(
          output, v_base, weights, n_tokens, head_dim);
      break;
    case 128:
      accumulate_weighted_regblock_t<8>(
          output, v_base, weights, n_tokens, head_dim);
      break;
    case 256:
      accumulate_weighted_regblock_t<16>(
          output, v_base, weights, n_tokens, head_dim);
      break;
    default:
      accumulate_weighted_4x(output, v_base, weights, n_tokens, head_dim);
      break;
  }
}

} // namespace dpfp16
} // namespace kernels
} // namespace pace

#endif // PACE_DPFP16_KERNELS_H
