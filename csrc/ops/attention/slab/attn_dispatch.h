/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Overload-based helpers routing to dpbf16:: / dpfp16::.
 * Half overloads use target("avx512fp16"); guard call sites with
 * cpu_has_avx512fp16().
 ******************************************************************************/

#ifndef PACE_ATTN_DISPATCH_H
#define PACE_ATTN_DISPATCH_H

#include <ATen/ATen.h>
#include <immintrin.h>
#include <ops/attention/slab/dpbf16_kernels.h>
#include <ops/attention/slab/dpfp16_kernels.h>
#include <ops/kernels/avx512_copy.h>
#include <ops/kernels/avx512_fp16_utils.h>
#include <cstdint>
#include <cstring>

namespace pace {
namespace kernels {
namespace attn {

inline float dot_product(
    const at::BFloat16* a,
    const at::BFloat16* b,
    int64_t n) {
  return dpbf16::dot_product(a, b, n);
}

PACE_AVX512FP16_FN inline float dot_product(
    const at::Half* a,
    const at::Half* b,
    int64_t n) {
  return dpfp16::dot_product(a, b, n);
}

inline void accumulate_weighted_regblock(
    float* output,
    const at::BFloat16* v_base,
    const float* weights,
    int64_t n_tokens,
    int64_t head_dim) {
  dpbf16::accumulate_weighted_regblock(
      output, v_base, weights, n_tokens, head_dim);
}

PACE_AVX512FP16_FN inline void accumulate_weighted_regblock(
    float* output,
    const at::Half* v_base,
    const float* weights,
    int64_t n_tokens,
    int64_t head_dim) {
  dpfp16::accumulate_weighted_regblock(
      output, v_base, weights, n_tokens, head_dim);
}

template <typename T>
inline void copy_avx512(void* dst, const void* src, int64_t head_dim) {
  avx512_copy::copy_by_head_dim(dst, src, head_dim, sizeof(T));
}

inline void store16_from_fp32(at::BFloat16* dst, __m512 v) {
  _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(dst),
      reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v)));
}

PACE_AVX512FP16_FN inline void store16_from_fp32(at::Half* dst, __m512 v) {
  __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), h);
}

template <typename T>
inline T to_scalar(float v) {
  return T(v);
}

inline void scale_load_store_16(
    at::BFloat16* dst,
    const at::BFloat16* src,
    __m512 vscale) {
  __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
  __m512 fp32 = _mm512_cvtpbh_ps(reinterpret_cast<__m256bh>(raw));
  fp32 = _mm512_mul_ps(fp32, vscale);
  _mm256_storeu_si256(
      reinterpret_cast<__m256i*>(dst),
      reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(fp32)));
}

PACE_AVX512FP16_FN inline void scale_load_store_16(
    at::Half* dst,
    const at::Half* src,
    __m512 vscale) {
  __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
  __m512 fp32 = _mm512_cvtph_ps(raw);
  fp32 = _mm512_mul_ps(fp32, vscale);
  __m256i h =
      _mm512_cvtps_ph(fp32, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), h);
}

} // namespace attn
} // namespace kernels
} // namespace pace

#endif // PACE_ATTN_DISPATCH_H
