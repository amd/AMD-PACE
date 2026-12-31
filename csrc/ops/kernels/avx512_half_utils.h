/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Register-level fp16 <-> fp32 conversion helpers shared by the AVX-512
 * kernels. Uses AVX512F cvtph / cvtps_ph only — no AVX512_FP16 required.
 * (Native `_Float16` / `__m512h` helpers live in avx512_fp16_utils.h.)
 *
 * REQUIRES: -mavx512f compiler flags, so include this only from
 * *_avx512.cpp translation units.
 ******************************************************************************/

#ifndef PACE_AVX512_HALF_UTILS_H
#define PACE_AVX512_HALF_UTILS_H

#include <ATen/ATen.h>
#include <immintrin.h>
#include <cstdint>

namespace pace {
namespace kernels {
namespace impl {

inline __m512 load_fp16_fp32(const at::Half* p) {
  __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_cvtph_ps(raw);
}

inline void store_fp32_fp16(at::Half* p, __m512 v) {
  __m256i packed =
      _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), packed);
}

inline void load_fp16_to_fp32(float* dst, const at::Half* src, int64_t dim) {
  const int64_t vec_end = dim & ~15LL;
  for (int64_t j = 0; j < vec_end; j += 16) {
    _mm512_storeu_ps(dst + j, load_fp16_fp32(src + j));
  }
  for (int64_t j = vec_end; j < dim; ++j) {
    dst[j] = static_cast<float>(src[j]);
  }
}

} // namespace impl
} // namespace kernels
} // namespace pace

#endif // PACE_AVX512_HALF_UTILS_H
