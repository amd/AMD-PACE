/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Shared AVX-512 load/store trait over bf16 and fp16 (fp32 arithmetic lane).
 ******************************************************************************/

#ifndef PACE_AVX512_DTYPE_UTILS_H
#define PACE_AVX512_DTYPE_UTILS_H

#include <ops/kernels/avx512_bf16_utils.h>
#include <ops/kernels/avx512_half_utils.h>

namespace pace {
namespace kernels {
namespace impl {

template <typename T>
struct Avx512LoadStore;

template <>
struct Avx512LoadStore<at::BFloat16> {
  static __m512 load(const at::BFloat16* p) {
    return load_bf16_fp32(p);
  }
  static void store(at::BFloat16* p, __m512 v) {
    store_fp32_bf16(p, v);
  }
};

template <>
struct Avx512LoadStore<at::Half> {
  static __m512 load(const at::Half* p) {
    return load_fp16_fp32(p);
  }
  static void store(at::Half* p, __m512 v) {
    store_fp32_fp16(p, v);
  }
};

} // namespace impl
} // namespace kernels
} // namespace pace

#endif // PACE_AVX512_DTYPE_UTILS_H
