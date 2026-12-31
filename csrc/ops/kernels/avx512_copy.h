/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Shared AVX-512 unaligned memcpy helpers (dtype-agnostic 64B stores).
 ******************************************************************************/

#ifndef PACE_AVX512_COPY_H
#define PACE_AVX512_COPY_H

#include <immintrin.h>
#include <cstdint>
#include <cstring>

namespace pace {
namespace kernels {
namespace avx512_copy {

template <int N>
static inline void copy_chunks(
    void* __restrict__ dst,
    const void* __restrict__ src) {
  auto* d = reinterpret_cast<__m512i*>(dst);
  const auto* s = reinterpret_cast<const __m512i*>(src);
  for (int i = 0; i < N; ++i)
    _mm512_storeu_si512(d + i, _mm512_loadu_si512(s + i));
}

// head_dim is in elements; elem_size is bytes per element (2 for bf16/fp16).
static inline void copy_by_head_dim(
    void* __restrict__ dst,
    const void* __restrict__ src,
    int64_t head_dim,
    int64_t elem_size) {
  switch (head_dim) {
    case 32:
      copy_chunks<1>(dst, src);
      break;
    case 64:
      copy_chunks<2>(dst, src);
      break;
    case 128:
      copy_chunks<4>(dst, src);
      break;
    case 256:
      copy_chunks<8>(dst, src);
      break;
    case 512:
      copy_chunks<16>(dst, src);
      break;
    default:
      std::memcpy(dst, src, static_cast<size_t>(head_dim * elem_size));
      break;
  }
}

} // namespace avx512_copy
} // namespace kernels
} // namespace pace

#endif // PACE_AVX512_COPY_H
