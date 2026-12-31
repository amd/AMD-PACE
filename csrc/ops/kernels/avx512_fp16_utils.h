/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Shared AVX512_FP16 helpers. Use `PACE_AVX512FP16_FN` on symbols that touch
 * `_Float16` / `__m512h`; do not enable `-mavx512fp16` TU-wide.
 ******************************************************************************/

#ifndef PACE_AVX512_FP16_UTILS_H
#define PACE_AVX512_FP16_UTILS_H

#include <ATen/ATen.h>
#include <cstring>

#ifndef PACE_AVX512FP16_FN
#define PACE_AVX512FP16_FN __attribute__((target("avx512fp16")))
#endif

namespace pace {
namespace kernels {
namespace impl {

// Bit-identical cast; avoid `operator float()` which would upcast/downcast.
PACE_AVX512FP16_FN
static inline _Float16 half_to_f16(at::Half v) {
  _Float16 out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

PACE_AVX512FP16_FN
static inline at::Half f16_to_half(_Float16 v) {
  at::Half out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

} // namespace impl
} // namespace kernels
} // namespace pace

#endif // PACE_AVX512_FP16_UTILS_H
