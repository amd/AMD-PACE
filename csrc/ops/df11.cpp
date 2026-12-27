/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <ATen/ATen.h>
#include <core/logging.h>
#include <ops/df11.h>
#include <ops/kernels/df11_kernel.h>
#include <torch/library.h>

namespace pace {

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> df11_encode(
    const at::Tensor& weight,
    int64_t chunk_size,
    int64_t max_code_length) {
  PROFILE_PACE_FUNCTION("df11_encode");
  TORCH_CHECK(
      weight.device().is_cpu(), "df11_encode: weight must be a CPU tensor");
  TORCH_CHECK(
      weight.scalar_type() == at::kBFloat16,
      "df11_encode: weight must be BFloat16, got ",
      weight.scalar_type());
  TORCH_CHECK(weight.is_contiguous(), "df11_encode: weight must be contiguous");
  // Each chunk's sign_mantissa bytes are whole 64-byte cache lines, and the
  // per-chunk exponent counts fit in uint16.
  TORCH_CHECK(
      chunk_size >= 64 && chunk_size <= 32768 && chunk_size % 64 == 0,
      "df11_encode: chunk_size must be a multiple of 64 in [64, 32768], got ",
      chunk_size);
  // 8 bits are always enough for the 256 exponent values; 16 bounds the
  // decoder's lookup table at 64K entries.
  TORCH_CHECK(
      max_code_length >= 8 && max_code_length <= 16,
      "df11_encode: max_code_length must be in [8, 16], got ",
      max_code_length);

  auto outputs =
      kernels::df11_encode_kernel(weight, chunk_size, max_code_length);

  PROFILE_ADD_INFO(
      logging::sizes_to_string(weight),
      " chunk_size=",
      chunk_size,
      " stream_bytes=",
      std::get<1>(outputs).numel());
  return outputs;
}

} // namespace pace

namespace {

TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.def(
      "df11_encode(Tensor weight, int chunk_size, int max_code_length) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(pace, CPU, m) {
  m.impl("df11_encode", pace::df11_encode);
}

} // namespace
