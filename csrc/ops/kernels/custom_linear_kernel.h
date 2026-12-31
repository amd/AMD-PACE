/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * CUSTOM backend linear kernel (AVX512_FP16 FMAs). Header stays free of SIMD
 * types so non-`-mavx512fp16` TUs can include it; gate calls on
 * cpu_has_avx512fp16().
 ******************************************************************************/

#ifndef PACE_CUSTOM_LINEAR_KERNEL_H
#define PACE_CUSTOM_LINEAR_KERNEL_H

#include <ATen/ATen.h>
#include <cstdint>

namespace pace {
namespace kernels {

// Register-block panel width. Weight N must be a multiple of this for the
// custom path; otherwise callers should fall back to oneDNN.
constexpr int64_t CUSTOM_LINEAR_NR = 64;

// K elements accumulated in fp16 before promoting to f32.
constexpr int64_t CUSTOM_LINEAR_KB = 256;

bool custom_linear_supported(int64_t N, int64_t K);

int64_t custom_linear_packed_size(int64_t N, int64_t K);

void custom_linear_pack_weight(
    const at::Half* W,
    int64_t N,
    int64_t K,
    at::Half* packed);

void custom_linear_compute(
    const at::Half* A,
    const at::Half* packed_W,
    const at::Half* bias,
    at::Half* C,
    int64_t M,
    int64_t N,
    int64_t K);

void custom_fused_mlp_compute(
    const at::Half* A,
    const at::Half* gate_packed,
    const at::Half* up_packed,
    const at::Half* down_packed,
    const at::Half* gate_bias,
    const at::Half* up_bias,
    const at::Half* down_bias,
    at::Half* C,
    at::Half* gate_buf,
    at::Half* inter_buf,
    int64_t M,
    int64_t K,
    int64_t I,
    int64_t H);

} // namespace kernels
} // namespace pace

#endif // PACE_CUSTOM_LINEAR_KERNEL_H
