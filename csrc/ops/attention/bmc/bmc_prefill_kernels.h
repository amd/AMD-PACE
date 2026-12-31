/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * BMC BRGeMM tiled prefill kernel declarations.
 *
 * Separated from slab kernels because BMC uses:
 *   - Separate K and V tensors (not interleaved in a slab pool)
 *   - Head-major Q/O layout with flexible strides
 *
 * Reuses slab tiling constants and attn_dispatch.h SIMD primitives.
 * Templated on BFloat16 or Half.
 ******************************************************************************/

#ifndef PACE_BMC_PREFILL_KERNELS_H
#define PACE_BMC_PREFILL_KERNELS_H

#include <ATen/ATen.h>
#include <cstdint>
#include <vector>

namespace pace {
namespace kernels {

constexpr int64_t BMC_Q_TILE = 64;
constexpr int64_t BMC_N_MAX = 64;
constexpr int64_t BMC_MAX_REP = 16;

// K/V: *_ptr + kv_h * kv_head_stride + block * blk_size * head_dim
// Q/O: *_ptr + qh * q_head_stride + token * q_token_stride
template <typename scalar_t>
struct BmcKernelCtx {
  const scalar_t* k_ptr;
  const scalar_t* v_ptr;
  const scalar_t* q_ptr;
  scalar_t* o_ptr;
  int64_t num_q_heads, head_dim, num_kv, n_rep, blk_size;
  int64_t kv_head_stride; // elements between KV heads
  int64_t q_head_stride; // elements between Q/O heads
  int64_t q_token_stride; // elements between Q/O tokens
  float scale_f;
};

// BRGeMM tiled prefill for one (kv_head, q_tile) work item.
// Manages its own thread-local BrgemmCache internally.
template <typename scalar_t>
void bmc_prefill_tile(
    const BmcKernelCtx<scalar_t>& ctx,
    int64_t kv_len,
    int64_t q_len,
    int64_t q_offset,
    const std::vector<int64_t>& block_indices,
    int64_t kv_h,
    int64_t qt);

} // namespace kernels
} // namespace pace

#endif // PACE_BMC_PREFILL_KERNELS_H
