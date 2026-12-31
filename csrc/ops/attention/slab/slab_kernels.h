/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * SLAB attention kernel declarations, templated on BFloat16 or Half.
 *
 * KernelCtx and function declarations only. BRGeMM infrastructure
 * (BrgemmCache, init_brgemm_cache) lives entirely in slab_prefill_avx512.cpp.
 *
 * Implementations in separate compilation units:
 *   - slab_decode_avx512.cpp:   SlabDecode<> static kernels
 *   - slab_prefill_avx512.cpp:  prefill_tile (+ BrgemmCache internally)
 *   - slab_attention_avx512.cpp: SlabPool::attention (5-way OMP dispatch)
 ******************************************************************************/

#ifndef PACE_SLAB_KERNELS_H
#define PACE_SLAB_KERNELS_H

#include <ATen/ATen.h>
#include <cstdint>
#include <vector>

namespace pace {
namespace kernels {

constexpr int64_t SLAB_Q_TILE = 64;
constexpr int64_t SLAB_N_MAX = 64;
constexpr int64_t SLAB_MAX_REP = 16;
// One decode sequence has only num_kv GQA items, so filling 256 threads at
// num_kv = 8 needs 32 splits.
constexpr int64_t SLAB_MAX_SPLITS = 32;

struct PartialSoftmax {
  float max_score;
  float sum_exp;
  float output_fp32[512];
};

template <typename scalar_t>
struct KernelCtx {
  const scalar_t* pool_ptr;
  const scalar_t* q_ptr;
  scalar_t* o_ptr;
  int64_t num_q_heads, head_dim, num_kv, n_rep, blk_size;
  int64_t ph, pb, pvo; // pool strides
  int64_t token_stride; // num_q_heads * head_dim
  float scale_f;
  int64_t sliding_window;
  // Chunked (local) attention window (Llama4 iRoPE local layers). 0 disables.
  // A query at position q attends only to keys in its own chunk
  // [floor(q/chunk_size)*chunk_size, q]; see kv_visible_start().
  int64_t chunk_size;
  bool has_sinks;
  const float* sinks_ptr;
};

// Inclusive lower bound on the visible KV position for a query at absolute
// position q_pos, combining sliding-window and chunked (local) attention.
// Both constraints are contiguous suffixes, so keys with position < this
// bound are masked; keys in [bound, q_pos] are kept (causal upper bound is
// applied separately by each kernel).
inline int64_t kv_visible_start(
    int64_t sliding_window,
    int64_t chunk_size,
    int64_t q_pos) {
  int64_t lo = 0;
  if (sliding_window > 0)
    lo = q_pos - sliding_window + 1;
  if (chunk_size > 0) {
    const int64_t chunk_start = q_pos - (q_pos % chunk_size);
    if (chunk_start > lo)
      lo = chunk_start;
  }
  return lo > 0 ? lo : 0;
}

template <typename scalar_t>
inline int64_t kv_visible_start(const KernelCtx<scalar_t>& ctx, int64_t q_pos) {
  return kv_visible_start(ctx.sliding_window, ctx.chunk_size, q_pos);
}

// BRGeMM tiled prefill for one (kv_head, q_tile) work item.
// Manages its own thread-local BrgemmCache internally.
template <typename scalar_t>
void prefill_tile(
    const KernelCtx<scalar_t>& ctx,
    int64_t kv_len,
    int64_t q_len,
    int64_t q_offset,
    const std::vector<int64_t>& block_indices,
    int64_t kv_h,
    int64_t qt);

namespace impl {

// Decode kernels bundled by dtype; no instances — call
// SlabDecode<scalar_t>::decode_one_head(...). Explicitly instantiated for
// BFloat16 and Half in slab_decode_avx512.cpp.
template <typename scalar_t>
struct SlabDecode {
  static void decode_one_head(
      const KernelCtx<scalar_t>& ctx,
      const scalar_t* q_ptr,
      const std::vector<int64_t>& block_indices,
      int64_t seq_len,
      int64_t kv_h,
      float sink_bias,
      scalar_t* out_ptr);

  static void decode_gqa_group(
      const KernelCtx<scalar_t>& ctx,
      const scalar_t* const* q_ptrs,
      int64_t n_rep,
      const std::vector<int64_t>& block_indices,
      int64_t seq_len,
      int64_t kv_h,
      const float* sink_biases,
      scalar_t* const* out_ptrs);

  static void decode_gqa_group_partial(
      const KernelCtx<scalar_t>& ctx,
      const scalar_t* const* q_ptrs,
      int64_t n_rep,
      const std::vector<int64_t>& block_indices,
      int64_t seq_len,
      int64_t kv_h,
      int64_t blk_start,
      int64_t blk_end,
      PartialSoftmax* partials);

  static void reduce_gqa_partials(
      const PartialSoftmax* partials,
      int64_t num_splits,
      int64_t n_rep,
      int64_t head_dim,
      const float* sink_biases,
      scalar_t* const* out_ptrs);

  static void multi_token_decode_one_row(
      const KernelCtx<scalar_t>& ctx,
      const scalar_t* q_row,
      const std::vector<int64_t>& block_indices,
      int64_t kv_len,
      int64_t q_pos,
      int64_t kv_h,
      float sink_bias,
      scalar_t* out_ptr);
};

} // namespace impl
} // namespace kernels
} // namespace pace

#endif // PACE_SLAB_KERNELS_H
