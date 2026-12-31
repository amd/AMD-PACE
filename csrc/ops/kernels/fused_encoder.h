/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#ifndef PACE_FUSED_ENCODER_H
#define PACE_FUSED_ENCODER_H

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

#include <memory>
#include <vector>

namespace pace {
namespace kernels {

// Weights of one pre-norm ModernBERT encoder layer, already in the layout the
// fused kernel consumes (see pace/llm/models/modernbert.py).
//   - Norm weights/biases are fp32 [D]; an undefined attn_norm_w is identity.
//   - wqkv/wo/wi/wdown are bf16 VNNI blocks [N/32, K/64, 32, 32, 2].
//   - wqkv rows are permuted per head so each 32-column tile holds 16 rotary
//     dims and their 16 partners; wi rows interleave 16 activated and 16
//     multiplier rows per tile.
//   - Linear biases are fp32 in the same (permuted) column order, or undefined.
//   - rope_cos/rope_sin are fp32 [max_positions, head_dim / 2].
//   - half_window > 0 limits attention to |i - j| <= half_window.
struct EncoderLayerWeights {
  at::Tensor attn_norm_w, attn_norm_b;
  at::Tensor wqkv, bqkv;
  at::Tensor wo, bo;
  at::Tensor mlp_norm_w, mlp_norm_b;
  at::Tensor wi, bi;
  at::Tensor wdown, bdown;
  at::Tensor rope_cos, rope_sin;
  int64_t half_window = 0;
};

struct EncoderKernels;

// Runs embedding lookup + norm, every encoder layer, and the final norm in a
// single OpenMP parallel region. Phases inside a layer are separated by a
// spin barrier instead of separate parallel regions, which dominate the cost
// of small encoder forwards on many-core CPUs.
class ModernBertStack {
 public:
  ModernBertStack(
      at::Tensor embed_weight,
      at::Tensor embed_norm_w,
      at::Tensor embed_norm_b,
      std::vector<EncoderLayerWeights> layers,
      at::Tensor final_norm_w,
      at::Tensor final_norm_b,
      int64_t num_heads,
      int64_t intermediate_size,
      double norm_eps);
  ~ModernBertStack();

  // input_ids: [B, S] integer token ids. attention_mask: optional [B, S]
  // (nonzero = attend). Returns the final-normed hidden states [B, S, D] bf16.
  at::Tensor forward(
      const at::Tensor& input_ids,
      const c10::optional<at::Tensor>& attention_mask) const;

 private:
  at::Tensor embed_weight_, embed_norm_w_, embed_norm_b_;
  at::Tensor final_norm_w_, final_norm_b_;
  std::vector<EncoderLayerWeights> layers_;
  int64_t hidden_, heads_, head_dim_, inter_, max_positions_;
  float eps_;
  std::unique_ptr<EncoderKernels> kernels_;
};

} // namespace kernels
} // namespace pace

#endif // PACE_FUSED_ENCODER_H
