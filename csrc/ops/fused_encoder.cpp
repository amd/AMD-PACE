/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <torch/custom_class.h>
#include <torch/library.h>

#include <core/logging.h>
#include <ops/kernels/fused_encoder.h>
#include <utils/utils.h>

namespace pace {
namespace {

// Empty tensors stand in for absent optional weights: TorchScript class
// constructors cannot take lists of optional tensors.
at::Tensor present_or_undefined(const at::Tensor& t) {
  return t.defined() && t.numel() > 0 ? t : at::Tensor();
}

class ModernBertEncoderStack : public torch::CustomClassHolder {
 public:
  ModernBertEncoderStack(
      at::Tensor embed_weight,
      at::Tensor embed_norm_w,
      at::Tensor embed_norm_b,
      std::vector<at::Tensor> attn_norm_w,
      std::vector<at::Tensor> attn_norm_b,
      std::vector<at::Tensor> wqkv,
      std::vector<at::Tensor> bqkv,
      std::vector<at::Tensor> wo,
      std::vector<at::Tensor> bo,
      std::vector<at::Tensor> mlp_norm_w,
      std::vector<at::Tensor> mlp_norm_b,
      std::vector<at::Tensor> wi,
      std::vector<at::Tensor> bi,
      std::vector<at::Tensor> wdown,
      std::vector<at::Tensor> bdown,
      at::Tensor final_norm_w,
      at::Tensor final_norm_b,
      std::vector<at::Tensor> rope_cos,
      std::vector<at::Tensor> rope_sin,
      std::vector<int64_t> half_window,
      int64_t num_heads,
      int64_t intermediate_size,
      double norm_eps) {
    TORCH_CHECK(
        cpu_has_avx512bf16(),
        "ModernBertEncoderStack requires a CPU with AVX512_BF16");
    const size_t L = wqkv.size();
    for (const auto* list :
         {&attn_norm_w,
          &attn_norm_b,
          &bqkv,
          &wo,
          &bo,
          &mlp_norm_w,
          &mlp_norm_b,
          &wi,
          &bi,
          &wdown,
          &bdown,
          &rope_cos,
          &rope_sin}) {
      TORCH_CHECK(
          list->size() == L,
          "ModernBertEncoderStack: every per-layer list needs ",
          L,
          " entries");
    }
    TORCH_CHECK(
        half_window.size() == L,
        "ModernBertEncoderStack: half_window needs one entry per layer");

    std::vector<kernels::EncoderLayerWeights> layers(L);
    for (size_t l = 0; l < L; ++l) {
      auto& w = layers[l];
      w.attn_norm_w = present_or_undefined(attn_norm_w[l]);
      w.attn_norm_b = present_or_undefined(attn_norm_b[l]);
      w.wqkv = wqkv[l];
      w.bqkv = present_or_undefined(bqkv[l]);
      w.wo = wo[l];
      w.bo = present_or_undefined(bo[l]);
      w.mlp_norm_w = present_or_undefined(mlp_norm_w[l]);
      w.mlp_norm_b = present_or_undefined(mlp_norm_b[l]);
      w.wi = wi[l];
      w.bi = present_or_undefined(bi[l]);
      w.wdown = wdown[l];
      w.bdown = present_or_undefined(bdown[l]);
      w.rope_cos = rope_cos[l];
      w.rope_sin = rope_sin[l];
      w.half_window = half_window[l];
    }
    stack_ = std::make_unique<kernels::ModernBertStack>(
        std::move(embed_weight),
        std::move(embed_norm_w),
        present_or_undefined(embed_norm_b),
        std::move(layers),
        std::move(final_norm_w),
        present_or_undefined(final_norm_b),
        num_heads,
        intermediate_size,
        norm_eps);
  }

  at::Tensor forward(
      const at::Tensor& input_ids,
      const c10::optional<at::Tensor>& attention_mask) {
    PROFILE_PACE_FUNCTION("modernbert_encoder_stack");
    return stack_->forward(input_ids, attention_mask);
  }

 private:
  std::unique_ptr<kernels::ModernBertStack> stack_;
};

TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.class_<ModernBertEncoderStack>("ModernBertEncoderStack")
      .def(
          torch::init<
              at::Tensor,
              at::Tensor,
              at::Tensor,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              at::Tensor,
              at::Tensor,
              std::vector<at::Tensor>,
              std::vector<at::Tensor>,
              std::vector<int64_t>,
              int64_t,
              int64_t,
              double>())
      .def("forward", &ModernBertEncoderStack::forward);
}

} // namespace
} // namespace pace
