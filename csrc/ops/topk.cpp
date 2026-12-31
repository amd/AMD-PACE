/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <vector>

namespace pace {

at::Tensor topk_(
    at::Tensor logits,
    const at::Tensor& rows,
    const at::Tensor& top_k) {
  TORCH_CHECK(logits.device().is_cpu(), "logits must be on CPU");
  TORCH_CHECK(logits.scalar_type() == at::kFloat, "logits must be float32");
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");
  TORCH_CHECK(rows.device().is_cpu(), "rows must be on CPU");
  TORCH_CHECK(rows.scalar_type() == at::kLong, "rows must be int64");
  TORCH_CHECK(rows.dim() == 1, "rows must be 1D");
  TORCH_CHECK(top_k.device().is_cpu(), "top_k must be on CPU");
  TORCH_CHECK(top_k.scalar_type() == at::kLong, "top_k must be int64");
  TORCH_CHECK(top_k.dim() == 1, "top_k must be 1D");
  TORCH_CHECK(top_k.size(0) == rows.size(0), "top_k length must match rows");

  const auto logits_rows = logits.size(0);
  const auto active_rows = rows.size(0);
  const auto vocab_size = logits.size(1);
  if (active_rows == 0 || vocab_size == 0) {
    return logits;
  }

  const auto contiguous_rows = rows.contiguous();
  const auto contiguous_top_k = top_k.contiguous();
  auto* logits_data = logits.data_ptr<float>();
  const auto* rows_data = contiguous_rows.data_ptr<int64_t>();
  const auto* top_k_data = contiguous_top_k.data_ptr<int64_t>();
  const auto masked_value = std::numeric_limits<float>::lowest();

  for (int64_t index = 0; index < active_rows; ++index) {
    TORCH_CHECK(
        rows_data[index] >= 0 && rows_data[index] < logits_rows,
        "row index out of range");
  }

  const auto uniform_top_k =
      std::all_of(top_k_data + 1, top_k_data + active_rows, [&](int64_t value) {
        return value == top_k_data[0];
      });
  auto covers_all_rows = active_rows == logits_rows;
  for (int64_t index = 0; covers_all_rows && index < active_rows; ++index) {
    covers_all_rows = rows_data[index] == index;
  }
  if (uniform_top_k && covers_all_rows) {
    const auto k = top_k_data[0];
    if (k <= 0 || k >= vocab_size) {
      return logits;
    }
    const auto thresholds = std::get<0>(at::topk(logits, k, -1, true, true))
                                .select(1, k - 1)
                                .unsqueeze(1);
    logits.masked_fill_(logits < thresholds, masked_value);
    return logits;
  }

  at::parallel_for(0, active_rows, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> workspace(vocab_size);
    for (int64_t index = begin; index < end; ++index) {
      const auto row = rows_data[index];
      const auto k = top_k_data[index];
      if (k <= 0 || k >= vocab_size) {
        continue;
      }

      auto* row_data = logits_data + row * vocab_size;
      std::copy(row_data, row_data + vocab_size, workspace.begin());
      std::nth_element(
          workspace.begin(),
          workspace.begin() + k - 1,
          workspace.end(),
          std::greater<float>());
      const auto threshold = workspace[k - 1];
      for (int64_t token = 0; token < vocab_size; ++token) {
        if (row_data[token] < threshold) {
          row_data[token] = masked_value;
        }
      }
    }
  });

  return logits;
}

} // namespace pace

namespace {

TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.def("topk_(Tensor(a!) logits, Tensor rows, Tensor top_k) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(pace, CPU, m) {
  m.impl("topk_", pace::topk_);
}

} // namespace
