/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

// Core helpers exposed as torch dispatcher ops. Replaces the previous pybind11
// `pace._C` module: registering through the dispatcher decouples libpace_cpp.so
// from CPython's ABI, so the same .so loads on any CPython 3.x via
// `torch.ops.load_library(...)`.

#include <string>
#include <vector>

#include <ATen/core/Tensor.h>
#include <torch/library.h>

#include <core/logging.h>
#include <core/threading.h>
#include <utils/utils.h>

namespace pace {
namespace {

void thread_bind_op(at::IntArrayRef cores) {
  std::vector<int32_t> cores_i32(cores.begin(), cores.end());
  thread_bind(cores_i32);
}

void log_op(int64_t level, const std::string& message) {
  pace_logger(level, message);
}

bool cpu_has_avx512fp16_op() {
  return cpu_has_avx512fp16();
}

bool cpu_has_avx512bf16_op() {
  return cpu_has_avx512bf16();
}

} // namespace
} // namespace pace

// `m.def(schema, fn)` registers a CompositeImplicitAutograd implementation,
// which is the right choice for tensor-free utility ops -- the dispatcher
// can't pick a backend by tensor argument because there are none.
TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.def("thread_bind(int[] cores) -> ()", &pace::thread_bind_op);
  m.def("log(int level, str message) -> ()", &pace::log_op);
  m.def("cpu_has_avx512fp16() -> bool", &pace::cpu_has_avx512fp16_op);
  m.def("cpu_has_avx512bf16() -> bool", &pace::cpu_has_avx512bf16_op);
}
