/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <core/logging.h>
#include <ops/custom_linear.h>
#include <ops/kernels/custom_linear_kernel.h>
#include <torch/library.h>
#include <utils/utils.h>

namespace pace {
namespace {

const at::Half* optional_bias_ptr(const at::Tensor& bias, int64_t expected_n) {
  if (bias.dim() == 0 || bias.numel() == 0)
    return nullptr;
  TORCH_CHECK(
      bias.dim() == 1 && bias.size(0) == expected_n &&
          bias.scalar_type() == at::kHalf && bias.is_contiguous(),
      "pace::custom_*: invalid bias for N=",
      expected_n);
  return bias.data_ptr<at::Half>();
}

} // namespace

at::Tensor custom_pack_weight(const at::Tensor& weight) {
  TORCH_CHECK(
      weight.device().is_cpu(), "pace::custom_pack_weight: weight must be CPU");
  TORCH_CHECK(
      weight.dim() == 2,
      "pace::custom_pack_weight: weight must be 2D, got ",
      weight.dim(),
      "D");
  TORCH_CHECK(
      weight.scalar_type() == at::kHalf,
      "pace::custom_pack_weight: weight must be float16");

  const int64_t N = weight.size(0);
  const int64_t K = weight.size(1);
  if (!cpu_has_avx512fp16() || !kernels::custom_linear_supported(N, K)) {
    return at::empty({0}, weight.options());
  }

  at::Tensor w = weight.contiguous();
  at::Tensor packed = at::empty({N, K}, w.options());
  kernels::custom_linear_pack_weight(
      w.data_ptr<at::Half>(), N, K, packed.data_ptr<at::Half>());
  return packed;
}

at::Tensor custom_linear(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const c10::optional<at::Tensor>& bias_opt) {
  PROFILE_PACE_FUNCTION("custom_linear");
  check_fp16_simd_supported("custom_linear");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf &&
          packed_weight.scalar_type() == at::kHalf,
      "pace::custom_linear only supports float16");
  TORCH_CHECK(
      packed_weight.dim() == 2 && packed_weight.is_contiguous(),
      "pace::custom_linear: packed weight must be contiguous 2D");

  const int64_t N = packed_weight.size(0);
  const int64_t K = packed_weight.size(1);
  TORCH_CHECK(
      kernels::custom_linear_supported(N, K),
      "pace::custom_linear: unsupported weight shape [",
      N,
      ", ",
      K,
      "]");
  TORCH_CHECK(
      input.dim() >= 1 && input.size(input.dim() - 1) == K,
      "pace::custom_linear got incompatible input and weight, got ",
      input.sizes(),
      " for input and ",
      packed_weight.sizes(),
      " for weight.");

  at::Tensor bias = get_bias_from_opt(bias_opt);
  const at::SymIntArrayRef input_sizes = input.sym_sizes();
  at::Tensor input_reshaped = flatten_to_2D(input).contiguous();
  at::Tensor output =
      at::empty({input_reshaped.size(0), N}, input.scalar_type());

  kernels::custom_linear_compute(
      input_reshaped.data_ptr<at::Half>(),
      packed_weight.data_ptr<at::Half>(),
      optional_bias_ptr(bias.contiguous(), N),
      output.data_ptr<at::Half>(),
      input_reshaped.size(0),
      N,
      K);
  return restore_from_2D(output, input_sizes);
}

at::Tensor custom_fused_mlp(
    const at::Tensor& input,
    const at::Tensor& gate_packed,
    const at::Tensor& up_packed,
    const at::Tensor& down_packed,
    const c10::optional<at::Tensor>& gate_bias,
    const c10::optional<at::Tensor>& up_bias,
    const c10::optional<at::Tensor>& down_bias) {
  PROFILE_PACE_FUNCTION("custom_fused_mlp");
  check_fp16_simd_supported("custom_fused_mlp");
  TORCH_CHECK(
      input.scalar_type() == at::kHalf,
      "pace::custom_fused_mlp: input must be float16");
  TORCH_CHECK(
      gate_packed.dim() == 2 && up_packed.dim() == 2 &&
          down_packed.dim() == 2 && gate_packed.is_contiguous() &&
          up_packed.is_contiguous() && down_packed.is_contiguous(),
      "pace::custom_fused_mlp: packed weights must be contiguous 2D");
  TORCH_CHECK(
      gate_packed.sizes() == up_packed.sizes(),
      "pace::custom_fused_mlp: gate/up shape mismatch");

  const int64_t I = gate_packed.size(0);
  const int64_t K = gate_packed.size(1);
  const int64_t H = down_packed.size(0);
  TORCH_CHECK(
      down_packed.size(1) == I,
      "pace::custom_fused_mlp: down packed input dim mismatch");
  TORCH_CHECK(
      kernels::custom_linear_supported(I, K) &&
          kernels::custom_linear_supported(H, I),
      "pace::custom_fused_mlp: unsupported packed shapes gate/up [",
      I,
      ", ",
      K,
      "], down [",
      H,
      ", ",
      I,
      "] (N must be a multiple of ",
      kernels::CUSTOM_LINEAR_NR,
      ")");
  TORCH_CHECK(
      input.dim() >= 1 && input.size(-1) == K,
      "pace::custom_fused_mlp: expected input[..., ",
      K,
      "], got ",
      input.sizes());

  at::Tensor gb = get_bias_from_opt(gate_bias);
  at::Tensor ub = get_bias_from_opt(up_bias);
  at::Tensor db = get_bias_from_opt(down_bias);
  if (gb.dim() != 0)
    gb = gb.contiguous();
  if (ub.dim() != 0)
    ub = ub.contiguous();
  if (db.dim() != 0)
    db = db.contiguous();

  at::Tensor in2d = input.reshape({-1, K}).contiguous();
  const int64_t M = in2d.size(0);
  at::Tensor out = at::empty({M, H}, in2d.options());
  at::Tensor gate_buf = at::empty({M, I}, in2d.options());
  at::Tensor inter_buf = at::empty({M, I}, in2d.options());

  kernels::custom_fused_mlp_compute(
      in2d.data_ptr<at::Half>(),
      gate_packed.data_ptr<at::Half>(),
      up_packed.data_ptr<at::Half>(),
      down_packed.data_ptr<at::Half>(),
      optional_bias_ptr(gb, I),
      optional_bias_ptr(ub, I),
      optional_bias_ptr(db, H),
      out.data_ptr<at::Half>(),
      gate_buf.data_ptr<at::Half>(),
      inter_buf.data_ptr<at::Half>(),
      M,
      K,
      I,
      H);

  return restore_from_2D(out, input.sym_sizes());
}

} // namespace pace

namespace {

TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.def("custom_pack_weight(Tensor weight) -> Tensor");
  m.def(
      "custom_linear(Tensor input, Tensor packed_weight, Tensor? bias) -> Tensor");
  m.def(
      "custom_fused_mlp(Tensor input, Tensor gate_packed, Tensor up_packed, "
      "Tensor down_packed, Tensor? gate_bias, Tensor? up_bias, "
      "Tensor? down_bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(pace, CPU, m) {
  m.impl("custom_pack_weight", pace::custom_pack_weight);
  m.impl("custom_linear", pace::custom_linear);
  m.impl("custom_fused_mlp", pace::custom_fused_mlp);
}

} // namespace
