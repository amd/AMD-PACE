/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <core/logging.h>
#include <ops/kernels/aocl_dlp_linear_kernel.h>
#include <torch/library.h>
#include <utils/utils.h>
#include <algorithm>
#include <cctype>
#include <cstdlib> // for getenv
#include <type_traits>
namespace pace {
using namespace logging;

template <typename AtenScalar, typename DlpScalar>
void _aocl_dlp_call_gemm(
    at::Tensor& output,
    const at::Tensor& input_2d,
    const at::Tensor& weight,
    const void* pBias,
    const void* pMul,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    PostOpType post_op,
    MatmulConfig& matmul_config) {
  const DlpScalar* A =
      reinterpret_cast<const DlpScalar*>(input_2d.data_ptr<AtenScalar>());
  const DlpScalar* B =
      reinterpret_cast<const DlpScalar*>(weight.data_ptr<AtenScalar>());
  DlpScalar* C = reinterpret_cast<DlpScalar*>(output.data_ptr<AtenScalar>());
  const DlpScalar* bias = static_cast<const DlpScalar*>(pBias);
  const DlpScalar* mul = static_cast<const DlpScalar*>(pMul);

  static_assert(
      std::is_same_v<AtenScalar, at::BFloat16> ||
          std::is_same_v<AtenScalar, at::Half>,
      "_aocl_dlp_call_gemm supports only BFloat16 and Half");
  if constexpr (std::is_same_v<AtenScalar, at::Half>) {
    // AOCL fp16 GEMM reads C even with beta=0 (0*NaN=NaN on garbage).
    output.zero_();
  }
  aocl_dlp_matmul(A, B, C, M, K, N, bias, post_op, mul, &matmul_config);
}
// Helper function to validate input and weight tensors
void _validate_dlp_inputs(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::string& op_name,
    c10::optional<at::Tensor> multiplier,
    const at::Tensor& bias = at::Tensor()) {
  int expected_input_dim = 3;
  TORCH_CHECK(
      (input.scalar_type() == weight.scalar_type()),
      "pace::",
      op_name,
      " got mismatched types, input: ",
      input.scalar_type(),
      ", weight: ",
      weight.scalar_type(),
      ".");
  TORCH_CHECK(
      dtype_supported(input.scalar_type(), {at::kBFloat16, at::kHalf}),
      "pace::",
      op_name,
      " only supports bfloat16 and float16 types.");
  TORCH_CHECK(
      input.dim() == expected_input_dim,
      "pace::",
      op_name,
      " expected input to be ",
      expected_input_dim,
      "D, but got ",
      input.dim(),
      "D.");
  TORCH_CHECK(
      weight.dim() == 2,
      "pace::",
      op_name,
      " expected weight to be 2D, but got ",
      weight.dim(),
      "D.");
  if (multiplier.has_value() && multiplier.value().numel() > 0 &&
      multiplier.value().dim() != 0) {
    TORCH_CHECK(
        multiplier.value().scalar_type() == input.scalar_type(),
        "pace::",
        op_name,
        " got mismatched types, input: ",
        input.scalar_type(),
        ", multiplier: ",
        multiplier.value().scalar_type(),
        ".");
    TORCH_CHECK(
        multiplier.value().dim() == expected_input_dim,
        "pace::",
        op_name,
        " expected multiplier to be ",
        expected_input_dim,
        "D, but got ",
        multiplier.value().dim(),
        "D.");
    const int64_t batch_size = input.size(0);
    const int64_t seq_len = input.size(1);
    const int64_t N = weight.size(1);
    TORCH_CHECK(
        multiplier.value().numel() == batch_size * seq_len * N,
        "pace::",
        op_name,
        " expected multiplier size to match output size (batch*seq_len*N=",
        batch_size * seq_len * N,
        "), but got ",
        multiplier.value().numel(),
        " elements.");
  }
  if ((bias.numel() > 0 and bias.dim() != 0)) {
    TORCH_CHECK(
        (bias.scalar_type() == input.scalar_type()),
        "pace::",
        op_name,
        " got mismatched types, input: ",
        input.scalar_type(),
        ", bias: ",
        bias.scalar_type(),
        ".");
    TORCH_CHECK(
        bias.dim() == 1,
        "pace::",
        op_name,
        " expected bias to be 1D, but got ",
        bias.dim(),
        "D.");
    TORCH_CHECK(
        bias.size(0) == weight.size(1),
        "pace::",
        op_name,
        " expected bias size to match output size, but got ",
        bias.size(0),
        " and ",
        weight.size(1),
        ".");
  }
}

// Helper function to map activation string to PostOpType.
// activation should be the activation name only (e.g. "silu", "relu");
// op_name for errors is built as "dlp_linear_" + activation.
PostOpType get_post_op_type(const std::string& activation) {
  if (activation.find("plain") != std::string::npos) {
    return PostOpType::NONE;
  } else if (activation.find("relu") != std::string::npos) {
    return PostOpType::RELU;
  } else if (activation.find("gelu") != std::string::npos) {
    return PostOpType::GELU;
  } else if (activation.find("silu") != std::string::npos) {
    return PostOpType::SILU;
  } else if (activation.find("mul") != std::string::npos) {
    return PostOpType::MUL;
  }
  TORCH_CHECK(
      false,
      "pace::dlp_linear_",
      activation,
      " unsupported activation type: \"",
      activation,
      "\". Supported types are: plain, relu, gelu, silu, mul.");
  return PostOpType::NONE; // unreachable
}

// Returns true if PACE_USE_AOCL_DLP_RESHAPE env var is enabled.
// Default (unset): enabled. "1": enabled. "0": disabled.
// Any other value: print a message and enable.
static bool use_dlp_reshape_from_env() {
  static const bool kUseDlpReshape = []() {
    const char* env_val = std::getenv("PACE_USE_AOCL_DLP_RESHAPE");
    if (env_val == nullptr) {
      return true; // unset: default enabled
    }
    std::string val(env_val);
    const size_t start = val.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
      val.clear();
    } else {
      const size_t end = val.find_last_not_of(" \t\r\n");
      val = val.substr(start, end - start + 1);
    }
    if (val == "0") {
      return false; // explicitly disabled
    }
    if (val == "1") {
      return true; // explicitly enabled
    }
    // Any other value: warn and enable
    PACE_LOG_WARNING(
        "PACE_USE_AOCL_DLP_RESHAPE has invalid value \"",
        val,
        "\"; expected \"0\" or \"1\". Defaulting to enabled (1).");
    return true;
  }();
  return kUseDlpReshape;
}

// Helper function for linear kernel (with and without activation).
// activation is the activation name only (e.g. "silu", "relu"); op_name for
// validation and profiling is "dlp_linear_" + activation.
at::Tensor _aocl_dlp_linear(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& bias,
    const std::string& activation,
    c10::optional<at::Tensor> multiplier) {
  const std::string op_name = "dlp_linear_" + activation;
  PROFILE_PACE_FUNCTION(op_name);
  _validate_dlp_inputs(input, weight, op_name, multiplier, bias);

  // Determine post-op type
  PostOpType post_op = get_post_op_type(activation);

  // Get multiplier tensor if available
  auto multiplier_tensor = multiplier.has_value()
      ? multiplier.value()
      : at::empty({0}, input.options());

  // Handle weight tensor (no transposition needed; AOCL-DLP expects K x N)
  at::Tensor weight_transposed = weight;

  // Get dimensions: input is [batch, seq_len, K], weight is [K, N]
  // Flatten input to [M, K] where M = batch * seq_len
  const int64_t batch_size = input.size(0);
  const int64_t seq_len = input.size(1);
  const int64_t K = input.size(2);
  const int64_t N = weight_transposed.size(1);
  const int64_t M = batch_size * seq_len;

  // Flatten input to 2D for matmul: [M, K]
  at::Tensor input_2d = input.reshape({M, K}).contiguous();

  // Allocate output tensor: [M, N]
  at::Tensor output = at::empty({M, N}, input.options());

  MatmulConfig matmul_config;
  // Note: we pre-transpose the weight tensor into weight_transposed, so
  // matmul_config.transb remains at its default.

  // When AOCL-DLP reshape is used, weight is in reordered layout; we must set
  // mem_format_b='R' so the matmul kernel interprets the B matrix correctly.
  if (use_dlp_reshape_from_env()) {
    matmul_config.mem_format_b = 'R';
  }

  // Dtype-agnostic prep shared by bf16/fp16 paths.
  at::Tensor bias_contig;
  const void* pBias = nullptr;
  if (bias.numel() > 0 && bias.dim() != 0) {
    bias_contig = bias.contiguous();
    pBias = bias_contig.data_ptr();
  }
  at::Tensor mul_2d;
  const void* pMul = nullptr;
  if (multiplier_tensor.numel() > 0 && multiplier_tensor.dim() != 0) {
    mul_2d = multiplier_tensor.reshape({M, N}).contiguous();
    pMul = mul_2d.data_ptr();
  }

  const unsigned int Mu = static_cast<unsigned int>(M);
  const unsigned int Ku = static_cast<unsigned int>(K);
  const unsigned int Nu = static_cast<unsigned int>(N);
  if (input.scalar_type() == at::kBFloat16) {
    _aocl_dlp_call_gemm<at::BFloat16, bfloat16>(
        output,
        input_2d,
        weight_transposed,
        pBias,
        pMul,
        Mu,
        Ku,
        Nu,
        post_op,
        matmul_config);
  } else {
    _aocl_dlp_call_gemm<at::Half, float16>(
        output,
        input_2d,
        weight_transposed,
        pBias,
        pMul,
        Mu,
        Ku,
        Nu,
        post_op,
        matmul_config);
  }

  // Reshape output back to [batch, seq_len, N]
  output = output.reshape({batch_size, seq_len, N});

  if (activation == "mul" && multiplier_tensor.numel() > 0 &&
      multiplier_tensor.dim() != 0) {
    PROFILE_ADD_INFO_LINEAR(
        input,
        weight,
        bias,
        output,
        at::ArrayRef({multiplier_tensor}),
        {"mul"});
  } else {
    PROFILE_ADD_INFO_LINEAR(input, weight, bias, output, {}, {activation});
  }
  return output;
}
//----------------------------------------------------------PUBLIC API

at::Tensor aocl_dlp_linear_silu(
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::optional<at::Tensor> bias_opt) {
  auto bias = get_bias_from_opt(bias_opt, input.options());
  return _aocl_dlp_linear(input, weight, bias, "silu", std::nullopt);
}

at::Tensor aocl_dlp_linear_relu(
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::optional<at::Tensor> bias_opt) {
  auto bias = get_bias_from_opt(bias_opt, input.options());
  return _aocl_dlp_linear(input, weight, bias, "relu", std::nullopt);
}

at::Tensor aocl_dlp_linear_gelu(
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::optional<at::Tensor> bias_opt) {
  auto bias = get_bias_from_opt(bias_opt, input.options());
  return _aocl_dlp_linear(input, weight, bias, "gelu", std::nullopt);
}

at::Tensor aocl_dlp_linear_plain(
    const at::Tensor& input,
    const at::Tensor& weight,
    c10::optional<at::Tensor> bias_opt) {
  auto bias = get_bias_from_opt(bias_opt, input.options());
  return _aocl_dlp_linear(input, weight, bias, "plain", std::nullopt);
}

at::Tensor aocl_dlp_linear_mul(
    const at::Tensor& input,
    const at::Tensor& multiplier,
    const at::Tensor& weight,
    c10::optional<at::Tensor> bias_opt) {
  auto bias = get_bias_from_opt(bias_opt, input.options());
  return _aocl_dlp_linear(input, weight, bias, "mul", multiplier);
}

// Reshapes weight for AOCL-DLP matmul. Expects weight with shape [K, N]
// (size(0) = K, size(1) = N). Callers must pass already-transposed weights;
// the Python backend transposes to [K, N] before calling this op.
at::Tensor aocl_dlp_reshape_weights(const at::Tensor& weight) {
  TORCH_CHECK(
      weight.dim() == 2,
      "pace::aocl_dlp_reshape_weights expected weight to be 2D, but got ",
      weight.dim(),
      "D.");

  TORCH_CHECK(
      dtype_supported(weight.scalar_type(), {at::kBFloat16, at::kHalf}),
      "pace::aocl_dlp_reshape_weights only supports bfloat16 and float16, got ",
      weight.scalar_type());

  at::Tensor weight_contig = weight.contiguous();
  const int64_t K = weight_contig.size(0);
  const int64_t N = weight_contig.size(1);
  const bool is_bf16 = weight_contig.scalar_type() == at::kBFloat16;
  const size_t elem_size = is_bf16 ? sizeof(at::BFloat16) : sizeof(at::Half);

  const unsigned int Ku = static_cast<unsigned int>(K);
  const unsigned int Nu = static_cast<unsigned int>(N);
  const size_t buf_size = is_bf16
      ? aocl_dlp_reshape_buf_size<bfloat16>('R', 'N', 'B', Ku, Nu)
      : aocl_dlp_reshape_buf_size<float16>('R', 'N', 'B', Ku, Nu);
  TORCH_CHECK(
      buf_size % elem_size == 0,
      "pace::aocl_dlp_reshape_weights: reorder buffer size ",
      buf_size,
      " is not a multiple of element size; would produce incorrect view");
  const int64_t buf_elems = static_cast<int64_t>(buf_size / elem_size);
  TORCH_CHECK(
      buf_elems > 0, "pace::aocl_dlp_reshape_weights invalid buffer size");

  at::Tensor output = at::empty(
      {buf_elems},
      at::TensorOptions().dtype(weight_contig.scalar_type()).device(at::kCPU));

  if (is_bf16) {
    aocl_dlp_reshape(
        reinterpret_cast<bfloat16*>(output.data_ptr<at::BFloat16>()),
        reinterpret_cast<bfloat16*>(weight_contig.data_ptr<at::BFloat16>()),
        'N',
        Ku,
        Nu,
        static_cast<int>(N),
        'R',
        'B');
  } else {
    aocl_dlp_reshape(
        reinterpret_cast<float16*>(output.data_ptr<at::Half>()),
        reinterpret_cast<float16*>(weight_contig.data_ptr<at::Half>()),
        'N',
        Ku,
        Nu,
        static_cast<int>(N),
        'R',
        'B');
  }

  if (buf_elems == K * N) {
    return output.view({K, N});
  }
  TORCH_CHECK(
      buf_elems % K == 0,
      "pace::aocl_dlp_reshape_weights: buffer element count ",
      buf_elems,
      " is not divisible by K (",
      K,
      "); would produce incorrect strided view");
  const int64_t ld = buf_elems / K;
  TORCH_CHECK(
      ld >= N, "pace::aocl_dlp_reshape_weights buffer too small for [K, N]");
  return output.as_strided({K, N}, {ld, 1});
}

} // namespace pace

namespace {

// Schema only (required for torch.compile); impl is in TORCH_LIBRARY_IMPL.
TORCH_LIBRARY_FRAGMENT(pace, m) {
  m.def(
      "aocl_dlp_linear_plain(Tensor input, Tensor weight, Tensor? bias) -> Tensor");
  m.def(
      "aocl_dlp_linear_gelu(Tensor input, Tensor weight, Tensor? bias) -> Tensor");
  m.def(
      "aocl_dlp_linear_relu(Tensor input, Tensor weight, Tensor? bias) -> Tensor");
  m.def(
      "aocl_dlp_linear_silu(Tensor input, Tensor weight, Tensor? bias) -> Tensor");
  m.def(
      "aocl_dlp_linear_mul(Tensor input1, Tensor input2, Tensor weight, Tensor? bias) -> Tensor");
  m.def("aocl_dlp_reshape_weights(Tensor weight) -> Tensor");
}

TORCH_LIBRARY_IMPL(pace, CPU, m) {
  m.impl("aocl_dlp_linear_plain", pace::aocl_dlp_linear_plain);
  m.impl("aocl_dlp_linear_gelu", pace::aocl_dlp_linear_gelu);
  m.impl("aocl_dlp_linear_relu", pace::aocl_dlp_linear_relu);
  m.impl("aocl_dlp_linear_silu", pace::aocl_dlp_linear_silu);
  m.impl("aocl_dlp_linear_mul", pace::aocl_dlp_linear_mul);
  m.impl("aocl_dlp_reshape_weights", pace::aocl_dlp_reshape_weights);
}

} // namespace
