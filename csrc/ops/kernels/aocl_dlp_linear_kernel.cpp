/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include "aocl_dlp_linear_kernel.h"
#include <c10/util/Exception.h>
#include <classic/aocl_fp16_convert.h>
#include <cstring>

static void check_dlp(const dlp_metadata_t& metadata, const char* api) {
  TORCH_CHECK(
      metadata.error_hndl.error_code == DLP_CLSC_SUCCESS,
      "pace::",
      api,
      ": AOCL-DLP failed with error code ",
      static_cast<int>(metadata.error_hndl.error_code));
}

static dlp_metadata_t* create_postop_metadata(
    PostOpType post_op,
    unsigned int M,
    unsigned int N,
    const void* bias,
    const void* mul_input,
    DLP_TYPE element_type) {
  if (post_op == PostOpType::NONE && bias == nullptr) {
    return nullptr;
  }

  dlp_metadata_t* metadata = (dlp_metadata_t*)malloc(sizeof(dlp_metadata_t));
  if (metadata == nullptr) {
    return nullptr;
  }

  memset(metadata, 0, sizeof(dlp_metadata_t));

  md_t seq_length = 0;
  DLP_POST_OP_TYPE* seq_vector =
      (DLP_POST_OP_TYPE*)malloc(sizeof(DLP_POST_OP_TYPE) * 2);

  if (seq_vector == nullptr) {
    free(metadata);
    return nullptr;
  }

  if (bias != nullptr) {
    dlp_post_op_bias* bias_op =
        (dlp_post_op_bias*)malloc(sizeof(dlp_post_op_bias));
    if (bias_op == nullptr) {
      free(seq_vector);
      free(metadata);
      return nullptr;
    }

    memset(bias_op, 0, sizeof(dlp_post_op_bias));
    bias_op->bias = const_cast<void*>(bias);
    bias_op->stor_type = element_type;
    bias_op->sf = nullptr;
    bias_op->bias_len = N;

    metadata->bias = bias_op;
    seq_vector[seq_length++] = BIAS;
  }

  if (post_op != PostOpType::NONE) {
    dlp_post_op_eltwise* eltwise_op =
        (dlp_post_op_eltwise*)malloc(sizeof(dlp_post_op_eltwise));
    if (eltwise_op == nullptr) {
      if (metadata->bias != nullptr)
        free(metadata->bias);
      free(seq_vector);
      free(metadata);
      return nullptr;
    }

    memset(eltwise_op, 0, sizeof(dlp_post_op_eltwise));
    eltwise_op->sf = nullptr;

    switch (post_op) {
      case PostOpType::RELU:
        eltwise_op->algo.algo_type = RELU;
        eltwise_op->algo.alpha = nullptr;
        eltwise_op->algo.beta = nullptr;
        metadata->eltwise = eltwise_op;
        seq_vector[seq_length++] = ELTWISE;
        metadata->num_eltwise = 1;
        break;

      case PostOpType::GELU:
        eltwise_op->algo.algo_type = GELU_TANH;
        eltwise_op->algo.alpha = nullptr;
        eltwise_op->algo.beta = nullptr;
        metadata->eltwise = eltwise_op;
        seq_vector[seq_length++] = ELTWISE;
        metadata->num_eltwise = 1;
        break;

      case PostOpType::SILU:
        eltwise_op->algo.algo_type = SWISH;
        eltwise_op->algo.alpha = (float*)malloc(sizeof(float));
        eltwise_op->algo.beta = (float*)malloc(sizeof(float));

        if (eltwise_op->algo.alpha == nullptr ||
            eltwise_op->algo.beta == nullptr) {
          if (eltwise_op->algo.alpha != nullptr)
            free(eltwise_op->algo.alpha);
          if (eltwise_op->algo.beta != nullptr)
            free(eltwise_op->algo.beta);
          free(eltwise_op);
          if (metadata->bias != nullptr)
            free(metadata->bias);
          free(seq_vector);
          free(metadata);
          return nullptr;
        }

        *((float*)(eltwise_op->algo.alpha)) = (float)1.0;
        *((float*)(eltwise_op->algo.beta)) = (float)1.0;
        eltwise_op->algo.stor_type = DLP_F32;
        metadata->eltwise = eltwise_op;
        seq_vector[seq_length++] = ELTWISE;
        metadata->num_eltwise = 1;
        break;

      case PostOpType::MUL:
        if (mul_input != nullptr) {
          dlp_post_op_matrix_mul* mul_op =
              (dlp_post_op_matrix_mul*)malloc(sizeof(dlp_post_op_matrix_mul));
          if (mul_op == nullptr) {
            free(eltwise_op);
            if (metadata->bias != nullptr)
              free(metadata->bias);
            free(seq_vector);
            free(metadata);
            return nullptr;
          }

          memset(mul_op, 0, sizeof(dlp_post_op_matrix_mul));
          mul_op->matrix = const_cast<void*>(mul_input);
          mul_op->ldm = N;
          mul_op->stor_type = element_type;

          mul_op->sf = (dlp_sf_t*)malloc(sizeof(dlp_sf_t));
          if (mul_op->sf == nullptr) {
            free(mul_op);
            free(eltwise_op);
            if (metadata->bias != nullptr)
              free(metadata->bias);
            free(seq_vector);
            free(metadata);
            return nullptr;
          }

          mul_op->sf->scale_factor = (float*)malloc(sizeof(float));
          if (mul_op->sf->scale_factor == nullptr) {
            free(mul_op->sf);
            free(mul_op);
            free(eltwise_op);
            if (metadata->bias != nullptr)
              free(metadata->bias);
            free(seq_vector);
            free(metadata);
            return nullptr;
          }

          mul_op->sf->scale_factor_len = 1;
          mul_op->sf->scale_factor_type = DLP_F32;
          *((float*)mul_op->sf->scale_factor) = (float)1.0;

          metadata->matrix_mul = mul_op;
          free(eltwise_op);
          seq_vector[seq_length++] = MATRIX_MUL;
        } else {
          free(eltwise_op);
        }
        break;

      default:
        free(eltwise_op);
        break;
    }
  }

  metadata->seq_length = seq_length;
  metadata->seq_vector = seq_vector;

  return metadata;
}

static void free_postop_metadata(dlp_metadata_t* metadata) {
  if (metadata != nullptr) {
    if (metadata->bias != nullptr) {
      free(metadata->bias);
    }
    if (metadata->eltwise != nullptr) {
      if (metadata->eltwise->algo.alpha != nullptr) {
        free(metadata->eltwise->algo.alpha);
      }
      if (metadata->eltwise->algo.beta != nullptr) {
        free(metadata->eltwise->algo.beta);
      }
      free(metadata->eltwise);
    }
    if (metadata->matrix_mul != nullptr) {
      if (metadata->matrix_mul->sf != nullptr) {
        if (metadata->matrix_mul->sf->scale_factor != nullptr) {
          free(metadata->matrix_mul->sf->scale_factor);
        }
        free(metadata->matrix_mul->sf);
      }
      free(metadata->matrix_mul);
    }
    if (metadata->seq_vector != nullptr) {
      free(metadata->seq_vector);
    }
    free(metadata);
  }
}

// AOCL bf16 vs fp16 differ in element type, alpha storage, and C API symbols
// (aocl_gemm_bf16bf16f32obf16 vs aocl_gemm_f16f16f16of16, plus matching
// reorder).
template <typename T>
struct AoclDlpTraits;

template <>
struct AoclDlpTraits<bfloat16> {
  static constexpr DLP_TYPE kElementType = DLP_BF16;
  static constexpr const char* kMatmulName = "aocl_dlp_matmul_bf16";
  static constexpr const char* kReshapeBufName =
      "aocl_dlp_reshape_bf16_buf_size";
  static constexpr const char* kReshapeName = "aocl_dlp_reshape_bf16";

  using Alpha = float;
  static Alpha to_alpha(float v) {
    return v;
  }

  static constexpr auto gemm = aocl_gemm_bf16bf16f32obf16;
  static constexpr auto reorder_buf_size =
      aocl_get_reorder_buf_size_bf16bf16f32of32;
  static constexpr auto reorder = aocl_reorder_bf16bf16f32of32;
};

template <>
struct AoclDlpTraits<float16> {
  static constexpr DLP_TYPE kElementType = DLP_F16;
  static constexpr const char* kMatmulName = "aocl_dlp_matmul_fp16";
  static constexpr const char* kReshapeBufName =
      "aocl_dlp_reshape_fp16_buf_size";
  static constexpr const char* kReshapeName = "aocl_dlp_reshape_fp16";

  // AOCL float16 is uint16_t bit storage; convert alpha/beta via IEEE helper.
  using Alpha = float16;
  static Alpha to_alpha(float v) {
    return f32_to_fp16(v);
  }

  static constexpr auto gemm = aocl_gemm_f16f16f16of16;
  static constexpr auto reorder_buf_size =
      aocl_get_reorder_buf_size_f16f16f16of16;
  static constexpr auto reorder = aocl_reorder_f16f16f16of16;
};

template <typename T>
void aocl_dlp_matmul(
    const T* A,
    const T* B,
    T* C,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    const T* bias,
    PostOpType post_op,
    const T* mul_input,
    const MatmulConfig* config) {
  using Traits = AoclDlpTraits<T>;
  MatmulConfig default_config;
  const MatmulConfig& cfg = config ? *config : default_config;

  md_t lda, ldb, ldc;
  if (cfg.order == 'R') {
    lda = (cfg.transa == 'N') ? K : M;
    ldb = (cfg.transb == 'N') ? N : K;
    ldc = N;
  } else {
    lda = (cfg.transa == 'N') ? M : K;
    ldb = (cfg.transb == 'N') ? K : N;
    ldc = M;
  }

  dlp_metadata_t* postop_metadata = create_postop_metadata(
      post_op, M, N, bias, mul_input, Traits::kElementType);
  dlp_metadata_t default_metadata{};
  dlp_metadata_t* gemm_metadata =
      postop_metadata != nullptr ? postop_metadata : &default_metadata;

  // Fail fast: silent nullptr metadata would skip requested bias/post-ops.
  if (bias != nullptr || post_op != PostOpType::NONE) {
    TORCH_CHECK(
        postop_metadata != nullptr,
        "pace::",
        Traits::kMatmulName,
        ": failed to allocate post-op metadata "
        "(bias or post-op was requested); would produce incorrect output.");
  }

  const typename Traits::Alpha alpha = Traits::to_alpha(cfg.alpha);
  const typename Traits::Alpha beta = Traits::to_alpha(cfg.beta);

  Traits::gemm(
      cfg.order,
      cfg.transa,
      cfg.transb,
      M,
      N,
      K,
      alpha,
      A,
      lda,
      cfg.mem_format_a,
      B,
      ldb,
      cfg.mem_format_b,
      beta,
      C,
      ldc,
      gemm_metadata);

  const auto error_code = gemm_metadata->error_hndl.error_code;
  free_postop_metadata(postop_metadata);
  TORCH_CHECK(
      error_code == DLP_CLSC_SUCCESS,
      "pace::",
      Traits::kMatmulName,
      ": AOCL-DLP GEMM failed with error code ",
      static_cast<int>(error_code));
}

template <typename T>
size_t aocl_dlp_reshape_buf_size(
    char order,
    char trans,
    char matrix_type,
    unsigned int M,
    unsigned int N) {
  using Traits = AoclDlpTraits<T>;
  dlp_metadata_t metadata{};
  msz_t reorder_buffer_size =
      Traits::reorder_buf_size(order, trans, matrix_type, M, N, &metadata);
  check_dlp(metadata, Traits::kReshapeBufName);
  return static_cast<size_t>(reorder_buffer_size);
}

template <typename T>
void aocl_dlp_reshape(
    T* output,
    T* input,
    char trans,
    unsigned int M,
    unsigned int N,
    int ld,
    char order,
    char matrix_type) {
  using Traits = AoclDlpTraits<T>;
  dlp_metadata_t metadata{};
  Traits::reorder(
      order, trans, matrix_type, input, output, M, N, ld, &metadata);
  check_dlp(metadata, Traits::kReshapeName);
}

template void aocl_dlp_matmul<bfloat16>(
    const bfloat16*,
    const bfloat16*,
    bfloat16*,
    unsigned int,
    unsigned int,
    unsigned int,
    const bfloat16*,
    PostOpType,
    const bfloat16*,
    const MatmulConfig*);
template void aocl_dlp_matmul<float16>(
    const float16*,
    const float16*,
    float16*,
    unsigned int,
    unsigned int,
    unsigned int,
    const float16*,
    PostOpType,
    const float16*,
    const MatmulConfig*);

template size_t aocl_dlp_reshape_buf_size<bfloat16>(
    char,
    char,
    char,
    unsigned int,
    unsigned int);
template size_t aocl_dlp_reshape_buf_size<float16>(
    char,
    char,
    char,
    unsigned int,
    unsigned int);

template void aocl_dlp_reshape<bfloat16>(
    bfloat16*,
    bfloat16*,
    char,
    unsigned int,
    unsigned int,
    int,
    char,
    char);
template void aocl_dlp_reshape<float16>(
    float16*,
    float16*,
    char,
    unsigned int,
    unsigned int,
    int,
    char,
    char);
