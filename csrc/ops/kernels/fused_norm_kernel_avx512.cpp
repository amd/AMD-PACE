/******************************************************************************
 * Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
 * reserved. Notified per clause 4(b) of the license.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/
/* Inspired by:
 * https://github.com/vllm-project/vllm/blob/a0c70816956298f7dd1d0cf47cfa1a169a413692/csrc/cpu/layernorm.cpp
 * Copyright 2023-2025 The vLLM Authors.
 * Licensed under the Apache License, Version 2.0 */

#include <ATen/ATen.h>
#include <immintrin.h>
#include <omp.h>
#include <ops/exp_approx.h>
#include <ops/kernels/avx512_dtype_utils.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pace {
namespace kernels {
namespace impl {

/**
 * BF16/FP16 normalization. Arithmetic stays in fp32; loads/stores go through
 * Avx512LoadStore.
 *
 *   IsRMSNorm       true  -> y = x / sqrt(mean(x^2) + eps) * w
 *                   false -> y = (x - mean) / sqrt(var + eps) * w + b
 *   IsFusedResidual true  -> x = input + residual before norm
 */
template <typename T, bool IsRMSNorm, bool IsFusedResidual>
static void norm_impl(
    T* __restrict__ out,
    T* __restrict__ res_out,
    const T* __restrict__ input,
    const T* __restrict__ residual,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    float eps,
    int64_t num_rows,
    int64_t C) {
  using LS = Avx512LoadStore<T>;
  const int64_t vec_end = C & ~15LL;
  const float inv_C = 1.0f / static_cast<float>(C);

#pragma omp parallel for schedule(static) if (num_rows > 1)
  for (int64_t i = 0; i < num_rows; ++i) {
    const T* x_row = input + i * C;
    T* o_row = out + i * C;

    static thread_local std::vector<float> scratch;
    float* fp32_buf = nullptr;
    constexpr bool store_row = IsFusedResidual || !IsRMSNorm;
    if constexpr (store_row) {
      if (static_cast<int64_t>(scratch.size()) < C)
        scratch.resize(C);
      fp32_buf = scratch.data();
    }

    const T* r_row = nullptr;
    if constexpr (IsFusedResidual) {
      r_row = residual + i * C;
    }

    __m512 var_acc = _mm512_setzero_ps();
    __m512 sum_acc = _mm512_setzero_ps();

    for (int64_t j = 0; j < vec_end; j += 16) {
      __m512 x = LS::load(x_row + j);
      if constexpr (IsFusedResidual) {
        x = _mm512_add_ps(x, LS::load(r_row + j));
      }
      if constexpr (store_row) {
        _mm512_storeu_ps(fp32_buf + j, x);
      }
      if constexpr (!IsRMSNorm) {
        sum_acc = _mm512_add_ps(sum_acc, x);
      } else {
        var_acc = _mm512_fmadd_ps(x, x, var_acc);
      }
    }

    float sum = 0.0f;
    float variance = 0.0f;
    if constexpr (!IsRMSNorm) {
      sum = _mm512_reduce_add_ps(sum_acc);
    } else {
      variance = _mm512_reduce_add_ps(var_acc);
    }

    for (int64_t j = vec_end; j < C; ++j) {
      float v = static_cast<float>(x_row[j]);
      if constexpr (IsFusedResidual) {
        v += static_cast<float>(r_row[j]);
      }
      if constexpr (store_row) {
        fp32_buf[j] = v;
      }
      if constexpr (!IsRMSNorm) {
        sum += v;
      } else {
        variance += v * v;
      }
    }

    float inv_denom, mean_val = 0.0f;
    if constexpr (IsRMSNorm) {
      inv_denom = 1.0f / std::sqrt(variance * inv_C + eps);
    } else {
      mean_val = sum * inv_C;
      __m512 mean_v = _mm512_set1_ps(mean_val);
      var_acc = _mm512_setzero_ps();
      for (int64_t j = 0; j < vec_end; j += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(fp32_buf + j), mean_v);
        var_acc = _mm512_fmadd_ps(d, d, var_acc);
      }
      variance = _mm512_reduce_add_ps(var_acc);
      for (int64_t j = vec_end; j < C; ++j) {
        float d = fp32_buf[j] - mean_val;
        variance += d * d;
      }
      inv_denom = 1.0f / std::sqrt(variance * inv_C + eps);
    }
    __m512 inv_denom_v = _mm512_set1_ps(inv_denom);

    T* ro_row = IsFusedResidual ? (res_out + i * C) : nullptr;

    if constexpr (IsRMSNorm) {
      for (int64_t j = 0; j < vec_end; j += 16) {
        __m512 val;
        if constexpr (IsFusedResidual) {
          val = _mm512_loadu_ps(fp32_buf + j);
          LS::store(ro_row + j, val);
        } else {
          val = LS::load(x_row + j);
        }
        __m512 w = LS::load(weight + j);
        LS::store(o_row + j, _mm512_mul_ps(_mm512_mul_ps(val, inv_denom_v), w));
      }
      for (int64_t j = vec_end; j < C; ++j) {
        float v = IsFusedResidual ? fp32_buf[j] : static_cast<float>(x_row[j]);
        if constexpr (IsFusedResidual) {
          ro_row[j] = T(v);
        }
        o_row[j] = T(v * inv_denom * static_cast<float>(weight[j]));
      }
    } else {
      __m512 mean_v = _mm512_set1_ps(mean_val);
      for (int64_t j = 0; j < vec_end; j += 16) {
        __m512 val = _mm512_loadu_ps(fp32_buf + j);
        if constexpr (IsFusedResidual) {
          LS::store(ro_row + j, val);
        }
        val = _mm512_sub_ps(val, mean_v);
        __m512 w = LS::load(weight + j);
        __m512 b = LS::load(bias + j);
        LS::store(
            o_row + j, _mm512_fmadd_ps(_mm512_mul_ps(val, inv_denom_v), w, b));
      }
      for (int64_t j = vec_end; j < C; ++j) {
        float v = fp32_buf[j];
        if constexpr (IsFusedResidual) {
          ro_row[j] = T(v);
        }
        v = (v - mean_val) * inv_denom * static_cast<float>(weight[j]) +
            static_cast<float>(bias[j]);
        o_row[j] = T(v);
      }
    }
  }
}

template <typename T>
static at::Tensor rmsnorm_gated_impl(
    const at::Tensor& input,
    const at::Tensor& gate,
    const at::Tensor& weight,
    double eps) {
  using LS = Avx512LoadStore<T>;
  const auto orig_shape = input.sizes();
  const int64_t D = orig_shape.back();
  const int64_t N = input.numel() / D;

  auto x = input.contiguous();
  auto g = gate.contiguous();
  auto output = at::empty({N, D}, input.options());

  const T* __restrict__ x_ptr = x.data_ptr<T>();
  const T* __restrict__ g_ptr = g.data_ptr<T>();
  const T* __restrict__ w_ptr = weight.data_ptr<T>();
  T* __restrict__ o_ptr = output.data_ptr<T>();

  const int64_t vec_end = D & ~15LL;
  const float eps_f = static_cast<float>(eps);

  EXP_APPROX_AVX512_CONSTANTS();
  const __m512 one_v = _mm512_set1_ps(1.0f);
  const __m512 zero_v = _mm512_setzero_ps();
  // The shared exp approximation only clamps its input from below, so
  // exp(-gate) overflows for gate < -88. The gate itself is clamped, not just
  // exp's argument, so SiLU stays ~0 even for huge negative gates (SiLU(-88)
  // is already -5e-37).
  constexpr float kMinSiluArg = -88.0f;
  const __m512 min_silu_arg_v = _mm512_set1_ps(kMinSiluArg);

#pragma omp parallel for schedule(static) if (N > 1)
  for (int64_t i = 0; i < N; ++i) {
    const T* xi = x_ptr + i * D;
    const T* gi = g_ptr + i * D;
    T* oi = o_ptr + i * D;

    __m512 var_acc = _mm512_setzero_ps();
    for (int64_t j = 0; j < vec_end; j += 16) {
      __m512 v = LS::load(xi + j);
      var_acc = _mm512_fmadd_ps(v, v, var_acc);
    }
    float variance = _mm512_reduce_add_ps(var_acc);
    for (int64_t j = vec_end; j < D; ++j) {
      float v = static_cast<float>(xi[j]);
      variance += v * v;
    }

    float inv_rms = 1.0f / std::sqrt(variance / static_cast<float>(D) + eps_f);
    __m512 inv_rms_v = _mm512_set1_ps(inv_rms);

    for (int64_t j = 0; j < vec_end; j += 16) {
      __m512 xv = LS::load(xi + j);
      __m512 wv = LS::load(w_ptr + j);
      __m512 gv = LS::load(gi + j);

      __m512 normed = _mm512_mul_ps(_mm512_mul_ps(xv, inv_rms_v), wv);

      // MAXPS keeps NaN when the NaN operand is second.
      const __m512 gc = _mm512_max_ps(min_silu_arg_v, gv);
      __m512 exp_neg_g;
      EXP_APPROX_AVX512(_mm512_sub_ps(zero_v, gc), exp_neg_g);
      __m512 silu_v = _mm512_div_ps(gc, _mm512_add_ps(one_v, exp_neg_g));

      LS::store(oi + j, _mm512_mul_ps(normed, silu_v));
    }

    for (int64_t j = vec_end; j < D; ++j) {
      float xv = static_cast<float>(xi[j]);
      float wv = static_cast<float>(w_ptr[j]);
      float gv = static_cast<float>(gi[j]);
      float normed = xv * inv_rms * wv;
      const float gc = std::max(gv, kMinSiluArg);
      float exp_neg_g;
      EXP_APPROX_SCALAR(-gc, exp_neg_g);
      oi[j] = T(normed * gc / (1.0f + exp_neg_g));
    }
  }

  return output.reshape(orig_shape);
}

} // namespace impl

namespace {

template <bool IsRMSNorm, bool IsFusedResidual>
inline void norm_dispatch(
    at::ScalarType dtype,
    void* out,
    void* res_out,
    const void* input,
    const void* residual,
    const void* weight,
    const void* bias,
    float eps,
    int64_t num_rows,
    int64_t C) {
  if (dtype == at::kBFloat16) {
    impl::norm_impl<at::BFloat16, IsRMSNorm, IsFusedResidual>(
        reinterpret_cast<at::BFloat16*>(out),
        reinterpret_cast<at::BFloat16*>(res_out),
        reinterpret_cast<const at::BFloat16*>(input),
        reinterpret_cast<const at::BFloat16*>(residual),
        reinterpret_cast<const at::BFloat16*>(weight),
        reinterpret_cast<const at::BFloat16*>(bias),
        eps,
        num_rows,
        C);
  } else if (dtype == at::kHalf) {
    impl::norm_impl<at::Half, IsRMSNorm, IsFusedResidual>(
        reinterpret_cast<at::Half*>(out),
        reinterpret_cast<at::Half*>(res_out),
        reinterpret_cast<const at::Half*>(input),
        reinterpret_cast<const at::Half*>(residual),
        reinterpret_cast<const at::Half*>(weight),
        reinterpret_cast<const at::Half*>(bias),
        eps,
        num_rows,
        C);
  } else {
    TORCH_CHECK(false, "norm: unsupported dtype ", dtype);
  }
}

} // namespace

at::Tensor rmsnorm(const at::Tensor& x, const at::Tensor& weight, double eps) {
  const auto orig_shape = x.sizes();
  const int64_t C = orig_shape.back();
  const int64_t num_rows = x.numel() / C;
  auto x_contig = x.contiguous();
  auto out = at::empty({num_rows, C}, x.options());
  norm_dispatch</*RMS=*/true, /*Fused=*/false>(
      x.scalar_type(),
      out.data_ptr(),
      nullptr,
      x_contig.data_ptr(),
      nullptr,
      weight.data_ptr(),
      nullptr,
      static_cast<float>(eps),
      num_rows,
      C);
  return out.reshape(orig_shape);
}

at::Tensor rmsnorm_gated(
    const at::Tensor& input,
    const at::Tensor& gate,
    const at::Tensor& weight,
    double eps) {
  if (input.scalar_type() == at::kBFloat16) {
    return impl::rmsnorm_gated_impl<at::BFloat16>(input, gate, weight, eps);
  }
  if (input.scalar_type() == at::kHalf) {
    return impl::rmsnorm_gated_impl<at::Half>(input, gate, weight, eps);
  }
  TORCH_CHECK(false, "rmsnorm_gated: unsupported dtype ", input.scalar_type());
}

std::tuple<at::Tensor, at::Tensor> fused_add_rmsnorm(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double eps) {
  const auto orig_shape = x.sizes();
  const int64_t C = orig_shape.back();
  const int64_t num_rows = x.numel() / C;
  auto x_contig = x.contiguous();
  auto res_contig = residual.contiguous();
  auto out = at::empty({num_rows, C}, x.options());
  auto res_out = at::empty({num_rows, C}, x.options());
  norm_dispatch</*RMS=*/true, /*Fused=*/true>(
      x.scalar_type(),
      out.data_ptr(),
      res_out.data_ptr(),
      x_contig.data_ptr(),
      res_contig.data_ptr(),
      weight.data_ptr(),
      nullptr,
      static_cast<float>(eps),
      num_rows,
      C);
  return {out.reshape(orig_shape), res_out.reshape(orig_shape)};
}

at::Tensor layernorm(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& bias,
    double eps) {
  const auto orig_shape = x.sizes();
  const int64_t C = orig_shape.back();
  const int64_t num_rows = x.numel() / C;
  auto x_contig = x.contiguous();
  auto out = at::empty({num_rows, C}, x.options());
  norm_dispatch</*RMS=*/false, /*Fused=*/false>(
      x.scalar_type(),
      out.data_ptr(),
      nullptr,
      x_contig.data_ptr(),
      nullptr,
      weight.data_ptr(),
      bias.data_ptr(),
      static_cast<float>(eps),
      num_rows,
      C);
  return out.reshape(orig_shape);
}

std::tuple<at::Tensor, at::Tensor> fused_add_layernorm(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const at::Tensor& bias,
    double eps) {
  const auto orig_shape = x.sizes();
  const int64_t C = orig_shape.back();
  const int64_t num_rows = x.numel() / C;
  auto x_contig = x.contiguous();
  auto res_contig = residual.contiguous();
  auto out = at::empty({num_rows, C}, x.options());
  auto res_out = at::empty({num_rows, C}, x.options());
  norm_dispatch</*RMS=*/false, /*Fused=*/true>(
      x.scalar_type(),
      out.data_ptr(),
      res_out.data_ptr(),
      x_contig.data_ptr(),
      res_contig.data_ptr(),
      weight.data_ptr(),
      bias.data_ptr(),
      static_cast<float>(eps),
      num_rows,
      C);
  return {out.reshape(orig_shape), res_out.reshape(orig_shape)};
}

} // namespace kernels
} // namespace pace
