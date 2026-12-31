/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * Native AVX512_FP16 register-blocked outer-product GEMM for linear layers.
 * See custom_linear_kernel.h for the contract.
 *
 * Design (empirically tuned on Zen6 ES, 8 cores, 2 GHz -- matches bf16):
 *   - Register block MR=8 rows x NR=64 cols. The 64-wide N panel means the A
 *     scalar broadcast is hoisted into a single vpbroadcastw reused across two
 *     register-register vfmadd231ph (full rate). A 32-wide panel would instead
 *     force a per-FMA {1to32} word-broadcast, which costs an extra FP-pipe uop
 *     on Zen and halves throughput.
 *   - Split accumulation: accumulate in fp16 registers over a Kb=128 block,
 *     then vcvtph2ps-promote into an L1-resident f32 stack tile, keeping
 *     rel-error at bf16 level (~1.5e-3) with the hot loop at full fp16 rate.
 *   - Weight pre-packed into [N/NR][K][NR] panels so each k step loads NR
 *     contiguous fp16 from B.
 ******************************************************************************/

#include <ops/kernels/avx512_fp16_utils.h>
#include <ops/kernels/avx512_half_utils.h>
#include <ops/kernels/custom_linear_kernel.h>

#ifndef __AVX512F__
#error "custom_linear_kernel_avx512.cpp requires AVX512F."
#endif

#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace pace {
namespace kernels {

namespace {

constexpr int NR = 64; // panel width (must match CUSTOM_LINEAR_NR)
constexpr int NV = NR / 32;
constexpr int MR = 8;
constexpr int PF = 8;

template <int MRT>
PACE_AVX512FP16_FN void microkernel(
    const _Float16* __restrict__ A,
    int64_t lda,
    const _Float16* __restrict__ Bpan,
    _Float16* __restrict__ C,
    int64_t ldc,
    const float* __restrict__ bias_f32,
    int64_t K,
    int64_t Kb) {
  alignas(64) float ftile[MRT][NR];
  for (int m = 0; m < MRT; ++m)
    for (int j = 0; j < NR; j += 16)
      _mm512_store_ps(&ftile[m][j], _mm512_setzero_ps());

  for (int64_t kb = 0; kb < K; kb += Kb) {
    int64_t ke = kb + Kb < K ? kb + Kb : K;
    __m512h acc[MRT][NV];
    for (int m = 0; m < MRT; ++m)
      for (int j = 0; j < NV; ++j)
        acc[m][j] = _mm512_setzero_ph();
#pragma GCC unroll 4
    for (int64_t k = kb; k < ke; ++k) {
      _mm_prefetch(
          reinterpret_cast<const char*>(Bpan + (k + PF) * NR), _MM_HINT_T0);
      __m512h b[NV];
      for (int j = 0; j < NV; ++j)
        b[j] = _mm512_loadu_ph(Bpan + k * NR + j * 32);
#pragma GCC unroll 8
      for (int m = 0; m < MRT; ++m) {
        __m512h a = _mm512_set1_ph(A[m * lda + k]);
        for (int j = 0; j < NV; ++j)
          acc[m][j] = _mm512_fmadd_ph(a, b[j], acc[m][j]);
      }
    }
    for (int m = 0; m < MRT; ++m)
      for (int j = 0; j < NV; ++j) {
        __m512i raw = _mm512_castph_si512(acc[m][j]);
        __m512 lo = _mm512_cvtph_ps(_mm512_castsi512_si256(raw));
        __m512 hi = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(raw, 1));
        int o = j * 32;
        _mm512_store_ps(
            &ftile[m][o], _mm512_add_ps(_mm512_load_ps(&ftile[m][o]), lo));
        _mm512_store_ps(
            &ftile[m][o + 16],
            _mm512_add_ps(_mm512_load_ps(&ftile[m][o + 16]), hi));
      }
  }
  for (int m = 0; m < MRT; ++m) {
    auto* c = reinterpret_cast<at::Half*>(C + m * ldc);
    for (int j = 0; j < NR; j += 16) {
      __m512 v = _mm512_load_ps(&ftile[m][j]);
      if (bias_f32)
        v = _mm512_add_ps(v, _mm512_loadu_ps(bias_f32 + j));
      impl::store_fp32_fp16(c + j, v);
    }
  }
}

// Split-K partial for one row x NR over k in [0, klen): writes the f32 partial
// sum to out[NR] (no bias, no fp16 store). Used by the small-M (decode) path so
// a single 64-wide panel can be split across multiple threads when there are
// fewer panels (N/NR) than cores -- otherwise N=4096 layers (out/down proj)
// leave half the cores idle and cannot saturate memory bandwidth at M=1.
// `A` and `Bpan` are pre-offset to k0. Same split fp16->f32 accumulation as the
// main microkernel, so numerics stay at bf16-level error.
PACE_AVX512FP16_FN void gemv_panel_partial_f32(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ Bpan,
    float* __restrict__ out,
    int64_t klen,
    int64_t Kb) {
  alignas(64) float ftile[NR];
  for (int j = 0; j < NR; j += 16)
    _mm512_store_ps(&ftile[j], _mm512_setzero_ps());
  for (int64_t kb = 0; kb < klen; kb += Kb) {
    int64_t ke = kb + Kb < klen ? kb + Kb : klen;
    __m512h acc[NV];
    for (int j = 0; j < NV; ++j)
      acc[j] = _mm512_setzero_ph();
    for (int64_t k = kb; k < ke; ++k) {
      _mm_prefetch(
          reinterpret_cast<const char*>(Bpan + (k + PF) * NR), _MM_HINT_T0);
      __m512h a = _mm512_set1_ph(A[k]);
      for (int j = 0; j < NV; ++j)
        acc[j] =
            _mm512_fmadd_ph(a, _mm512_loadu_ph(Bpan + k * NR + j * 32), acc[j]);
    }
    for (int j = 0; j < NV; ++j) {
      __m512i raw = _mm512_castph_si512(acc[j]);
      __m512 lo = _mm512_cvtph_ps(_mm512_castsi512_si256(raw));
      __m512 hi = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(raw, 1));
      int o = j * 32;
      _mm512_store_ps(&ftile[o], _mm512_add_ps(_mm512_load_ps(&ftile[o]), lo));
      _mm512_store_ps(
          &ftile[o + 16], _mm512_add_ps(_mm512_load_ps(&ftile[o + 16]), hi));
    }
  }
  for (int j = 0; j < NR; j += 16)
    _mm512_storeu_ps(&out[j], _mm512_load_ps(&ftile[j]));
}

} // namespace

bool custom_linear_supported(int64_t N, int64_t K) {
  return N % NR == 0 && K > 0 && N > 0;
}

int64_t custom_linear_packed_size(int64_t N, int64_t K) {
  return N * K;
}

PACE_AVX512FP16_FN void custom_linear_pack_weight(
    const at::Half* W_in,
    int64_t N,
    int64_t K,
    at::Half* packed_out) {
  const _Float16* W = reinterpret_cast<const _Float16*>(W_in);
  _Float16* P = reinterpret_cast<_Float16*>(packed_out);
  int64_t nP = N / NR;
#pragma omp parallel for schedule(static)
  for (int64_t p = 0; p < nP; ++p) {
    _Float16* dst = P + p * K * NR;
    for (int64_t k = 0; k < K; ++k) {
      const _Float16* wcol = W + (p * NR) * K + k;
      _Float16* d = dst + k * NR;
      for (int j = 0; j < NR; ++j)
        d[j] = wcol[j * K];
    }
  }
}

PACE_AVX512FP16_FN void custom_linear_compute(
    const at::Half* A_in,
    const at::Half* packed_W_in,
    const at::Half* bias_in,
    at::Half* C_in,
    int64_t M,
    int64_t N,
    int64_t K) {
  const _Float16* A = reinterpret_cast<const _Float16*>(A_in);
  const _Float16* P = reinterpret_cast<const _Float16*>(packed_W_in);
  _Float16* C = reinterpret_cast<_Float16*>(C_in);
  // Promote at least ~4x over a short K so small-K GEMMs (e.g. K=128) still get
  // several f32 promotions instead of one long fp16 sum. Large K keeps the
  // tuned interval (perf-critical: fewer promotions on the down projection).
  int64_t Kb = CUSTOM_LINEAR_KB;
  if (K < 4 * CUSTOM_LINEAR_KB) {
    Kb = (K + 3) / 4;
    if (Kb < 32)
      Kb = 32;
  }
  const int64_t nP = N / NR;

  std::vector<float> bias_f32;
  const float* bias_ptr = nullptr;
  if (bias_in) {
    bias_f32.resize(N);
    const _Float16* b = reinterpret_cast<const _Float16*>(bias_in);
    for (int64_t i = 0; i < N; ++i)
      bias_f32[i] = static_cast<float>(b[i]);
    bias_ptr = bias_f32.data();
  }

  const int64_t mFull = (M / MR) * MR;
  // Skip empty parallel region when M < MR (decode).
  if (mFull > 0) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int64_t p = 0; p < nP; ++p) {
      for (int64_t m0 = 0; m0 < mFull; m0 += MR) {
        int64_t n0 = p * NR;
        microkernel<MR>(
            A + m0 * K,
            K,
            P + p * K * NR,
            C + m0 * N + n0,
            N,
            bias_ptr ? bias_ptr + n0 : nullptr,
            K,
            Kb);
      }
    }
  }
  if (mFull < M) {
    const int64_t Mr = M - mFull;
    // Split-K when panels < threads (e.g. N=4096 -> 64 panels on 128 cores);
    // otherwise decode GEMV leaves half the cores idle. Wide N (gate/up)
    // already over-subscribes panels, so ksplit stays 1.
    int nthreads = omp_get_max_threads();
    int ksplit = 1;
    if (nP < nthreads) {
      ksplit = static_cast<int>((nthreads + nP - 1) / nP);
      // Amortize f32 promotion/reduction over each K-chunk.
      while (ksplit > 1 && (K / ksplit) < 2 * CUSTOM_LINEAR_KB)
        --ksplit;
    }

    if (ksplit <= 1) {
#pragma omp parallel for schedule(static)
      for (int64_t p = 0; p < nP; ++p) {
        int64_t n0 = p * NR;
        for (int64_t m = mFull; m < M; ++m)
          microkernel<1>(
              A + m * K,
              K,
              P + p * K * NR,
              C + m * N + n0,
              N,
              bias_ptr ? bias_ptr + n0 : nullptr,
              K,
              Kb);
      }
    } else {
      std::vector<float> scratch(static_cast<size_t>(ksplit) * Mr * N);
      const int64_t base_chunk = (K + ksplit - 1) / ksplit;
#pragma omp parallel for collapse(2) schedule(static)
      for (int64_t p = 0; p < nP; ++p) {
        for (int ks = 0; ks < ksplit; ++ks) {
          int64_t k0 = static_cast<int64_t>(ks) * base_chunk;
          int64_t klen =
              k0 < K ? (base_chunk < K - k0 ? base_chunk : K - k0) : 0;
          int64_t n0 = p * NR;
          for (int64_t mi = 0; mi < Mr; ++mi) {
            float* out = &scratch[(static_cast<size_t>(ks) * Mr + mi) * N + n0];
            if (klen > 0)
              gemv_panel_partial_f32(
                  A + (mFull + mi) * K + k0,
                  P + p * K * NR + k0 * NR,
                  out,
                  klen,
                  Kb);
            else
              for (int j = 0; j < NR; ++j)
                out[j] = 0.0f;
          }
        }
      }
#pragma omp parallel for schedule(static)
      for (int64_t mi = 0; mi < Mr; ++mi) {
        _Float16* c = C + (mFull + mi) * N;
        for (int64_t n = 0; n < N; n += 16) {
          __m512 v = _mm512_loadu_ps(
              &scratch[(static_cast<size_t>(0) * Mr + mi) * N + n]);
          for (int ks = 1; ks < ksplit; ++ks)
            v = _mm512_add_ps(
                v,
                _mm512_loadu_ps(
                    &scratch[(static_cast<size_t>(ks) * Mr + mi) * N + n]));
          if (bias_ptr)
            v = _mm512_add_ps(v, _mm512_loadu_ps(bias_ptr + n));
          _mm256_storeu_si256(
              (__m256i*)(c + n),
              _mm512_cvtps_ph(
                  v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
      }
    }
  }
}

// Vectorized expf (Cephes-style minimax, ~1e-6 rel error -- well inside the
// bf16-level band). Used only by the fused-MLP SiLU pass.
PACE_AVX512FP16_FN static inline __m512 exp512_ps(__m512 x) {
  x = _mm512_min_ps(x, _mm512_set1_ps(88.3762626647949f));
  x = _mm512_max_ps(x, _mm512_set1_ps(-88.3762626647949f));
  __m512 fx = _mm512_fmadd_ps(
      x, _mm512_set1_ps(1.44269504088896341f), _mm512_set1_ps(0.5f));
  fx = _mm512_floor_ps(fx);
  x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
  x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), x);
  __m512 x2 = _mm512_mul_ps(x, x);
  __m512 p = _mm512_set1_ps(1.9875691500E-4f);
  p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.3981999507E-3f));
  p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(8.3334519073E-3f));
  p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(4.1665795894E-2f));
  p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.6666665459E-1f));
  p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(5.0000001201E-1f));
  p = _mm512_fmadd_ps(p, x2, x);
  p = _mm512_add_ps(p, _mm512_set1_ps(1.0f));
  __m512i emm0 = _mm512_cvttps_epi32(fx);
  emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(127));
  emm0 = _mm512_slli_epi32(emm0, 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(emm0));
}

PACE_AVX512FP16_FN static void silu_mul_inplace(
    const at::Half* gate_in,
    at::Half* inter_io,
    int64_t n) {
  const _Float16* g16 = reinterpret_cast<const _Float16*>(gate_in);
  _Float16* u16 = reinterpret_cast<_Float16*>(inter_io);
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 zero = _mm512_setzero_ps();
  const int64_t nv = (n / 16) * 16;
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < nv; i += 16) {
    __m512 g = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(g16 + i)));
    __m512 u = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(u16 + i)));
    __m512 denom = _mm512_add_ps(one, exp512_ps(_mm512_sub_ps(zero, g)));
    __m512 r = _mm512_mul_ps(_mm512_div_ps(g, denom), u);
    _mm256_storeu_si256(
        (__m256i*)(u16 + i),
        _mm512_cvtps_ph(r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
  for (int64_t i = nv; i < n; ++i) {
    float g = static_cast<float>(g16[i]);
    float s = g / (1.0f + std::exp(-g));
    u16[i] = static_cast<_Float16>(s * static_cast<float>(u16[i]));
  }
}

void custom_fused_mlp_compute(
    const at::Half* A,
    const at::Half* gate_packed,
    const at::Half* up_packed,
    const at::Half* down_packed,
    const at::Half* gate_bias,
    const at::Half* up_bias,
    const at::Half* down_bias,
    at::Half* C,
    at::Half* gate_buf,
    at::Half* inter_buf,
    int64_t M,
    int64_t K,
    int64_t I,
    int64_t H) {
  custom_linear_compute(A, gate_packed, gate_bias, gate_buf, M, I, K);
  custom_linear_compute(A, up_packed, up_bias, inter_buf, M, I, K);
  silu_mul_inplace(gate_buf, inter_buf, M * I);
  custom_linear_compute(inter_buf, down_packed, down_bias, C, M, H, I);
}

} // namespace kernels
} // namespace pace
