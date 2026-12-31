/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * BMC BRGeMM tiled prefill kernel (bf16/fp16).
 *
 * Adapted from slab prefill for BMC cache layout:
 *   - Separate K and V tensors (head-major contiguous)
 *   - Flexible Q/O strides (q_head_stride, q_token_stride)
 *   - No sliding window or attention sinks
 *
 * Reuses:
 *   - attn_dispatch.h: dtype-dispatched SIMD dot product, weighted accumulation
 *   - exp_approx.h: fast exp approximation macros
 *   - oneDNN BRGeMM ukernels for QK^T and S@V (bf16/fp16)
 ******************************************************************************/

#include <ops/attention/bmc/bmc_prefill_kernels.h>
#include <ops/attention/slab/attn_dispatch.h>
#include <ops/exp_approx.h>
#include <ops/onednn_utils.h>
#include <cstring>
#include <limits>

#ifndef __AVX512F__
#error "bmc_prefill_avx512.cpp requires AVX512F."
#endif

#include <immintrin.h>
#include "oneapi/dnnl/dnnl_ukernel.hpp"

namespace pace {
namespace kernels {

using namespace dnnl;
using namespace dnnl::ukernel;

namespace {

template <typename scalar_t>
struct BrgemmCache {
  using dim = dnnl::memory::dim;

  int64_t tile_q = 0, tokens = 0, head_dim = 0;
  int64_t n_sub = 0, sub_n = 0;
  int64_t n_hd_sub = 0, hd_sub = 0, hd_padded = 0;
  int64_t n_rep_alloc = 0;

  dnnl::ukernel::brgemm brg_qkt;
  dnnl::ukernel::brgemm brg_sv;
  dnnl::ukernel::transform pack_k;
  dnnl::ukernel::transform pack_v;
  bool need_b_pack = true;
  bool v_in_place = false; // plain B, no head_dim tail: read V from source

  std::vector<uint8_t> scratchpad;
  std::vector<uint8_t> k_packed;
  std::vector<uint8_t> v_packed;
  std::vector<std::pair<dim, dim>> unit_offset;
  std::vector<std::pair<dim, dim>> sv_offsets;

  std::vector<uint8_t> rep_mem;
  float* out_fp32[BMC_MAX_REP];
  float* rmax_arr[BMC_MAX_REP];
  float* rsum_arr[BMC_MAX_REP];
  scalar_t* q_tile_buf[BMC_MAX_REP];
  scalar_t* weights_buf[BMC_MAX_REP];

  float* scores_fp32 = nullptr;
  scalar_t* k_padded = nullptr;
  scalar_t* v_padded = nullptr;

  bool valid = false;
};

template <typename scalar_t>
void init_brgemm_cache(
    BrgemmCache<scalar_t>& c,
    int64_t tile_q,
    int64_t tokens,
    int64_t head_dim,
    int64_t n_rep) {
  if (c.valid && c.tile_q == tile_q && c.tokens == tokens &&
      c.head_dim == head_dim && n_rep <= c.n_rep_alloc)
    return;

  const auto dt = dtype_to_onednn<scalar_t>();
  const auto acc_dt = memory::data_type::f32;
  c.need_b_pack = (brgemm::get_B_pack_type(dt, dt) == pack_type::pack32);

  int64_t n_sub = (tokens + BMC_N_MAX - 1) / BMC_N_MAX;
  int64_t sub_n = (tokens + n_sub - 1) / n_sub;
  sub_n = ((sub_n + 15) / 16) * 16;
  if (sub_n > BMC_N_MAX)
    sub_n = BMC_N_MAX;
  n_sub = (tokens + sub_n - 1) / sub_n;

  c.brg_qkt = brgemm(
      tile_q, sub_n, head_dim, 1, head_dim, sub_n, tokens, dt, dt, acc_dt);
  c.brg_qkt.set_add_C(false);
  c.brg_qkt.finalize();
  c.brg_qkt.generate();

  int64_t n_hd_sub = (head_dim + BMC_N_MAX - 1) / BMC_N_MAX;
  int64_t hd_sub = (head_dim + n_hd_sub - 1) / n_hd_sub;
  hd_sub = ((hd_sub + 15) / 16) * 16;
  if (hd_sub > BMC_N_MAX)
    hd_sub = BMC_N_MAX;
  n_hd_sub = (head_dim + hd_sub - 1) / hd_sub;
  int64_t hd_padded = n_hd_sub * hd_sub;

  // A partial last head_dim chunk would read past the end of V in place.
  c.v_in_place = !c.need_b_pack && hd_padded == head_dim;
  const int64_t ldb_sv = c.v_in_place ? head_dim : hd_sub;
  c.brg_sv = brgemm(
      tile_q, hd_sub, sub_n, n_sub, tokens, ldb_sv, hd_padded, dt, dt, acc_dt);
  c.brg_sv.set_add_C(true);
  c.brg_sv.finalize();
  c.brg_sv.generate();

  if (c.need_b_pack) {
    c.pack_k =
        transform(head_dim, sub_n, pack_type::trans, head_dim, sub_n, dt, dt);
    c.pack_k.generate();
    c.pack_v =
        transform(sub_n, hd_sub, pack_type::no_trans, head_dim, hd_sub, dt, dt);
    c.pack_v.generate();
  }

  size_t sz =
      std::max(c.brg_qkt.get_scratchpad_size(), c.brg_sv.get_scratchpad_size());
  c.scratchpad.resize(sz + 64);
  c.k_packed.resize(n_sub * head_dim * sub_n * sizeof(scalar_t) + 64);
  c.v_packed.resize(n_sub * sub_n * hd_sub * sizeof(scalar_t) + 64);
  c.unit_offset = {{0, 0}};

  int64_t v_sub_bytes = sub_n * ldb_sv * sizeof(scalar_t);
  c.sv_offsets.resize(n_sub);
  for (int64_t s = 0; s < n_sub; ++s) {
    c.sv_offsets[s] = {
        static_cast<memory::dim>(
            s * sub_n * static_cast<int64_t>(sizeof(scalar_t))),
        static_cast<memory::dim>(s * v_sub_bytes)};
  }

  const size_t al = 64;
  auto align = [al](size_t x) { return (x + al - 1) & ~(al - 1); };

  size_t per_rep = align(tile_q * hd_padded * sizeof(float)) +
      align(tile_q * sizeof(float)) + align(tile_q * sizeof(float)) +
      align(tile_q * head_dim * sizeof(scalar_t)) +
      align(tile_q * tokens * sizeof(scalar_t));

  size_t shared = align(tile_q * tokens * sizeof(float)) +
      align(tokens * head_dim * sizeof(scalar_t)) +
      align(tokens * head_dim * sizeof(scalar_t));

  c.rep_mem.resize(n_rep * per_rep + shared);
  uint8_t* base = c.rep_mem.data();
  for (int64_t r = 0; r < n_rep; ++r) {
    uint8_t* rb = base + r * per_rep;
    size_t off = 0;
    c.out_fp32[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * hd_padded * sizeof(float));
    c.rmax_arr[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * sizeof(float));
    c.rsum_arr[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * sizeof(float));
    c.q_tile_buf[r] = reinterpret_cast<scalar_t*>(rb + off);
    off += align(tile_q * head_dim * sizeof(scalar_t));
    c.weights_buf[r] = reinterpret_cast<scalar_t*>(rb + off);
  }

  uint8_t* sb = base + n_rep * per_rep;
  size_t off = 0;
  c.scores_fp32 = reinterpret_cast<float*>(sb + off);
  off += align(tile_q * tokens * sizeof(float));
  c.k_padded = reinterpret_cast<scalar_t*>(sb + off);
  off += align(tokens * head_dim * sizeof(scalar_t));
  c.v_padded = reinterpret_cast<scalar_t*>(sb + off);

  c.n_sub = n_sub;
  c.sub_n = sub_n;
  c.n_hd_sub = n_hd_sub;
  c.hd_sub = hd_sub;
  c.hd_padded = hd_padded;
  c.n_rep_alloc = n_rep;
  c.tile_q = tile_q;
  c.tokens = tokens;
  c.head_dim = head_dim;
  c.valid = true;
}

template <typename scalar_t>
BrgemmCache<scalar_t>& get_tl_cache() {
  static thread_local BrgemmCache<scalar_t> cache;
  return cache;
}

} // anonymous namespace

template <typename scalar_t>
void bmc_prefill_tile(
    const BmcKernelCtx<scalar_t>& ctx,
    int64_t kv_len,
    int64_t q_len,
    int64_t q_offset,
    const std::vector<int64_t>& block_indices,
    int64_t kv_h,
    int64_t qt) {
  auto& c = get_tl_cache<scalar_t>();
  const int64_t aq = std::min(q_len, kv_len);
  const int64_t qs = qt * BMC_Q_TILE;
  if (qs >= aq)
    return;
  const int64_t qe = std::min(qs + BMC_Q_TILE, aq);
  const int64_t tile_q = qe - qs;
  const int64_t padded_tile_q = BMC_Q_TILE;
  const int64_t n_blks = (kv_len + ctx.blk_size - 1) / ctx.blk_size;
  const int64_t n_rep = ctx.n_rep;
  const int64_t head_dim = ctx.head_dim;
  const int64_t blk_size = ctx.blk_size;

  init_brgemm_cache<scalar_t>(c, padded_tile_q, blk_size, head_dim, n_rep);
  c.brg_qkt.set_hw_context();

  for (int64_t r = 0; r < n_rep; ++r) {
    std::fill(c.out_fp32[r], c.out_fp32[r] + padded_tile_q * c.hd_padded, 0.0f);
    std::fill(
        c.rmax_arr[r],
        c.rmax_arr[r] + padded_tile_q,
        -std::numeric_limits<float>::infinity());
    std::fill(c.rsum_arr[r], c.rsum_arr[r] + padded_tile_q, 0.0f);
  }

  const int64_t q_base_offset = q_offset + qs;
  const __m512 vscale = _mm512_set1_ps(ctx.scale_f);
  const int64_t hd_vec = head_dim & ~15;
  for (int64_t r = 0; r < n_rep; ++r) {
    const int64_t qh = kv_h * n_rep + r;
    for (int64_t qi = 0; qi < tile_q; ++qi) {
      const scalar_t* src = ctx.q_ptr + qh * ctx.q_head_stride +
          (q_base_offset + qi) * ctx.q_token_stride;
      scalar_t* dst = c.q_tile_buf[r] + qi * head_dim;
      int64_t d = 0;
      for (; d < hd_vec; d += 16) {
        attn::scale_load_store_16(dst + d, src + d, vscale);
      }
      for (; d < head_dim; ++d)
        dst[d] =
            attn::to_scalar<scalar_t>(static_cast<float>(src[d]) * ctx.scale_f);
    }
    if (tile_q < padded_tile_q)
      std::memset(
          c.q_tile_buf[r] + tile_q * head_dim,
          0,
          (padded_tile_q - tile_q) * head_dim * sizeof(scalar_t));
  }

  const int64_t min_q_pos = qs + (kv_len - aq);
  const int64_t max_q_pos = (qs + tile_q - 1) + (kv_len - aq);

  for (int64_t bi = 0; bi < n_blks; ++bi) {
    const int64_t pool_blk = block_indices[bi];
    const int64_t kv_start = bi * blk_size;
    const int64_t tokens = std::min(blk_size, kv_len - kv_start);

    if (kv_start > max_q_pos)
      break;
    const bool fully_unmasked =
        (kv_start + tokens - 1 <= min_q_pos) && (tokens == blk_size);

    const scalar_t* k_blk =
        ctx.k_ptr + kv_h * ctx.kv_head_stride + pool_blk * blk_size * head_dim;
    const scalar_t* k_src = k_blk;
    if (tokens < blk_size) {
      std::memcpy(c.k_padded, k_blk, tokens * head_dim * sizeof(scalar_t));
      std::memset(
          c.k_padded + tokens * head_dim,
          0,
          (blk_size - tokens) * head_dim * sizeof(scalar_t));
      k_src = c.k_padded;
    }

    const int64_t k_sub_sz = head_dim * c.sub_n * sizeof(scalar_t);
    for (int64_t s = 0; s < c.n_sub; ++s) {
      auto* dst = reinterpret_cast<scalar_t*>(c.k_packed.data() + s * k_sub_sz);
      const scalar_t* src = k_src + s * c.sub_n * head_dim;
      if (c.need_b_pack) {
        c.pack_k.execute(src, dst);
      } else {
        for (int64_t d = 0; d < head_dim; ++d)
          for (int64_t t = 0; t < c.sub_n; ++t)
            dst[d * c.sub_n + t] = src[t * head_dim + d];
      }
    }

    for (int64_t r = 0; r < n_rep; ++r) {
      float* scores = c.scores_fp32;
      scalar_t* wbuf = c.weights_buf[r];

      for (int64_t s = 0; s < c.n_sub; ++s)
        c.brg_qkt.execute(
            c.q_tile_buf[r],
            c.k_packed.data() + s * k_sub_sz,
            c.unit_offset,
            scores + s * c.sub_n,
            c.scratchpad.data());

      {
        const float neginf = -std::numeric_limits<float>::infinity();
        if (!fully_unmasked) {
          for (int64_t qi = 0; qi < tile_q; ++qi) {
            const int64_t q_pos = (qs + qi) + (kv_len - aq);
            float* srow = scores + qi * blk_size;
            for (int64_t t = 0; t < blk_size; ++t) {
              const int64_t kv_pos = kv_start + t;
              if (!(kv_pos <= q_pos && t < tokens))
                srow[t] = neginf;
            }
          }
        }
      }

      for (int64_t qi = 0; qi < tile_q; ++qi) {
        const float* srow = scores + qi * blk_size;

        __m512 vbmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        int64_t mt = 0;
        for (; mt + 16 <= tokens; mt += 16)
          vbmax = _mm512_max_ps(vbmax, _mm512_loadu_ps(srow + mt));
        float bmax = _mm512_reduce_max_ps(vbmax);
        for (; mt < tokens; ++mt)
          bmax = std::max(bmax, srow[mt]);

        if (bmax == -std::numeric_limits<float>::infinity()) {
          std::memset(wbuf + qi * blk_size, 0, blk_size * sizeof(scalar_t));
          continue;
        }

        float nmax = std::max(c.rmax_arr[r][qi], bmax);
        if (nmax > c.rmax_arr[r][qi]) {
          float corr;
          EXP_APPROX_SCALAR(c.rmax_arr[r][qi] - nmax, corr);
          c.rsum_arr[r][qi] *= corr;
          float* orow = c.out_fp32[r] + qi * c.hd_padded;
          const __m512 vcorr = _mm512_set1_ps(corr);
          int64_t cd = 0;
          for (; cd + 16 <= head_dim; cd += 16)
            _mm512_storeu_ps(
                orow + cd, _mm512_mul_ps(_mm512_loadu_ps(orow + cd), vcorr));
          for (; cd < head_dim; ++cd)
            orow[cd] *= corr;
        }

        const __m512 vnmax = _mm512_set1_ps(-nmax);
        __m512 vsum = _mm512_setzero_ps();
        int64_t t = 0;
        {
          EXP_APPROX_AVX512_CONSTANTS();
          for (; t + 16 <= tokens; t += 16) {
            __m512 s16 = _mm512_loadu_ps(srow + t);
            __m512 e16;
            EXP_APPROX_AVX512(_mm512_add_ps(s16, vnmax), e16);
            vsum = _mm512_add_ps(vsum, e16);
            attn::store16_from_fp32(wbuf + qi * blk_size + t, e16);
          }
        }
        float rsum_local = _mm512_reduce_add_ps(vsum);
        for (; t < tokens; ++t) {
          float w;
          EXP_APPROX_SCALAR(srow[t] - nmax, w);
          rsum_local += w;
          wbuf[qi * blk_size + t] = attn::to_scalar<scalar_t>(w);
        }
        c.rsum_arr[r][qi] += rsum_local;
        if (tokens < blk_size)
          std::memset(
              wbuf + qi * blk_size + tokens,
              0,
              (blk_size - tokens) * sizeof(scalar_t));
        c.rmax_arr[r][qi] = nmax;
      }
    }

    const scalar_t* v_blk =
        ctx.v_ptr + kv_h * ctx.kv_head_stride + pool_blk * blk_size * head_dim;
    const scalar_t* v_src = v_blk;
    if (tokens < blk_size) {
      std::memcpy(c.v_padded, v_blk, tokens * head_dim * sizeof(scalar_t));
      std::memset(
          c.v_padded + tokens * head_dim,
          0,
          (blk_size - tokens) * head_dim * sizeof(scalar_t));
      v_src = c.v_padded;
    }

    const int64_t v_sub_sz = c.sub_n * c.hd_sub * sizeof(scalar_t);
    const bool hd_needs_pad = (c.n_hd_sub * c.hd_sub > head_dim);
    for (int64_t hs = 0; hs < c.n_hd_sub; ++hs) {
      if (c.v_in_place) {
        for (int64_t r = 0; r < n_rep; ++r)
          c.brg_sv.execute(
              c.weights_buf[r],
              v_src + hs * c.hd_sub,
              c.sv_offsets,
              c.out_fp32[r] + hs * c.hd_sub,
              c.scratchpad.data());
        continue;
      }
      const bool last_hd = hd_needs_pad && (hs == c.n_hd_sub - 1);
      for (int64_t s = 0; s < c.n_sub; ++s) {
        const scalar_t* vs = v_src + s * c.sub_n * head_dim + hs * c.hd_sub;
        if (last_hd) {
          const int64_t valid_hd = head_dim - hs * c.hd_sub;
          scalar_t* vpad = c.v_padded;
          for (int64_t t = 0; t < c.sub_n; ++t) {
            std::memcpy(
                vpad + t * head_dim,
                vs + t * head_dim,
                valid_hd * sizeof(scalar_t));
            std::memset(
                vpad + t * head_dim + valid_hd,
                0,
                (c.hd_sub - valid_hd) * sizeof(scalar_t));
          }
          vs = vpad;
        }
        auto* dst =
            reinterpret_cast<scalar_t*>(c.v_packed.data() + s * v_sub_sz);
        if (c.need_b_pack) {
          c.pack_v.execute(vs, dst);
        } else {
          for (int64_t t = 0; t < c.sub_n; ++t)
            std::memcpy(
                dst + t * c.hd_sub,
                vs + t * head_dim,
                c.hd_sub * sizeof(scalar_t));
        }
      }
      for (int64_t r = 0; r < n_rep; ++r)
        c.brg_sv.execute(
            c.weights_buf[r],
            c.v_packed.data(),
            c.sv_offsets,
            c.out_fp32[r] + hs * c.hd_sub,
            c.scratchpad.data());
    }
  }

  brgemm::release_hw_context();

  for (int64_t r = 0; r < n_rep; ++r) {
    const int64_t qh = kv_h * n_rep + r;
    for (int64_t qi = 0; qi < tile_q; ++qi) {
      scalar_t* out = ctx.o_ptr + qh * ctx.q_head_stride +
          (q_base_offset + qi) * ctx.q_token_stride;
      const float* src = c.out_fp32[r] + qi * c.hd_padded;
      if (c.rsum_arr[r][qi] > 0.0f) {
        const __m512 vinv = _mm512_set1_ps(1.0f / c.rsum_arr[r][qi]);
        int64_t d = 0;
        for (; d + 16 <= head_dim; d += 16) {
          __m512 v = _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv);
          attn::store16_from_fp32(out + d, v);
        }
        const float inv = 1.0f / c.rsum_arr[r][qi];
        for (; d < head_dim; ++d)
          out[d] = attn::to_scalar<scalar_t>(src[d] * inv);
      }
    }
  }
}

template void bmc_prefill_tile<at::BFloat16>(
    const BmcKernelCtx<at::BFloat16>&,
    int64_t,
    int64_t,
    int64_t,
    const std::vector<int64_t>&,
    int64_t,
    int64_t);
template void bmc_prefill_tile<at::Half>(
    const BmcKernelCtx<at::Half>&,
    int64_t,
    int64_t,
    int64_t,
    const std::vector<int64_t>&,
    int64_t,
    int64_t);

} // namespace kernels
} // namespace pace
