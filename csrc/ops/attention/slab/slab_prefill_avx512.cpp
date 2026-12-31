/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * SLAB BRGeMM tiled prefill kernel.
 *
 * - oneDNN BRGeMM ukernels for QK^T and S@V (bf16/fp16)
 * - Per-block K/V packed once via oneDNN transform, reused across n_rep heads
 * - Online softmax (block-by-block) with FP32 accumulation
 ******************************************************************************/

#include <ops/attention/slab/attn_dispatch.h>
#include <ops/attention/slab/slab_kernels.h>
#include <ops/exp_approx.h>
#include <ops/onednn_utils.h>
#include <cstring>
#include <limits>

#ifndef __AVX512F__
#error "slab_prefill_avx512.cpp requires AVX512F."
#endif

#include <immintrin.h>
#include "oneapi/dnnl/dnnl_ukernel.hpp"

namespace pace {
namespace kernels {

using namespace dnnl;
using namespace dnnl::ukernel;

namespace {

struct BrgemmKey {
  int64_t tile_q = 0, tokens = 0, head_dim = 0;

  bool operator==(const BrgemmKey& o) const {
    return tile_q == o.tile_q && tokens == o.tokens && head_dim == o.head_dim;
  }
};

// Cached per geometry because generate() is JIT codegen. Scratch memory is
// deliberately kept out of here so extra slots stay cheap.
struct BrgemmKernels {
  using dim = dnnl::memory::dim;

  BrgemmKey key;
  int64_t n_sub = 0, sub_n = 0; // token sub-blocking (K packing)
  int64_t n_hd_sub = 0, hd_sub = 0, hd_padded = 0; // head_dim sub-blocking

  dnnl::ukernel::brgemm brg_qkt;
  dnnl::ukernel::brgemm brg_sv;
  dnnl::ukernel::transform pack_k;
  dnnl::ukernel::transform pack_v;
  bool need_b_pack = true;
  bool v_in_place = false; // plain B, no head_dim tail: read V from source

  std::vector<std::pair<dim, dim>> unit_offset;
  std::vector<std::pair<dim, dim>> sv_offsets;

  bool valid = false;
  uint64_t last_used = 0;
};

// Shared across geometries, grown to the high-water mark and laid out for one
// geometry at a time (layout_key).
template <typename scalar_t>
struct BrgemmBuffers {
  std::vector<uint8_t> scratchpad;
  std::vector<uint8_t> k_packed;
  std::vector<uint8_t> v_packed;

  std::vector<uint8_t> rep_mem;
  float* out_fp32[SLAB_MAX_REP];
  float* rmax_arr[SLAB_MAX_REP];
  float* rsum_arr[SLAB_MAX_REP];
  scalar_t* q_tile_buf[SLAB_MAX_REP];
  scalar_t* weights[SLAB_MAX_REP];

  // Shared across reps (reused sequentially per block, NOT thread-safe).
  // Do not parallelize the rep loop without giving each rep its own buffer.
  float* scores_fp32 = nullptr;
  scalar_t* k_padded = nullptr;
  scalar_t* v_padded = nullptr;

  BrgemmKey layout_key;
  int64_t n_rep_layout = 0;
  bool valid = false;
};

// Two cover the sliding/global head_dim mix; the rest is headroom.
constexpr int SLAB_BRGEMM_SLOTS = 4;

template <typename scalar_t>
struct ThreadCache {
  BrgemmKernels kernels[SLAB_BRGEMM_SLOTS];
  BrgemmBuffers<scalar_t> buffers;
  uint64_t use_tick = 0;
};

template <typename scalar_t>
ThreadCache<scalar_t>& thread_cache() {
  static thread_local ThreadCache<scalar_t> cache;
  return cache;
}

template <typename scalar_t>
void generate_kernels(BrgemmKernels& c, const BrgemmKey& key) {
  const int64_t tile_q = key.tile_q;
  const int64_t tokens = key.tokens;
  const int64_t head_dim = key.head_dim;

  auto dt = dtype_to_onednn<scalar_t>();
  auto acc_dt = memory::data_type::f32;
  c.need_b_pack = (brgemm::get_B_pack_type(dt, dt) == pack_type::pack32);

  int64_t n_sub = (tokens + SLAB_N_MAX - 1) / SLAB_N_MAX;
  int64_t sub_n = (tokens + n_sub - 1) / n_sub;
  sub_n = ((sub_n + 15) / 16) * 16;
  if (sub_n > SLAB_N_MAX)
    sub_n = SLAB_N_MAX;
  n_sub = (tokens + sub_n - 1) / sub_n;

  c.brg_qkt = brgemm(
      tile_q, sub_n, head_dim, 1, head_dim, sub_n, tokens, dt, dt, acc_dt);
  c.brg_qkt.set_add_C(false);
  c.brg_qkt.finalize();
  c.brg_qkt.generate();

  // Head_dim sub-blocking for V packing (transform out_ld must be <= 64)
  int64_t n_hd_sub = (head_dim + SLAB_N_MAX - 1) / SLAB_N_MAX;
  int64_t hd_sub = (head_dim + n_hd_sub - 1) / n_hd_sub;
  hd_sub = ((hd_sub + 15) / 16) * 16;
  if (hd_sub > SLAB_N_MAX)
    hd_sub = SLAB_N_MAX;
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

  c.unit_offset = {{0, 0}};

  int64_t v_sub_bytes = sub_n * ldb_sv * sizeof(scalar_t);
  c.sv_offsets.resize(n_sub);
  for (int64_t s = 0; s < n_sub; ++s) {
    c.sv_offsets[s] = {
        static_cast<memory::dim>(
            s * sub_n * static_cast<int64_t>(sizeof(scalar_t))),
        static_cast<memory::dim>(s * v_sub_bytes)};
  }

  c.n_sub = n_sub;
  c.sub_n = sub_n;
  c.n_hd_sub = n_hd_sub;
  c.hd_sub = hd_sub;
  c.hd_padded = hd_padded;
  c.key = key;
  c.valid = true;
}

template <typename scalar_t>
BrgemmKernels& acquire_kernels(
    ThreadCache<scalar_t>& tls,
    const BrgemmKey& key) {
  auto& tl_kernels = tls.kernels;
  auto& tl_use_tick = tls.use_tick;
  for (auto& c : tl_kernels) {
    if (c.valid && c.key == key) {
      c.last_used = ++tl_use_tick;
      return c;
    }
  }

  BrgemmKernels* victim = &tl_kernels[0];
  for (auto& c : tl_kernels) {
    if (!c.valid) {
      victim = &c;
      break;
    }
    if (c.last_used < victim->last_used)
      victim = &c;
  }

  generate_kernels<scalar_t>(*victim, key);
  victim->last_used = ++tl_use_tick;
  return *victim;
}

template <typename scalar_t>
void ensure_buffers(
    BrgemmBuffers<scalar_t>& b,
    const BrgemmKernels& k,
    int64_t n_rep) {
  TORCH_CHECK(
      n_rep > 0 && n_rep <= SLAB_MAX_REP,
      "slab prefill: n_rep=",
      n_rep,
      " must be in [1, SLAB_MAX_REP=",
      SLAB_MAX_REP,
      "]");

  const int64_t tile_q = k.key.tile_q;
  const int64_t tokens = k.key.tokens;
  const int64_t head_dim = k.key.head_dim;

  const bool same_geometry = b.valid && b.layout_key == k.key;
  if (same_geometry && n_rep <= b.n_rep_layout)
    return;

  // Widest layout seen, so a smaller n_rep does not relocate the per-rep
  // regions.
  const int64_t n_rep_layout =
      same_geometry ? std::max(n_rep, b.n_rep_layout) : n_rep;

  size_t sz =
      std::max(k.brg_qkt.get_scratchpad_size(), k.brg_sv.get_scratchpad_size());
  if (b.scratchpad.size() < sz + 64)
    b.scratchpad.resize(sz + 64);

  size_t k_need = k.n_sub * head_dim * k.sub_n * sizeof(scalar_t) + 64;
  if (b.k_packed.size() < k_need)
    b.k_packed.resize(k_need);

  size_t v_need = k.n_sub * k.sub_n * k.hd_sub * sizeof(scalar_t) + 64;
  if (b.v_packed.size() < v_need)
    b.v_packed.resize(v_need);

  const size_t al = 64;
  auto align = [al](size_t x) { return (x + al - 1) & ~(al - 1); };

  size_t per_rep = align(tile_q * k.hd_padded * sizeof(float)) +
      align(tile_q * sizeof(float)) + align(tile_q * sizeof(float)) +
      align(tile_q * head_dim * sizeof(scalar_t)) +
      align(tile_q * tokens * sizeof(scalar_t));

  size_t shared = align(tile_q * tokens * sizeof(float)) +
      align(tokens * head_dim * sizeof(scalar_t)) +
      align(tokens * head_dim * sizeof(scalar_t));

  size_t need = n_rep_layout * per_rep + shared;
  if (b.rep_mem.size() < need)
    b.rep_mem.resize(need);

  uint8_t* base = b.rep_mem.data();
  for (int64_t r = 0; r < n_rep_layout; ++r) {
    uint8_t* rb = base + r * per_rep;
    size_t off = 0;
    b.out_fp32[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * k.hd_padded * sizeof(float));
    b.rmax_arr[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * sizeof(float));
    b.rsum_arr[r] = reinterpret_cast<float*>(rb + off);
    off += align(tile_q * sizeof(float));
    b.q_tile_buf[r] = reinterpret_cast<scalar_t*>(rb + off);
    off += align(tile_q * head_dim * sizeof(scalar_t));
    b.weights[r] = reinterpret_cast<scalar_t*>(rb + off);
  }

  uint8_t* sb = base + n_rep_layout * per_rep;
  size_t off = 0;
  b.scores_fp32 = reinterpret_cast<float*>(sb + off);
  off += align(tile_q * tokens * sizeof(float));
  b.k_padded = reinterpret_cast<scalar_t*>(sb + off);
  off += align(tokens * head_dim * sizeof(scalar_t));
  b.v_padded = reinterpret_cast<scalar_t*>(sb + off);

  b.layout_key = k.key;
  b.n_rep_layout = n_rep_layout;
  b.valid = true;
}

} // anonymous namespace

template <typename scalar_t>
void prefill_tile(
    const KernelCtx<scalar_t>& ctx,
    int64_t kv_len,
    int64_t q_len,
    int64_t q_offset,
    const std::vector<int64_t>& block_indices,
    int64_t kv_h,
    int64_t qt) {
  auto& tls = thread_cache<scalar_t>();
  auto& c = tls.buffers;
  const int64_t aq = std::min(q_len, kv_len);
  const int64_t qs = qt * SLAB_Q_TILE;
  if (qs >= aq)
    return;
  const int64_t qe = std::min(qs + SLAB_Q_TILE, aq);
  const int64_t tile_q = qe - qs;
  const int64_t padded_tile_q = SLAB_Q_TILE;
  const int64_t n_blks = (kv_len + ctx.blk_size - 1) / ctx.blk_size;
  const int64_t n_rep = ctx.n_rep;
  const int64_t head_dim = ctx.head_dim;
  const int64_t blk_size = ctx.blk_size;

  auto& kern = acquire_kernels<scalar_t>(
      tls, BrgemmKey{padded_tile_q, blk_size, head_dim});
  ensure_buffers<scalar_t>(c, kern, n_rep);
  kern.brg_qkt.set_hw_context();

  for (int64_t r = 0; r < n_rep; ++r) {
    std::fill(
        c.out_fp32[r], c.out_fp32[r] + padded_tile_q * kern.hd_padded, 0.0f);
    const int64_t qh = kv_h * n_rep + r;
    const float sink_bias = ctx.has_sinks ? ctx.sinks_ptr[qh] : 0.0f;
    if (ctx.has_sinks) {
      std::fill(c.rmax_arr[r], c.rmax_arr[r] + padded_tile_q, sink_bias);
      std::fill(c.rsum_arr[r], c.rsum_arr[r] + padded_tile_q, 1.0f);
    } else {
      std::fill(
          c.rmax_arr[r],
          c.rmax_arr[r] + padded_tile_q,
          -std::numeric_limits<float>::infinity());
      std::fill(c.rsum_arr[r], c.rsum_arr[r] + padded_tile_q, 0.0f);
    }
  }

  const int64_t q_base_offset = q_offset + qs;
  const __m512 vscale = _mm512_set1_ps(ctx.scale_f);
  const int64_t hd_vec = head_dim & ~15;
  for (int64_t r = 0; r < n_rep; ++r) {
    const int64_t qh = kv_h * n_rep + r;
    for (int64_t qi = 0; qi < tile_q; ++qi) {
      const scalar_t* src =
          ctx.q_ptr + (q_base_offset + qi) * ctx.token_stride + qh * head_dim;
      scalar_t* dst = c.q_tile_buf[r] + qi * head_dim;
      int64_t d = 0;
      for (; d < hd_vec; d += 16)
        attn::scale_load_store_16(dst + d, src + d, vscale);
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

  // First block visible to any Q row in the tile (sliding + chunked window).
  // The visible lower bound is non-decreasing in q_pos, so the smallest q_pos
  // (min_q_pos) yields the earliest visible block for the whole tile.
  const int64_t min_q_pos = qs + (kv_len - aq);
  const int64_t max_q_pos = (qs + tile_q - 1) + (kv_len - aq);
  const int64_t start_bi = kv_visible_start(ctx, min_q_pos) / blk_size;

  for (int64_t bi = start_bi; bi < n_blks; ++bi) {
    const int64_t pool_blk = block_indices[bi];
    const int64_t kv_start = bi * blk_size;
    const int64_t tokens = std::min(blk_size, kv_len - kv_start);

    if (kv_start > max_q_pos)
      break;
    const bool fully_unmasked =
        (kv_start + tokens - 1 <= min_q_pos) && (tokens == blk_size);

    const scalar_t* k_blk = ctx.pool_ptr + kv_h * ctx.ph + pool_blk * ctx.pb;
    const scalar_t* k_src = k_blk;
    if (tokens < blk_size) {
      std::memcpy(c.k_padded, k_blk, tokens * head_dim * sizeof(scalar_t));
      std::memset(
          c.k_padded + tokens * head_dim,
          0,
          (blk_size - tokens) * head_dim * sizeof(scalar_t));
      k_src = c.k_padded;
    }

    const int64_t k_sub_sz = head_dim * kern.sub_n * sizeof(scalar_t);
    for (int64_t s = 0; s < kern.n_sub; ++s) {
      auto* dst = reinterpret_cast<scalar_t*>(c.k_packed.data() + s * k_sub_sz);
      const scalar_t* src = k_src + s * kern.sub_n * head_dim;
      if (kern.need_b_pack) {
        kern.pack_k.execute(src, dst);
      } else {
        for (int64_t d = 0; d < head_dim; ++d)
          for (int64_t t = 0; t < kern.sub_n; ++t)
            dst[d * kern.sub_n + t] = src[t * head_dim + d];
      }
    }

    for (int64_t r = 0; r < n_rep; ++r) {
      float* scores = c.scores_fp32;
      scalar_t* wbf16 = c.weights[r];

      for (int64_t s = 0; s < kern.n_sub; ++s)
        kern.brg_qkt.execute(
            c.q_tile_buf[r],
            c.k_packed.data() + s * k_sub_sz,
            kern.unit_offset,
            scores + s * kern.sub_n,
            c.scratchpad.data());

      {
        const float neginf = -std::numeric_limits<float>::infinity();
        if (!fully_unmasked || ctx.sliding_window > 0 || ctx.chunk_size > 0) {
          for (int64_t qi = 0; qi < tile_q; ++qi) {
            const int64_t q_pos = (qs + qi) + (kv_len - aq);
            const int64_t vis_start = kv_visible_start(ctx, q_pos);
            float* srow = scores + qi * blk_size;
            for (int64_t t = 0; t < blk_size; ++t) {
              const int64_t kv_pos = kv_start + t;
              const bool causal_ok = kv_pos <= q_pos && t < tokens;
              const bool window_ok = kv_pos >= vis_start;
              if (!(causal_ok && window_ok))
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

        // All scores masked — skip this Q row for this block
        if (bmax == -std::numeric_limits<float>::infinity()) {
          std::memset(wbf16 + qi * blk_size, 0, blk_size * sizeof(scalar_t));
          continue;
        }

        float nmax = std::max(c.rmax_arr[r][qi], bmax);
        if (nmax > c.rmax_arr[r][qi]) {
          float corr;
          EXP_APPROX_SCALAR(c.rmax_arr[r][qi] - nmax, corr);
          c.rsum_arr[r][qi] *= corr;
          float* orow = c.out_fp32[r] + qi * kern.hd_padded;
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
            attn::store16_from_fp32(wbf16 + qi * blk_size + t, e16);
          }
        }
        float rsum_local = _mm512_reduce_add_ps(vsum);
        for (; t < tokens; ++t) {
          float w;
          EXP_APPROX_SCALAR(srow[t] - nmax, w);
          rsum_local += w;
          wbf16[qi * blk_size + t] = attn::to_scalar<scalar_t>(w);
        }
        c.rsum_arr[r][qi] += rsum_local;
        if (tokens < blk_size)
          std::memset(
              wbf16 + qi * blk_size + tokens,
              0,
              (blk_size - tokens) * sizeof(scalar_t));
        c.rmax_arr[r][qi] = nmax;
      }
    }

    const scalar_t* v_blk = k_blk + ctx.pvo;
    const scalar_t* v_src = v_blk;
    if (tokens < blk_size) {
      std::memcpy(c.v_padded, v_blk, tokens * head_dim * sizeof(scalar_t));
      std::memset(
          c.v_padded + tokens * head_dim,
          0,
          (blk_size - tokens) * head_dim * sizeof(scalar_t));
      v_src = c.v_padded;
    }

    const int64_t v_sub_sz = kern.sub_n * kern.hd_sub * sizeof(scalar_t);
    const bool hd_needs_pad = (kern.n_hd_sub * kern.hd_sub > head_dim);
    for (int64_t hs = 0; hs < kern.n_hd_sub; ++hs) {
      if (kern.v_in_place) {
        for (int64_t r = 0; r < n_rep; ++r)
          kern.brg_sv.execute(
              c.weights[r],
              v_src + hs * kern.hd_sub,
              kern.sv_offsets,
              c.out_fp32[r] + hs * kern.hd_sub,
              c.scratchpad.data());
        continue;
      }
      const bool last_hd = hd_needs_pad && (hs == kern.n_hd_sub - 1);
      for (int64_t s = 0; s < kern.n_sub; ++s) {
        const scalar_t* vs =
            v_src + s * kern.sub_n * head_dim + hs * kern.hd_sub;
        if (last_hd) {
          const int64_t valid_hd = head_dim - hs * kern.hd_sub;
          scalar_t* vpad = c.v_padded;
          for (int64_t t = 0; t < kern.sub_n; ++t) {
            std::memcpy(
                vpad + t * head_dim,
                vs + t * head_dim,
                valid_hd * sizeof(scalar_t));
            std::memset(
                vpad + t * head_dim + valid_hd,
                0,
                (kern.hd_sub - valid_hd) * sizeof(scalar_t));
          }
          vs = vpad;
        }
        auto* dst =
            reinterpret_cast<scalar_t*>(c.v_packed.data() + s * v_sub_sz);
        if (kern.need_b_pack) {
          kern.pack_v.execute(vs, dst);
        } else {
          for (int64_t t = 0; t < kern.sub_n; ++t)
            std::memcpy(
                dst + t * kern.hd_sub,
                vs + t * head_dim,
                kern.hd_sub * sizeof(scalar_t));
        }
      }
      for (int64_t r = 0; r < n_rep; ++r)
        kern.brg_sv.execute(
            c.weights[r],
            c.v_packed.data(),
            kern.sv_offsets,
            c.out_fp32[r] + hs * kern.hd_sub,
            c.scratchpad.data());
    }
  }

  brgemm::release_hw_context();

  for (int64_t r = 0; r < n_rep; ++r) {
    const int64_t qh = kv_h * n_rep + r;
    for (int64_t qi = 0; qi < tile_q; ++qi) {
      scalar_t* out =
          ctx.o_ptr + (q_base_offset + qi) * ctx.token_stride + qh * head_dim;
      const float* src = c.out_fp32[r] + qi * kern.hd_padded;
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

template void prefill_tile<at::BFloat16>(
    const KernelCtx<at::BFloat16>&,
    int64_t,
    int64_t,
    int64_t,
    const std::vector<int64_t>&,
    int64_t,
    int64_t);
template void prefill_tile<at::Half>(
    const KernelCtx<at::Half>&,
    int64_t,
    int64_t,
    int64_t,
    const std::vector<int64_t>&,
    int64_t,
    int64_t);

} // namespace kernels
} // namespace pace
