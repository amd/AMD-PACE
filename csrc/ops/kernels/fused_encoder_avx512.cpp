/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <cpuid.h>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <libxsmm.h>

#include <ops/exp_approx.h>
#include <ops/kernels/avx512_bf16_utils.h>
#include <ops/kernels/fused_encoder.h>

namespace pace {
namespace kernels {

namespace {

using bf16 = at::BFloat16;
using impl::load_bf16_fp32;
using impl::store_fp32_bf16;

// Strided batch-reduce GEMM C[M x N] (+)= sum_i A_i[M x K] * B_i[K x N] with
// bf16 row-major A, bf16 VNNI-packed B, and fp32 C. Dispatched straight from
// libxsmm because the TPP wrappers in xsmm_functors.h do not build in
// AVX512-flagged translation units.
class Brgemm {
 public:
  Brgemm() = default;
  Brgemm(
      int64_t M,
      int64_t N,
      int64_t K,
      int64_t str_a,
      int64_t str_b,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      float beta,
      int64_t unroll_hint) {
    // libxsmm is column-major, so the operands swap: its A is our B.
    const libxsmm_gemm_shape shape = libxsmm_create_gemm_shape(
        N,
        M,
        K,
        ldb,
        lda,
        ldc,
        LIBXSMM_DATATYPE_BF16,
        LIBXSMM_DATATYPE_BF16,
        LIBXSMM_DATATYPE_F32,
        LIBXSMM_DATATYPE_F32);
    libxsmm_bitfield flags =
        LIBXSMM_GEMM_FLAGS('N', 'N') | LIBXSMM_GEMM_FLAG_VNNI_A;
    if (beta == 0.f)
      flags |= LIBXSMM_GEMM_FLAG_BETA_0;
    const libxsmm_gemm_batch_reduce_config br =
        libxsmm_create_gemm_batch_reduce_config(
            LIBXSMM_GEMM_BATCH_REDUCE_STRIDE,
            str_b * static_cast<int64_t>(sizeof(bf16)),
            str_a * static_cast<int64_t>(sizeof(bf16)),
            static_cast<unsigned char>(std::min<int64_t>(unroll_hint, 255)));
    fn_ = libxsmm_dispatch_brgemm(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, br);
    TORCH_CHECK(
        fn_ != nullptr,
        "ModernBertStack: libxsmm could not JIT a ",
        M,
        "x",
        N,
        "x",
        K,
        " bf16 BRGEMM");
  }

  void operator()(
      const bf16* A,
      const bf16* B,
      float* C,
      unsigned long long count) const {
    libxsmm_gemm_param p;
    std::memset(&p, 0, sizeof(p));
    p.op.tertiary = &count;
    p.a.primary = const_cast<bf16*>(B);
    p.b.primary = const_cast<bf16*>(A);
    p.c.primary = C;
    fn_(&p);
  }

 private:
  libxsmm_gemmfunction fn_ = nullptr;
};

// GEMM tiles are kTileM x kTileN over weights packed as [N/32, K/64, 32, 32,
// 2].
constexpr int64_t kTileN = 32;
constexpr int64_t kBlockK = 64;
constexpr int64_t kTileM = 32;
// A Wi tile (16 activated + 16 multiplier rows) yields 16 columns of the MLP
// intermediate. `inter` is stored as [M/kTileM][I/16][kTileM][16] so each
// tile's output is one contiguous block of whole cache lines, and the down
// projection reads it in K-blocks of 16.
constexpr int64_t kInterBlock = kTileN / 2;
// Rows are padded per sequence to a multiple of kRowAlign so every GEMM and
// query tile is either 32 or 16 rows.
constexpr int64_t kRowAlign = 16;
constexpr int64_t kKeyBlock = 32;
constexpr int64_t kKeyChunk = 512;
constexpr int64_t kChunkBlocks = kKeyChunk / kKeyBlock;
constexpr int kBarrierGroup = 8;

inline int64_t round_up(int64_t v, int64_t m) {
  return (v + m - 1) / m * m;
}

inline void split_range(
    int64_t n,
    int tid,
    int nthr,
    int64_t& begin,
    int64_t& end) {
  begin = n * tid / nthr;
  end = n * (tid + 1) / nthr;
}

struct alignas(64) Flag {
  std::atomic<int64_t> v{0};
};

// Two-level gather barrier: group leaders poll their members' flags, the root
// polls the leaders, then releases each group through that group's own flag.
// Each waiter writes only its own cache line, and no line is polled by more
// than one group, so neither arrival nor release serializes on a line that
// every CCD contends for. Callers pass their team slot (see TeamSlot), which
// makes a group one CCD when the team fills whole CCDs.
class SpinBarrier {
 public:
  explicit SpinBarrier(int n)
      : n_(n),
        groups_((n + kBarrierGroup - 1) / kBarrierGroup),
        arrive_(new Flag[n]),
        group_arrive_(new Flag[groups_]),
        release_(new Flag[groups_]) {}

  void wait(int slot, int64_t& epoch) {
    ++epoch;
    if (n_ == 1)
      return;
    const int group = slot / kBarrierGroup;
    if (slot % kBarrierGroup == 0) {
      const int end = std::min(n_, slot + kBarrierGroup);
      spin_all(&arrive_[slot + 1], end - slot - 1, epoch);
      if (group == 0) {
        spin_all(&group_arrive_[1], groups_ - 1, epoch);
        for (int g = groups_ - 1; g >= 0; --g)
          release_[g].v.store(epoch, std::memory_order_release);
        return;
      }
      group_arrive_[group].v.store(epoch, std::memory_order_release);
    } else {
      arrive_[slot].v.store(epoch, std::memory_order_release);
    }
    while (release_[group].v.load(std::memory_order_acquire) < epoch)
      _mm_pause();
  }

 private:
  // Polls all flags each round so their misses overlap.
  static void spin_all(const Flag* f, int n, int64_t epoch) {
    for (;;) {
      bool done = true;
      for (int i = 0; i < n; ++i)
        done &= f[i].v.load(std::memory_order_acquire) >= epoch;
      if (done)
        return;
      _mm_pause();
    }
  }

  int n_;
  int groups_;
  std::unique_ptr<Flag[]> arrive_;
  std::unique_ptr<Flag[]> group_arrive_;
  std::unique_ptr<Flag[]> release_;
};

// L3 cache id of every CPU, or -1 where the kernel does not report one.
const std::vector<int>& l3_of_cpu() {
  static const std::vector<int> ids = [] {
    std::vector<int> v(std::max<long>(1, sysconf(_SC_NPROCESSORS_CONF)), -1);
    for (size_t cpu = 0; cpu < v.size(); ++cpu) {
      const std::string dir = "/sys/devices/system/cpu/cpu" +
          std::to_string(cpu) + "/cache/index3/";
      std::ifstream level(dir + "level"), id(dir + "id");
      int lv = 0, value = -1;
      if (level >> lv && lv == 3 && id >> value)
        v[cpu] = value;
    }
    return v;
  }();
  return ids;
}

int current_l3() {
  const int cpu = sched_getcpu();
  const std::vector<int>& ids = l3_of_cpu();
  return cpu >= 0 && cpu < static_cast<int>(ids.size()) ? ids[cpu] : -1;
}

// A thread's place in the team for one forward. Slots are ordered by L3 so a
// CCD's threads own adjacent slices of every phase's work, and the weight
// tiles behind those slices stay in that CCD's L3 from one forward to the
// next even if the OS moves threads around. [peer_begin, peer_end) are the
// slots sharing this thread's L3; they take over each other's leftover tasks.
struct TeamSlot {
  int slot = 0;
  int peer_begin = 0;
  int peer_end = 1;
};

// (L3 id + 1, thread id): unique per thread, and an unknown L3 maps to 0.
int64_t team_key(int tid) {
  return (static_cast<int64_t>(current_l3() + 1) << 32) |
      static_cast<uint32_t>(tid);
}

// Ranks the keys every thread published. Threads whose L3 is unknown get no
// peers.
TeamSlot team_slot(const int64_t* keys, int tid, int nthr) {
  const int64_t mine = keys[tid];
  const int64_t group = mine >> 32;
  TeamSlot s;
  s.slot = 0;
  s.peer_begin = 0;
  s.peer_end = 0;
  for (int t = 0; t < nthr; ++t) {
    s.slot += keys[t] < mine;
    s.peer_begin += (keys[t] >> 32) < group;
    s.peer_end += (keys[t] >> 32) <= group;
  }
  if (group == 0) {
    s.peer_begin = s.slot;
    s.peer_end = s.slot + 1;
  }
  return s;
}

// Claim word of one slot's task range for the phase tagged `tag`: tasks are
// taken from the front by the owner and from the back by peers. A word with
// an older tag counts as untouched.
struct alignas(64) TaskRange {
  std::atomic<uint64_t> v{0};
};

constexpr uint64_t kClaimBits = 24;
constexpr uint64_t kClaimMask = (uint64_t{1} << kClaimBits) - 1;

inline int64_t claim_task(
    TaskRange& r,
    uint64_t tag,
    int64_t len,
    bool from_back) {
  uint64_t v = r.v.load(std::memory_order_relaxed);
  for (;;) {
    const bool current = (v >> (2 * kClaimBits)) == tag;
    const uint64_t front = current ? (v >> kClaimBits) & kClaimMask : 0;
    const uint64_t back = current ? v & kClaimMask : 0;
    if (static_cast<int64_t>(front + back) >= len)
      return -1;
    const uint64_t next = (tag << (2 * kClaimBits)) |
        ((front + !from_back) << kClaimBits) | (back + from_back);
    if (r.v.compare_exchange_weak(v, next, std::memory_order_relaxed))
      return from_back ? len - 1 - static_cast<int64_t>(back)
                       : static_cast<int64_t>(front);
  }
}

// Runs task(i) for every i in [0, n): this slot's static share first, then
// whatever its L3 peers have not started. Every task runs exactly once, and
// what a task computes does not depend on which thread runs it.
template <typename Task>
inline void run_tasks(
    int64_t n,
    const TeamSlot& me,
    int nthr,
    TaskRange* ranges,
    uint64_t tag,
    Task&& task) {
  int64_t begin, end;
  split_range(n, me.slot, nthr, begin, end);
  for (int64_t i;
       (i = claim_task(ranges[me.slot], tag, end - begin, false)) >= 0;)
    task(begin + i);
  const int peers = me.peer_end - me.peer_begin;
  for (int k = 1; k < peers; ++k) {
    const int p = me.peer_begin + (me.slot - me.peer_begin + k) % peers;
    split_range(n, p, nthr, begin, end);
    for (int64_t i; (i = claim_task(ranges[p], tag, end - begin, true)) >= 0;)
      task(begin + i);
  }
}

inline __m512 exp_ps(__m512 x) {
  EXP_APPROX_AVX512_CONSTANTS();
  __m512 r;
  EXP_APPROX_AVX512(x, r);
  return r;
}

// Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), the same form ATen's
// vectorized erf uses, so GELU matches torch's exact (erf) GELU.
inline __m512 erf_ps(__m512 x) {
  const __m512 neg_zero = _mm512_set1_ps(-0.f);
  const __m512 one = _mm512_set1_ps(1.f);
  const __m512 sign = _mm512_and_ps(neg_zero, x);
  const __m512 ax = _mm512_abs_ps(x);
  const __m512 t =
      _mm512_div_ps(one, _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), ax, one));
  __m512 r = _mm512_fmadd_ps(
      _mm512_set1_ps(1.061405429f), t, _mm512_set1_ps(-1.453152027f));
  r = _mm512_fmadd_ps(r, t, _mm512_set1_ps(1.421413741f));
  r = _mm512_fmadd_ps(r, t, _mm512_set1_ps(-0.284496736f));
  r = _mm512_fmadd_ps(r, t, _mm512_set1_ps(0.254829592f));
  const __m512 e = exp_ps(_mm512_xor_ps(neg_zero, _mm512_mul_ps(ax, ax)));
  const __m512 y = _mm512_fnmadd_ps(_mm512_mul_ps(e, t), r, one);
  return _mm512_xor_ps(sign, y);
}

inline __m512 gelu_ps(__m512 x) {
  const __m512 half = _mm512_set1_ps(0.5f);
  const __m512 inv_sqrt2 = _mm512_set1_ps(0.70710678118654752f);
  const __m512 cdf =
      _mm512_fmadd_ps(half, erf_ps(_mm512_mul_ps(x, inv_sqrt2)), half);
  return _mm512_mul_ps(x, cdf);
}

inline __m512 load_or_zero(const float* p) {
  return p ? _mm512_loadu_ps(p) : _mm512_setzero_ps();
}

inline void zero_bf16(bf16* p, int64_t n) {
  std::memset(static_cast<void*>(p), 0, n * sizeof(bf16));
}

bool cpu_has_clwb() {
  unsigned eax, ebx, ecx, edx;
  return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & bit_CLWB);
}

const bool g_has_clwb = cpu_has_clwb();

// Activations that every CCD reads in full (GEMM inputs) are written back
// right after they are produced. Readers on other CCDs are then served a clean
// copy instead of all queueing on the producing core's L2 for the dirty line,
// which on a 16-CCD part halves the cost of the all-gather.
inline void writeback_lines(const void* p, int64_t bytes) {
  if (!g_has_clwb)
    return;
  const char* c = static_cast<const char*>(p);
  for (int64_t o = 0; o < bytes; o += 64)
    asm volatile("clwb %0" : "+m"(*(volatile char*)(c + o)));
}

// LayerNorm of one fp32 row. w may be null (identity norm: plain convert).
// Either output may be null; out_f32 may alias x.
inline void norm_row(
    const float* x,
    const float* w,
    const float* b,
    float eps,
    int64_t D,
    float* out_f32,
    bf16* out_bf16) {
  if (w == nullptr) {
    for (int64_t i = 0; i < D; i += 16) {
      const __m512 v = _mm512_loadu_ps(x + i);
      if (out_f32 && out_f32 != x)
        _mm512_storeu_ps(out_f32 + i, v);
      if (out_bf16)
        store_fp32_bf16(out_bf16 + i, v);
    }
    return;
  }
  __m512 acc = _mm512_setzero_ps();
  for (int64_t i = 0; i < D; i += 16)
    acc = _mm512_add_ps(acc, _mm512_loadu_ps(x + i));
  const float mean = _mm512_reduce_add_ps(acc) / static_cast<float>(D);
  const __m512 vmean = _mm512_set1_ps(mean);
  acc = _mm512_setzero_ps();
  for (int64_t i = 0; i < D; i += 16) {
    const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + i), vmean);
    acc = _mm512_fmadd_ps(d, d, acc);
  }
  const float var = _mm512_reduce_add_ps(acc) / static_cast<float>(D);
  const __m512 rstd = _mm512_set1_ps(1.f / std::sqrt(var + eps));
  for (int64_t i = 0; i < D; i += 16) {
    __m512 y = _mm512_mul_ps(
        _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmean), rstd),
        _mm512_loadu_ps(w + i));
    if (b)
      y = _mm512_add_ps(y, _mm512_loadu_ps(b + i));
    if (out_f32)
      _mm512_storeu_ps(out_f32 + i, y);
    if (out_bf16)
      store_fp32_bf16(out_bf16 + i, y);
  }
}

// Two rows of 16 fp32 values -> 16 VNNI pairs (row0 low half, row1 high).
inline __m512i interleave_rows_bf16(__m512 row0, __m512 row1) {
  const __m512i lo = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(row0));
  const __m512i hi = _mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(row1));
  return _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16));
}

const float* opt_ptr(const at::Tensor& t) {
  return t.defined() && t.numel() > 0 ? t.data_ptr<float>() : nullptr;
}

struct ThreadScratch {
  std::vector<float> f32;
  std::vector<bf16> b16;
};

ThreadScratch& thread_scratch() {
  thread_local ThreadScratch scratch;
  return scratch;
}

} // namespace

struct EncoderKernels {
  Brgemm proj32, proj16;
  Brgemm down32, down16;
  Brgemm qk32, qk16;
  Brgemm pv32, pv16;
};

namespace {

// Everything one forward needs, shared read-only by the team.
struct ForwardCtx {
  int64_t B, S, Sp, Sk, M, D, H, hd, I;
  int64_t q_tile;
  float eps;
  float q_scale;
  const int64_t* ids;
  const int32_t* mask;
  const bf16* embed;
  const float* embed_norm_w;
  const float* embed_norm_b;
  const float* final_norm_w;
  const float* final_norm_b;
  float* resid;
  bf16* xn;
  bf16* q;
  bf16* kt;
  bf16* vv;
  bf16* ctx;
  bf16* inter;
  uint8_t* key_ok;
  bf16* out;
  TaskRange* ranges;
};

// out[M, N] = A[M, K] x W[K, N] in kTileM x kTileN tiles. The A panel of rows
// [m0, m0 + kTileM) starts at A + m0 * K in both A layouts used here
// (row-major, and the blocked `inter`); the kernels know the batch strides.
template <typename Epilogue>
inline void gemm_phase(
    const ForwardCtx& c,
    const TeamSlot& me,
    int nthr,
    int64_t epoch,
    const bf16* A,
    int64_t M,
    int64_t K,
    const bf16* W,
    int64_t n_tiles,
    int64_t batch,
    Brgemm& k32,
    Brgemm& k16,
    float* tile,
    Epilogue&& epilogue) {
  const int64_t m_tiles = (M + kTileM - 1) / kTileM;
  const int64_t w_stride = K * kTileN;
  // n-major order keeps a thread on the same weight tile across m-tiles and
  // maps each weight slice to roughly the same CCD for every length.
  run_tasks(n_tiles * m_tiles, me, nthr, c.ranges, epoch, [&](int64_t t) {
    const int64_t nt = t / m_tiles;
    const int64_t m0 = (t % m_tiles) * kTileM;
    const int64_t rows = std::min(kTileM, M - m0);
    Brgemm& k = rows == kTileM ? k32 : k16;
    k(const_cast<bf16*>(A + m0 * K),
      const_cast<bf16*>(W + nt * w_stride),
      tile,
      batch);
    epilogue(tile, m0, rows, nt);
  });
}

void norm_phase(
    const ForwardCtx& c,
    int tid,
    int nthr,
    const float* w,
    const float* b,
    bf16* dst) {
  int64_t begin, end;
  split_range(c.M, tid, nthr, begin, end);
  for (int64_t m = begin; m < end; ++m) {
    if (m % c.Sp >= c.S) {
      zero_bf16(dst + m * c.D, c.D);
      continue;
    }
    norm_row(c.resid + m * c.D, w, b, c.eps, c.D, nullptr, dst + m * c.D);
    writeback_lines(dst + m * c.D, c.D * sizeof(bf16));
  }
}

void embed_phase(const ForwardCtx& c, int tid, int nthr) {
  int64_t begin, end;
  split_range(c.M, tid, nthr, begin, end);
  for (int64_t m = begin; m < end; ++m) {
    const int64_t b = m / c.Sp, s = m % c.Sp;
    float* r = c.resid + m * c.D;
    if (s >= c.S) {
      std::memset(r, 0, c.D * sizeof(float));
      zero_bf16(c.xn + m * c.D, c.D);
      continue;
    }
    const bf16* e = c.embed + c.ids[b * c.S + s] * c.D;
    for (int64_t i = 0; i < c.D; i += 16)
      _mm512_storeu_ps(r + i, load_bf16_fp32(e + i));
    norm_row(r, c.embed_norm_w, c.embed_norm_b, c.eps, c.D, r, c.xn + m * c.D);
  }

  split_range(c.B * c.Sk, tid, nthr, begin, end);
  for (int64_t i = begin; i < end; ++i) {
    const int64_t b = i / c.Sk, j = i % c.Sk;
    c.key_ok[i] = j < c.S && (c.mask == nullptr || c.mask[b * c.S + j] != 0);
  }

  // V rows past the padded length are never written by the QKV epilogue but
  // are read as zero-probability keys; keep them finite.
  split_range(c.B * c.H, tid, nthr, begin, end);
  for (int64_t bh = begin; bh < end; ++bh)
    zero_bf16(c.vv + bh * c.Sk * c.hd + c.Sp * c.hd, (c.Sk - c.Sp) * c.hd);
}

void attention_tile(
    const ForwardCtx& c,
    EncoderKernels& k,
    int64_t half_window,
    int64_t b,
    int64_t h,
    int64_t q0,
    int64_t rows,
    float* scores,
    bf16* probs,
    float* acc,
    float* row_max,
    float* row_sum) {
  const int64_t hd = c.hd;
  int64_t k_lo = 0, k_hi = c.S;
  if (half_window > 0) {
    k_lo = std::max<int64_t>(0, q0 - half_window);
    k_hi = std::min<int64_t>(c.S, q0 + rows + half_window);
  }
  const int64_t kb_lo = k_lo / kKeyBlock;
  const int64_t kb_hi = (k_hi + kKeyBlock - 1) / kKeyBlock;

  std::memset(acc, 0, rows * hd * sizeof(float));
  for (int64_t r = 0; r < rows; ++r) {
    row_max[r] = -std::numeric_limits<float>::infinity();
    row_sum[r] = 0.f;
  }

  const bf16* qp = c.q + (b * c.Sp + q0) * c.D + h * hd;
  const bf16* kp = c.kt + (b * c.H + h) * c.Sk * hd;
  const bf16* vp = c.vv + (b * c.H + h) * c.Sk * hd;
  const uint8_t* key_ok = c.key_ok + b * c.Sk;
  Brgemm& qk = rows == kTileM ? k.qk32 : k.qk16;
  Brgemm& pv = rows == kTileM ? k.pv32 : k.pv16;

  const __m512 neg_inf =
      _mm512_set1_ps(-std::numeric_limits<float>::infinity());
  const __m512i iota =
      _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);

  for (int64_t kb = kb_lo; kb < kb_hi; kb += kChunkBlocks) {
    const int64_t nb = std::min(kChunkBlocks, kb_hi - kb);
    for (int64_t i = 0; i < nb; ++i)
      qk(const_cast<bf16*>(qp),
         const_cast<bf16*>(kp + (kb + i) * kKeyBlock * hd),
         scores + i * kKeyBlock,
         1);
    const int64_t key0 = kb * kKeyBlock;
    const int64_t ncols = nb * kKeyBlock;

    for (int64_t r = 0; r < rows; ++r) {
      float* srow = scores + r * kKeyChunk;
      bf16* prow = probs + r * kKeyChunk;
      const int64_t qpos = q0 + r;
      const __m512i lo = _mm512_set1_epi32(
          half_window > 0 ? static_cast<int>(qpos - half_window) : INT_MIN);
      const __m512i hi = _mm512_set1_epi32(
          half_window > 0 ? static_cast<int>(qpos + half_window) : INT_MAX);
      __m512 vmax = neg_inf;
      for (int64_t cc = 0; cc < ncols; cc += 16) {
        const __m512i kj = _mm512_add_epi32(
            _mm512_set1_epi32(static_cast<int>(key0 + cc)), iota);
        const __mmask16 in_window =
            _mm512_cmpge_epi32_mask(kj, lo) & _mm512_cmple_epi32_mask(kj, hi);
        const __m128i ok8 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(key_ok + key0 + cc));
        const __mmask16 live = in_window & _mm_test_epi8_mask(ok8, ok8);
        const __m512 s =
            _mm512_mask_mov_ps(neg_inf, live, _mm512_loadu_ps(srow + cc));
        _mm512_storeu_ps(srow + cc, s);
        vmax = _mm512_max_ps(vmax, s);
      }
      const float m_old = row_max[r];
      const float m_new = std::max(m_old, _mm512_reduce_max_ps(vmax));
      if (m_new == -std::numeric_limits<float>::infinity()) {
        zero_bf16(prow, ncols);
        continue;
      }
      const float alpha = m_old == -std::numeric_limits<float>::infinity()
          ? 0.f
          : std::exp(m_old - m_new);
      const __m512 vm = _mm512_set1_ps(m_new);
      __m512 vsum = _mm512_setzero_ps();
      for (int64_t cc = 0; cc < ncols; cc += 16) {
        const __m512 s = _mm512_loadu_ps(srow + cc);
        const __mmask16 live = _mm512_cmp_ps_mask(s, neg_inf, _CMP_NEQ_OQ);
        const __m512 p =
            _mm512_maskz_mov_ps(live, exp_ps(_mm512_sub_ps(s, vm)));
        vsum = _mm512_add_ps(vsum, p);
        store_fp32_bf16(prow + cc, p);
      }
      row_sum[r] = row_sum[r] * alpha + _mm512_reduce_add_ps(vsum);
      if (alpha != 1.f) {
        const __m512 va = _mm512_set1_ps(alpha);
        float* arow = acc + r * hd;
        for (int64_t d = 0; d < hd; d += 16)
          _mm512_storeu_ps(
              arow + d, _mm512_mul_ps(_mm512_loadu_ps(arow + d), va));
      }
      row_max[r] = m_new;
    }
    pv(probs, const_cast<bf16*>(vp + kb * kKeyBlock * hd), acc, nb);
  }

  bf16* dst = c.ctx + (b * c.Sp + q0) * c.D + h * hd;
  for (int64_t r = 0; r < rows; ++r) {
    const __m512 inv =
        _mm512_set1_ps(row_sum[r] > 0.f ? 1.f / row_sum[r] : 0.f);
    for (int64_t d = 0; d < hd; d += 16)
      store_fp32_bf16(
          dst + r * c.D + d,
          _mm512_mul_ps(_mm512_loadu_ps(acc + r * hd + d), inv));
    writeback_lines(dst + r * c.D, hd * sizeof(bf16));
  }
}

void attention_phase(
    const ForwardCtx& c,
    EncoderKernels& k,
    int64_t half_window,
    int tid,
    int nthr,
    ThreadScratch& scratch) {
  const int64_t q_tiles = (c.S + c.q_tile - 1) / c.q_tile;
  float* scores = scratch.f32.data() + kTileM * kTileN;
  float* acc = scores + kTileM * kKeyChunk;
  float* row_max = acc + kTileM * c.hd;
  float* row_sum = row_max + kTileM;
  bf16* probs = scratch.b16.data();
  int64_t begin, end;
  split_range(c.B * c.H * q_tiles, tid, nthr, begin, end);
  for (int64_t t = begin; t < end; ++t) {
    const int64_t b = t / (c.H * q_tiles);
    const int64_t h = (t / q_tiles) % c.H;
    const int64_t q0 = (t % q_tiles) * c.q_tile;
    const int64_t rows = std::min(c.q_tile, c.Sp - q0);
    attention_tile(
        c,
        k,
        half_window,
        b,
        h,
        q0,
        rows,
        scores,
        probs,
        acc,
        row_max,
        row_sum);
  }
}

void scatter_key_pairs(uint32_t* dst, __m512 v) {
  const __m256i vidx =
      _mm256_set_epi32(7 * 32, 6 * 32, 5 * 32, 4 * 32, 3 * 32, 2 * 32, 32, 0);
  _mm256_i32scatter_epi32(dst, vidx, (__m256i)_mm512_cvtneps_pbh(v), 4);
}

void layer_forward(
    const ForwardCtx& c,
    EncoderKernels& k,
    const EncoderLayerWeights& L,
    bool first,
    const TeamSlot& me,
    int nthr,
    SpinBarrier& barrier,
    int64_t& epoch,
    ThreadScratch& scratch) {
  float* tile = scratch.f32.data();
  const int64_t D = c.D, hd = c.hd, half = hd / 2;
  const int64_t kd = D / kBlockK;

  if (!first || L.attn_norm_w.defined()) {
    norm_phase(
        c, me.slot, nthr, opt_ptr(L.attn_norm_w), opt_ptr(L.attn_norm_b), c.xn);
    barrier.wait(me.slot, epoch);
  }

  const float* bqkv = opt_ptr(L.bqkv);
  const float* cos = L.rope_cos.data_ptr<float>();
  const float* sin = L.rope_sin.data_ptr<float>();
  const __m512 q_scale = _mm512_set1_ps(c.q_scale);
  gemm_phase(
      c,
      me,
      nthr,
      epoch,
      c.xn,
      c.M,
      D,
      L.wqkv.data_ptr<bf16>(),
      3 * D / kTileN,
      kd,
      k.proj32,
      k.proj16,
      tile,
      [&](const float* t, int64_t m0, int64_t rows, int64_t nt) {
        const int64_t c0 = nt * kTileN;
        const int64_t section = c0 / D;
        const int64_t col = c0 - section * D;
        const int64_t h = col / hd;
        const int64_t sub = (col % hd) / kTileN;
        const __m512 b_lo = load_or_zero(bqkv ? bqkv + c0 : nullptr);
        const __m512 b_hi = load_or_zero(bqkv ? bqkv + c0 + 16 : nullptr);
        if (section == 2) {
          for (int64_t r = 0; r < rows; r += 2) {
            const int64_t m = m0 + r, b = m / c.Sp, s = m % c.Sp;
            const float* t0 = t + r * kTileN;
            const float* t1 = t0 + kTileN;
            uint32_t* dst =
                reinterpret_cast<uint32_t*>(c.vv + (b * c.H + h) * c.Sk * hd) +
                (s / 2) * hd + sub * kTileN;
            _mm512_storeu_si512(
                dst,
                interleave_rows_bf16(
                    _mm512_add_ps(_mm512_loadu_ps(t0), b_lo),
                    _mm512_add_ps(_mm512_loadu_ps(t1), b_lo)));
            _mm512_storeu_si512(
                dst + 16,
                interleave_rows_bf16(
                    _mm512_add_ps(_mm512_loadu_ps(t0 + 16), b_hi),
                    _mm512_add_ps(_mm512_loadu_ps(t1 + 16), b_hi)));
          }
          return;
        }
        const int64_t d0 = sub * 16;
        for (int64_t r = 0; r < rows; ++r) {
          const int64_t m = m0 + r, b = m / c.Sp, s = m % c.Sp;
          const __m512 x1 =
              _mm512_add_ps(_mm512_loadu_ps(t + r * kTileN), b_lo);
          const __m512 x2 =
              _mm512_add_ps(_mm512_loadu_ps(t + r * kTileN + 16), b_hi);
          // Dummy rows (s >= S) must not index past the rotary cache.
          const int64_t rope_pos = std::min(s, c.S - 1);
          const __m512 cs = _mm512_loadu_ps(cos + rope_pos * half + d0);
          const __m512 sn = _mm512_loadu_ps(sin + rope_pos * half + d0);
          const __m512 o1 = _mm512_fmsub_ps(x1, cs, _mm512_mul_ps(x2, sn));
          const __m512 o2 = _mm512_fmadd_ps(x2, cs, _mm512_mul_ps(x1, sn));
          // Q and K keep each tile's 32 rotated dims together ([d0, d0+16)
          // then [half+d0, half+d0+16)) so a tile owns whole cache lines of
          // Q. QK^T only needs both sides in the same dim order.
          if (section == 0) {
            bf16* dst = c.q + m * D + h * hd + sub * kTileN;
            store_fp32_bf16(dst, _mm512_mul_ps(o1, q_scale));
            store_fp32_bf16(dst + 16, _mm512_mul_ps(o2, q_scale));
          } else {
            uint32_t* kt =
                reinterpret_cast<uint32_t*>(c.kt + (b * c.H + h) * c.Sk * hd) +
                (s / kKeyBlock) * half * kKeyBlock + (s % kKeyBlock) +
                sub * (kTileN / 2) * kKeyBlock;
            scatter_key_pairs(kt, o1);
            scatter_key_pairs(kt + 8 * kKeyBlock, o2);
          }
        }
      });
  barrier.wait(me.slot, epoch);

  attention_phase(c, k, L.half_window, me.slot, nthr, scratch);
  barrier.wait(me.slot, epoch);

  auto add_to_residual = [&](const float* bias) {
    return [&c, bias](const float* t, int64_t m0, int64_t rows, int64_t nt) {
      const int64_t c0 = nt * kTileN;
      const __m512 b_lo = load_or_zero(bias ? bias + c0 : nullptr);
      const __m512 b_hi = load_or_zero(bias ? bias + c0 + 16 : nullptr);
      for (int64_t r = 0; r < rows; ++r) {
        float* dst = c.resid + (m0 + r) * c.D + c0;
        const float* src = t + r * kTileN;
        _mm512_storeu_ps(
            dst,
            _mm512_add_ps(
                _mm512_loadu_ps(dst),
                _mm512_add_ps(_mm512_loadu_ps(src), b_lo)));
        _mm512_storeu_ps(
            dst + 16,
            _mm512_add_ps(
                _mm512_loadu_ps(dst + 16),
                _mm512_add_ps(_mm512_loadu_ps(src + 16), b_hi)));
      }
    };
  };

  gemm_phase(
      c,
      me,
      nthr,
      epoch,
      c.ctx,
      c.M,
      D,
      L.wo.data_ptr<bf16>(),
      D / kTileN,
      kd,
      k.proj32,
      k.proj16,
      tile,
      add_to_residual(opt_ptr(L.bo)));
  barrier.wait(me.slot, epoch);

  norm_phase(
      c, me.slot, nthr, opt_ptr(L.mlp_norm_w), opt_ptr(L.mlp_norm_b), c.xn);
  barrier.wait(me.slot, epoch);

  const float* bi = opt_ptr(L.bi);
  gemm_phase(
      c,
      me,
      nthr,
      epoch,
      c.xn,
      c.M,
      D,
      L.wi.data_ptr<bf16>(),
      2 * c.I / kTileN,
      kd,
      k.proj32,
      k.proj16,
      tile,
      [&](const float* t, int64_t m0, int64_t rows, int64_t nt) {
        const __m512 b_act = load_or_zero(bi ? bi + nt * kTileN : nullptr);
        const __m512 b_mul = load_or_zero(bi ? bi + nt * kTileN + 16 : nullptr);
        bf16* dst = c.inter + m0 * c.I + nt * kTileM * kInterBlock;
        for (int64_t r = 0; r < rows; ++r) {
          const __m512 act =
              _mm512_add_ps(_mm512_loadu_ps(t + r * kTileN), b_act);
          const __m512 mul =
              _mm512_add_ps(_mm512_loadu_ps(t + r * kTileN + 16), b_mul);
          store_fp32_bf16(
              dst + r * kInterBlock, _mm512_mul_ps(gelu_ps(act), mul));
        }
        writeback_lines(dst, rows * kInterBlock * sizeof(bf16));
      });
  barrier.wait(me.slot, epoch);

  gemm_phase(
      c,
      me,
      nthr,
      epoch,
      c.inter,
      c.M,
      c.I,
      L.wdown.data_ptr<bf16>(),
      D / kTileN,
      c.I / kInterBlock,
      k.down32,
      k.down16,
      tile,
      add_to_residual(opt_ptr(L.bdown)));
  barrier.wait(me.slot, epoch);
}

void final_phase(const ForwardCtx& c, int tid, int nthr) {
  int64_t begin, end;
  split_range(c.M, tid, nthr, begin, end);
  for (int64_t m = begin; m < end; ++m) {
    const int64_t b = m / c.Sp, s = m % c.Sp;
    if (s >= c.S)
      continue;
    norm_row(
        c.resid + m * c.D,
        c.final_norm_w,
        c.final_norm_b,
        c.eps,
        c.D,
        nullptr,
        c.out + (b * c.S + s) * c.D);
  }
}

at::Tensor to_f32(const at::Tensor& t) {
  if (!t.defined() || t.numel() == 0)
    return at::Tensor();
  return t.to(at::kFloat).contiguous();
}

void check_packed(const at::Tensor& w, int64_t n, int64_t k, const char* name) {
  TORCH_CHECK(
      w.is_cpu() && w.scalar_type() == at::kBFloat16 && w.is_contiguous() &&
          w.dim() == 5 && w.size(0) == n / kTileN && w.size(1) == k / kBlockK &&
          w.size(2) == kBlockK / 2 && w.size(3) == kTileN && w.size(4) == 2,
      "ModernBertStack: ",
      name,
      " must be a contiguous CPU bf16 [",
      n / kTileN,
      ", ",
      k / kBlockK,
      ", 32, 32, 2], got ",
      w.sizes(),
      " on ",
      w.device());
}

// Normalization scales/shifts and linear biases are consumed as f32 rows in
// 16-lane strides, so an undersized vector would read past its storage. Require
// each one, when present, to be a CPU vector of exactly its projection width.
void check_vec(
    const at::Tensor& t,
    int64_t len,
    const char* name,
    bool required) {
  if (!t.defined() || t.numel() == 0) {
    TORCH_CHECK(!required, "ModernBertStack: ", name, " required");
    return;
  }
  TORCH_CHECK(
      t.is_cpu() && t.numel() == len,
      "ModernBertStack: ",
      name,
      " must be a CPU vector of ",
      len,
      " elements, got ",
      t.numel(),
      " on ",
      t.device());
}

} // namespace

ModernBertStack::ModernBertStack(
    at::Tensor embed_weight,
    at::Tensor embed_norm_w,
    at::Tensor embed_norm_b,
    std::vector<EncoderLayerWeights> layers,
    at::Tensor final_norm_w,
    at::Tensor final_norm_b,
    int64_t num_heads,
    int64_t intermediate_size,
    double norm_eps)
    : embed_weight_(embed_weight.contiguous()),
      embed_norm_w_(to_f32(embed_norm_w)),
      embed_norm_b_(to_f32(embed_norm_b)),
      final_norm_w_(to_f32(final_norm_w)),
      final_norm_b_(to_f32(final_norm_b)),
      layers_(std::move(layers)),
      hidden_(embed_weight.size(1)),
      heads_(num_heads),
      head_dim_(0),
      inter_(intermediate_size),
      max_positions_(0),
      eps_(static_cast<float>(norm_eps)) {
  TORCH_CHECK(
      embed_weight_.is_cpu() && embed_weight_.scalar_type() == at::kBFloat16 &&
          embed_weight_.dim() == 2,
      "ModernBertStack: embed_weight must be a CPU bf16 [vocab, hidden] tensor, "
      "got ",
      embed_weight_.sizes(),
      " on ",
      embed_weight_.device());
  TORCH_CHECK(!layers_.empty(), "ModernBertStack: no layers");
  TORCH_CHECK(
      num_heads > 0 && hidden_ % num_heads == 0,
      "ModernBertStack: hidden size ",
      hidden_,
      " is not divisible by ",
      num_heads,
      " heads");
  head_dim_ = hidden_ / num_heads;
  TORCH_CHECK(
      hidden_ % kBlockK == 0 && inter_ % kBlockK == 0 && head_dim_ % 32 == 0,
      "ModernBertStack: needs hidden and intermediate sizes divisible by 64 "
      "and head_dim divisible by 32");
  check_vec(embed_norm_w_, hidden_, "embed norm weight", /*required=*/true);
  check_vec(embed_norm_b_, hidden_, "embed norm bias", /*required=*/false);
  check_vec(final_norm_w_, hidden_, "final norm weight", /*required=*/true);
  check_vec(final_norm_b_, hidden_, "final norm bias", /*required=*/false);

  max_positions_ = std::numeric_limits<int64_t>::max();
  for (auto& L : layers_) {
    L.attn_norm_w = to_f32(L.attn_norm_w);
    L.attn_norm_b = to_f32(L.attn_norm_b);
    L.mlp_norm_w = to_f32(L.mlp_norm_w);
    L.mlp_norm_b = to_f32(L.mlp_norm_b);
    L.bqkv = to_f32(L.bqkv);
    L.bo = to_f32(L.bo);
    L.bi = to_f32(L.bi);
    L.bdown = to_f32(L.bdown);
    L.rope_cos = to_f32(L.rope_cos);
    L.rope_sin = to_f32(L.rope_sin);
    check_vec(L.attn_norm_w, hidden_, "attn norm weight", /*required=*/false);
    check_vec(L.attn_norm_b, hidden_, "attn norm bias", /*required=*/false);
    check_vec(L.mlp_norm_w, hidden_, "mlp norm weight", /*required=*/true);
    check_vec(L.mlp_norm_b, hidden_, "mlp norm bias", /*required=*/false);
    check_vec(L.bqkv, 3 * hidden_, "qkv bias", /*required=*/false);
    check_vec(L.bo, hidden_, "attention output bias", /*required=*/false);
    check_vec(L.bi, 2 * inter_, "mlp input bias", /*required=*/false);
    check_vec(L.bdown, hidden_, "mlp output bias", /*required=*/false);
    TORCH_CHECK(
        L.rope_cos.defined() && L.rope_cos.is_cpu() && L.rope_cos.dim() == 2 &&
            L.rope_cos.size(1) == head_dim_ / 2 && L.rope_sin.defined() &&
            L.rope_sin.is_cpu() && L.rope_sin.sizes() == L.rope_cos.sizes(),
        "ModernBertStack: rope cos/sin must be CPU [positions, head_dim / 2]");
    max_positions_ = std::min(max_positions_, L.rope_cos.size(0));
    check_packed(L.wqkv, 3 * hidden_, hidden_, "wqkv");
    check_packed(L.wo, hidden_, hidden_, "wo");
    check_packed(L.wi, 2 * inter_, hidden_, "wi");
    check_packed(L.wdown, hidden_, inter_, "wdown");
    TORCH_CHECK(L.half_window >= 0, "ModernBertStack: negative window");
  }

  const int64_t kd = hidden_ / kBlockK;
  const int64_t hd = head_dim_;
  const int64_t bstride = kBlockK * kTileN;
  l3_of_cpu(); // read once here rather than by the first forward's team
  kernels_ = std::make_unique<EncoderKernels>();
  auto& k = *kernels_;
  k.proj32 = Brgemm(
      kTileM,
      kTileN,
      kBlockK,
      kBlockK,
      bstride,
      hidden_,
      kTileN,
      kTileN,
      0.f,
      kd);
  k.proj16 = Brgemm(
      16, kTileN, kBlockK, kBlockK, bstride, hidden_, kTileN, kTileN, 0.f, kd);
  // A is the blocked `inter`: batch item i is the [kTileM][16] block i.
  const int64_t ki = inter_ / kInterBlock;
  k.down32 = Brgemm(
      kTileM,
      kTileN,
      kInterBlock,
      kTileM * kInterBlock,
      kInterBlock * kTileN,
      kInterBlock,
      kTileN,
      kTileN,
      0.f,
      ki);
  k.down16 = Brgemm(
      16,
      kTileN,
      kInterBlock,
      kTileM * kInterBlock,
      kInterBlock * kTileN,
      kInterBlock,
      kTileN,
      kTileN,
      0.f,
      ki);
  k.qk32 = Brgemm(
      kTileM,
      kKeyBlock,
      hd,
      hd,
      kKeyBlock * hd,
      hidden_,
      kKeyBlock,
      kKeyChunk,
      0.f,
      1);
  k.qk16 = Brgemm(
      16,
      kKeyBlock,
      hd,
      hd,
      kKeyBlock * hd,
      hidden_,
      kKeyBlock,
      kKeyChunk,
      0.f,
      1);
  k.pv32 = Brgemm(
      kTileM,
      hd,
      kKeyBlock,
      kKeyBlock,
      kKeyBlock * hd,
      kKeyChunk,
      hd,
      hd,
      1.f,
      0);
  k.pv16 = Brgemm(
      16, hd, kKeyBlock, kKeyBlock, kKeyBlock * hd, kKeyChunk, hd, hd, 1.f, 0);
}

ModernBertStack::~ModernBertStack() = default;

at::Tensor ModernBertStack::forward(
    const at::Tensor& input_ids,
    const c10::optional<at::Tensor>& attention_mask) const {
  TORCH_CHECK(
      input_ids.is_cpu() && input_ids.dim() == 2,
      "ModernBertStack: input_ids must be a CPU [batch, seq] tensor, got ",
      input_ids.sizes(),
      " on ",
      input_ids.device());
  const at::Tensor ids = input_ids.to(at::kLong).contiguous();
  const int64_t B = ids.size(0), S = ids.size(1);
  TORCH_CHECK(B > 0 && S > 0, "ModernBertStack: empty input");
  TORCH_CHECK(
      S <= max_positions_,
      "ModernBertStack: sequence length ",
      S,
      " exceeds the rotary cache (",
      max_positions_,
      ")");
  const int64_t vocab = embed_weight_.size(0);
  const int64_t* id_ptr = ids.data_ptr<int64_t>();
  for (int64_t i = 0; i < B * S; ++i)
    TORCH_CHECK(
        id_ptr[i] >= 0 && id_ptr[i] < vocab,
        "ModernBertStack: token id ",
        id_ptr[i],
        " out of range");

  at::Tensor mask;
  if (attention_mask.has_value() && attention_mask->defined()) {
    TORCH_CHECK(
        attention_mask->is_cpu() && attention_mask->sizes() == ids.sizes(),
        "ModernBertStack: attention_mask must be a CPU tensor matching "
        "input_ids");
    mask = attention_mask->ne(0).to(at::kInt).contiguous();
  }

  const int64_t D = hidden_, H = heads_, hd = head_dim_, I = inter_;
  const int64_t Sp = round_up(S, kRowAlign);
  const int64_t Sk = round_up(Sp, kKeyBlock);
  const int64_t M = B * Sp;

  const auto f32 = ids.options().dtype(at::kFloat);
  const auto b16 = ids.options().dtype(at::kBFloat16);
  at::Tensor resid = at::empty({M, D}, f32);
  at::Tensor xn = at::empty({M, D}, b16);
  at::Tensor q = at::empty({M, D}, b16);
  at::Tensor kt = at::empty({B, H, Sk, hd}, b16);
  at::Tensor vv = at::empty({B, H, Sk, hd}, b16);
  at::Tensor ctx = at::empty({M, D}, b16);
  at::Tensor inter = at::empty({round_up(M, kTileM), I}, b16);
  at::Tensor key_ok = at::empty({B, Sk}, ids.options().dtype(at::kByte));
  at::Tensor out = at::empty({B, S, D}, b16);

  const int team = omp_in_parallel() ? 1 : omp_get_max_threads();

  ForwardCtx c;
  c.B = B;
  c.S = S;
  c.Sp = Sp;
  c.Sk = Sk;
  c.M = M;
  c.D = D;
  c.H = H;
  c.hd = hd;
  c.I = I;
  c.q_tile = B * H * ((S + kTileM - 1) / kTileM) >= team ? kTileM : 16;
  c.eps = eps_;
  c.q_scale = 1.f / std::sqrt(static_cast<float>(hd));
  c.ids = id_ptr;
  c.mask = mask.defined() ? mask.data_ptr<int32_t>() : nullptr;
  c.embed = embed_weight_.data_ptr<bf16>();
  c.embed_norm_w = opt_ptr(embed_norm_w_);
  c.embed_norm_b = opt_ptr(embed_norm_b_);
  c.final_norm_w = opt_ptr(final_norm_w_);
  c.final_norm_b = opt_ptr(final_norm_b_);
  c.resid = resid.data_ptr<float>();
  c.xn = xn.data_ptr<bf16>();
  c.q = q.data_ptr<bf16>();
  c.kt = kt.data_ptr<bf16>();
  c.vv = vv.data_ptr<bf16>();
  c.ctx = ctx.data_ptr<bf16>();
  c.inter = inter.data_ptr<bf16>();
  c.key_ok = key_ok.data_ptr<uint8_t>();
  c.out = out.data_ptr<bf16>();

  const size_t f32_scratch =
      kTileM * kTileN + kTileM * kKeyChunk + kTileM * hd + 2 * kTileM;
  const size_t b16_scratch = kTileM * kKeyChunk;
  EncoderKernels& k = *kernels_;
  SpinBarrier team_barrier(team);
  SpinBarrier solo_barrier(1);

  // Task claims are tagged with the barrier epoch (under 8 per layer) and
  // count tasks per slot in kClaimBits.
  const uint64_t max_epoch = 8 * (layers_.size() + 1);
  const uint64_t max_tasks =
      (M + kTileM - 1) / kTileM * std::max(3 * D, 2 * I) / kTileN;
  TORCH_CHECK(
      max_epoch < (uint64_t{1} << (64 - 2 * kClaimBits)) &&
          max_tasks <= kClaimMask,
      "ModernBertStack: input too large for the task scheduler");
  std::vector<TaskRange> ranges(team);
  std::vector<int64_t> keys(team);
  c.ranges = ranges.data();

  auto run = [&](int tid, int nthr, SpinBarrier& barrier) {
    ThreadScratch& scratch = thread_scratch();
    if (scratch.f32.size() < f32_scratch)
      scratch.f32.resize(f32_scratch);
    if (scratch.b16.size() < b16_scratch)
      scratch.b16.resize(b16_scratch);
    int64_t epoch = 0;
    keys[tid] = team_key(tid);
    embed_phase(c, tid, nthr);
    barrier.wait(tid, epoch);
    // The barrier above published every key; slots replace thread ids from
    // here on.
    const TeamSlot me = team_slot(keys.data(), tid, nthr);
    for (size_t l = 0; l < layers_.size(); ++l)
      layer_forward(
          c, k, layers_[l], l == 0, me, nthr, barrier, epoch, scratch);
    final_phase(c, me.slot, nthr);
  };

#pragma omp parallel num_threads(team)
  {
    const int tid = omp_get_thread_num();
    if (omp_get_num_threads() == team)
      run(tid, team, team_barrier);
    else if (tid == 0)
      run(0, 1, solo_barrier);
  }
  return out;
}

} // namespace kernels
} // namespace pace
