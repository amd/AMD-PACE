// ******************************************************************************
// Copyright (c) 2026 Advanced Micro Devices, Inc.
// All rights reserved.
// Portions of this file consist of AI-generated content
// ******************************************************************************

// Expert weight formats for the MoE engine. The engine and its schedules
// (run_flat_tiles, run_expert_seq) are templated on a policy, which owns the
// weight and bias views and implements everything that depends on the format:
//   shape()               tile dims of the gate/up and down weights
//   gated()               whether gate weights are present
//   flat_threshold()      FLAT vs SEQ switch point (tiles per thread per
//                         expert)
//   prepare_execution()   per-call state once the schedule is known
//   prefetch_gu/_down()   prefetch the next weight tile
//   project_gu/_down()    one gate/up tile, one down sub-batch

#ifndef PACE_MOE_WEIGHT_POLICY_H
#define PACE_MOE_WEIGHT_POLICY_H

#include "moe.h"
#include "ops/kernels/mxfp4/mxfp4.h"

namespace pace {
namespace kernels {

struct WeightShape {
  long Nk, Nc, Hk; // gate/up: [E, Nk, Nc, <Hc x Hk tile>]
  long Nk_d, Nc_d, Hk_d; // down: [E, Nk_d, Nc_d, <Hc_d x Hk_d tile>]
};

// Optional per-expert BF16 biases: gate/up [E, Nk * Hk], down [E, Nk_d * Hk_d].
// The same for every weight format.
class MoEBiases {
 public:
  MoEBiases(
      const c10::optional<at::Tensor>& gate_bias,
      const c10::optional<at::Tensor>& up_bias,
      const c10::optional<at::Tensor>& down_bias,
      bool gated,
      const WeightShape& shape);

  // Bias of gate (gate = true) or up block (e, nk); nullptr when absent.
  DataType* gu(bool gate, int64_t e, long nk) {
    if (gate)
      return gate_ ? gate_[e][nk] : nullptr;
    return up_ ? up_[e][nk] : nullptr;
  }
  // Bias of down block (e, nk_d); nullptr when absent.
  DataType* down(int64_t e, long nk_d) {
    return down_ ? down_[e][nk_d] : nullptr;
  }

 private:
  using BiasVLA2 =
      decltype(GetVLAPtr<DataType>(std::declval<at::Tensor&>(), {1L, 1L}));

  BiasVLA2 gate_, up_, down_; // null when the bias is absent
};

// One down-projection sub-batch [nc_d, nc_d + cnt) through BRGEMM.
// Initializes the output with bias (or zero when bias is nullptr) on the first
// sub-batch and prefetches the next one, whose weights are next_wt. wt()
// yields the BF16 weight tile.
template <typename WeightFn>
inline void moe_down_brgemm(
    MoEKernelContext& ctx,
    MoEMLPTPPs& tpps,
    long nc_d,
    long cnt,
    bool is_rem,
    DataType* inter_row,
    DataType* out_ptr,
    DataType* bias,
    const void* next_wt,
    WeightFn&& wt) {
  if (nc_d + ctx.Ncb_d < ctx.Nc_d) {
    _mm_prefetch(
        (const char*)(inter_row + (nc_d + ctx.Ncb_d) * ctx.Hc_d), _MM_HINT_T1);
    _mm_prefetch((const char*)next_wt, _MM_HINT_T1);
  }
  if (nc_d == 0) {
    if (bias) {
      auto& cb = is_rem ? tpps.cpbias_d_rem : tpps.cpbias_d;
      cb(bias, out_ptr);
    } else {
      auto& z = is_rem ? tpps.zero_d_rem : tpps.zero_d;
      z(out_ptr);
    }
  }
  auto& brg_d = is_rem ? tpps.brgemm_down_rem : tpps.brgemm_down;
  brg_d(inter_row + nc_d * ctx.Hc_d, wt(), out_ptr, cnt, !is_rem);
}

// BF16 VNNI weights [E, Nk, Nc, 32, Hk, 2]; projections are plain BRGEMMs.
struct BF16WeightPolicy {
  BF16WeightPolicy(
      const c10::optional<at::Tensor>& wt_gate,
      const at::Tensor& wt_up,
      const at::Tensor& wt_down,
      const c10::optional<at::Tensor>& gate_bias,
      const c10::optional<at::Tensor>& up_bias,
      const c10::optional<at::Tensor>& down_bias);

  bool gated() const {
    return gated_;
  }
  const WeightShape& shape() const {
    return shape_;
  }
  static int flat_threshold() {
    static int value = env2int("PACE_MOE_FLAT_THRESHOLD", 16);
    return value;
  }
  void prepare_execution(
      const MoEKernelContext&,
      bool,
      int,
      const at::TensorOptions&) {}

  template <auto Hint>
  void prefetch_gu(int64_t e, long nk) {
    if (gated_)
      _mm_prefetch((const char*)gate_[e][nk][0], Hint);
    _mm_prefetch((const char*)up_[e][nk][0], Hint);
  }
  template <auto Hint>
  void prefetch_down(int64_t e, long nk_d, long nc_d) {
    _mm_prefetch((const char*)down_[e][nk_d][nc_d], Hint);
  }

  // Gate (gate = true) or up projection of tile (e, nk, s1) into dst.
  void project_gu(
      MoEKernelContext& ctx,
      MoEMLPTPPs& tpps,
      bool gate,
      int64_t e,
      long nk,
      long s1,
      bool is_rem,
      DataType* in,
      DataType* dst,
      int tid) {
    DataType* bias = bias_.gu(gate, e, nk);
    MOE_PROJECT(
        dst,
        gate ? gate_[e][nk][0] : up_[e][nk][0],
        bias,
        bias != nullptr,
        is_rem,
        tpps,
        in,
        ctx);
  }

  void project_down(
      MoEKernelContext& ctx,
      MoEMLPTPPs& tpps,
      int64_t e,
      long nk_d,
      long s1,
      long nc_d,
      long cnt,
      bool is_rem,
      DataType* inter_row,
      DataType* out_ptr,
      int tid) {
    const void* next = nc_d + ctx.Ncb_d < ctx.Nc_d
        ? down_[e][nk_d][nc_d + ctx.Ncb_d]
        : nullptr;
    moe_down_brgemm(
        ctx,
        tpps,
        nc_d,
        cnt,
        is_rem,
        inter_row,
        out_ptr,
        bias_.down(e, nk_d),
        next,
        [&] { return down_[e][nk_d][nc_d]; });
  }

 private:
  bool gated_;
  WeightShape shape_;
  WtVLA3 gate_, up_, down_; // gate_ is null when not gated
  MoEBiases bias_;
};

// MXFP4 codes: nibbles [E, Nk, Nc, 32, Hk] (two per byte, repacked) and scales
// [E, Nk, Nc, 2, Hk]. Small blocks run the fused GEMV straight from the codes;
// larger ones expand the tile into per-thread BF16 scratch and use BRGEMM.
struct MXFP4WeightPolicy {
  MXFP4WeightPolicy(
      const c10::optional<at::Tensor>& nib_gate,
      const c10::optional<at::Tensor>& exp_gate,
      const at::Tensor& nib_up,
      const at::Tensor& exp_up,
      const at::Tensor& nib_down,
      const at::Tensor& exp_down,
      const c10::optional<at::Tensor>& gate_bias,
      const c10::optional<at::Tensor>& up_bias,
      const c10::optional<at::Tensor>& down_bias);

  bool gated() const {
    return gated_;
  }
  const WeightShape& shape() const {
    return shape_;
  }
  // MXFP4 favours SEQ much earlier (gpt-oss, 8-32 cores: FLAT is 1.2-2x slower
  // for tiles-per-thread-per-expert in [5, 16)). PACE_MOE_FLAT_THRESHOLD, when
  // set, overrides both formats' defaults.
  static int flat_threshold() {
    static int value = env2int("PACE_MOE_FLAT_THRESHOLD", 5);
    return value;
  }
  // Sizes the expansion scratch and picks unpack-once (SEQ) and the fused-GEMV
  // row limit.
  void prepare_execution(
      const MoEKernelContext& ctx,
      bool use_flat,
      int max_threads,
      const at::TensorOptions& opts);

  template <auto Hint>
  void prefetch_gu(int64_t e, long nk) {
    if (gated_)
      _mm_prefetch((const char*)nib_gate_[e][nk][0], Hint);
    _mm_prefetch((const char*)nib_up_[e][nk][0], Hint);
  }
  template <auto Hint>
  void prefetch_down(int64_t e, long nk_d, long nc_d) {
    _mm_prefetch((const char*)nib_down_[e][nk_d][nc_d], Hint);
  }

  void project_gu(
      MoEKernelContext& ctx,
      MoEMLPTPPs& tpps,
      bool gate,
      int64_t e,
      long nk,
      long s1,
      bool is_rem,
      DataType* in,
      DataType* dst,
      int tid) {
    DataType* bias = bias_.gu(gate, e, nk);
    const long rows = moe_block_rows(ctx, e, s1);
    if (rows <= fused_rows_) {
      mxfp4::gemv_tile(
          in,
          ctx.C,
          gate ? nib_gate_[e][nk][0] : nib_up_[e][nk][0],
          gate ? exp_gate_[e][nk][0] : exp_up_[e][nk][0],
          ctx.Nc,
          ctx.Hk,
          bias,
          dst,
          ctx.Hk,
          rows);
      return;
    }
    MOE_PROJECT(
        dst,
        gu_weight(ctx, gate, e, nk, tid),
        bias,
        bias != nullptr,
        is_rem,
        tpps,
        in,
        ctx);
  }

  // The fused GEMV covers all Nc_d blocks of a small tile at nc_d == 0 and
  // skips the remaining sub-batches.
  void project_down(
      MoEKernelContext& ctx,
      MoEMLPTPPs& tpps,
      int64_t e,
      long nk_d,
      long s1,
      long nc_d,
      long cnt,
      bool is_rem,
      DataType* inter_row,
      DataType* out_ptr,
      int tid) {
    const long rows = moe_block_rows(ctx, e, s1);
    if (rows <= fused_rows_) {
      if (nc_d == 0)
        mxfp4::gemv_tile(
            inter_row,
            ctx.N,
            nib_down_[e][nk_d][0],
            exp_down_[e][nk_d][0],
            ctx.Nc_d,
            ctx.Hk_d,
            bias_.down(e, nk_d),
            out_ptr,
            ctx.K_out,
            rows);
      return;
    }
    const void* next = nc_d + ctx.Ncb_d < ctx.Nc_d
        ? nib_down_[e][nk_d][nc_d + ctx.Ncb_d]
        : nullptr;
    moe_down_brgemm(
        ctx,
        tpps,
        nc_d,
        cnt,
        is_rem,
        inter_row,
        out_ptr,
        bias_.down(e, nk_d),
        next,
        [&] { return down_weight(ctx, e, nk_d, nc_d, cnt, tid); });
  }

 private:
  using QtVLA3 =
      decltype(GetVLAPtr<uint8_t>(std::declval<at::Tensor&>(), {1L, 1L, 1L}));

  // Gate/up tile (e, nk) expanded into this thread's scratch.
  DataType* gu_weight(
      MoEKernelContext& ctx,
      bool gate,
      int64_t e,
      long nk,
      int tid) {
    DataType* buf =
        wscratch_ + (long)tid * wscratch_elems_ + (gate ? 0 : ws_up_off_);
    if (unpack_once_) {
      const long key = (e << 20) | nk;
      long* slot = &unpack_keys_[tid * 3 + (gate ? 0 : 1)];
      if (*slot == key)
        return buf;
      *slot = key;
    }
    mxfp4::unpack_tile(
        gate ? nib_gate_[e][nk][0] : nib_up_[e][nk][0],
        gate ? exp_gate_[e][nk][0] : exp_up_[e][nk][0],
        buf,
        ctx.Nc,
        ctx.Hk);
    return buf;
  }

  // Down tile spanning `cnt` contraction blocks, expanded into scratch.
  DataType* down_weight(
      MoEKernelContext& ctx,
      int64_t e,
      long nk_d,
      long nc_d,
      long cnt,
      int tid) {
    DataType* buf = wscratch_ + (long)tid * wscratch_elems_;
    if (unpack_once_) {
      const long key = (e << 32) | (nk_d << 16) | nc_d;
      long* slot = &unpack_keys_[tid * 3 + 2];
      if (*slot == key)
        return buf;
      *slot = key;
    }
    mxfp4::unpack_tile(
        nib_down_[e][nk_d][nc_d], exp_down_[e][nk_d][nc_d], buf, cnt, ctx.Hk_d);
    return buf;
  }

  bool gated_;
  WeightShape shape_;
  // nib_gate_ / exp_gate_ are null when not gated.
  QtVLA3 nib_gate_, exp_gate_, nib_up_, exp_up_, nib_down_, exp_down_;
  MoEBiases bias_;

  // Per-call execution state (prepare_execution).
  DataType* wscratch_ = nullptr;
  long wscratch_elems_ = 0; // per thread
  long ws_up_off_ = 0; // 0 when up shares the gate slot
  // Skip re-expanding a tile still in this thread's scratch (SEQ path).
  bool unpack_once_ = false;
  std::vector<long> unpack_keys_; // last (gate, up, down) tile per thread
  // Blocks with at most this many rows use mxfp4::gemv_tile; 0 disables.
  long fused_rows_ = 0;
};

} // namespace kernels
} // namespace pace

#endif // PACE_MOE_WEIGHT_POLICY_H
