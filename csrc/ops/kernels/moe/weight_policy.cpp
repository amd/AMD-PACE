// ******************************************************************************
// Copyright (c) 2026 Advanced Micro Devices, Inc.
// All rights reserved.
// Portions of this file consist of AI-generated content
// ******************************************************************************

#include "weight_policy.h"

namespace pace {
namespace kernels {

static bool has_weight(const c10::optional<at::Tensor>& t) {
  return t.has_value() && t.value().numel() > 0;
}

// Elements per [E, Nk, Nc, ...] tile, i.e. the product of the trailing dims.
static long tile_numel(const at::Tensor& t) {
  long n = 1;
  for (int64_t d = 3; d < t.dim(); d++)
    n *= t.size(d);
  return n;
}

// Data of an optional tensor, or nullptr when it is absent.
template <typename T>
static T* data_or_null(bool present, const c10::optional<at::Tensor>& t) {
  return present ? pt_get_data_ptr<T>(t.value()) : nullptr;
}

MoEBiases::MoEBiases(
    const c10::optional<at::Tensor>& gate_bias,
    const c10::optional<at::Tensor>& up_bias,
    const c10::optional<at::Tensor>& down_bias,
    bool gated,
    const WeightShape& shape)
    : gate_(
          GetVLAPtr<DataType>(
              data_or_null<DataType>(gated && has_bias(gate_bias), gate_bias),
              {shape.Nk, shape.Hk})),
      up_(GetVLAPtr<DataType>(
          data_or_null<DataType>(has_bias(up_bias), up_bias),
          {shape.Nk, shape.Hk})),
      down_(
          GetVLAPtr<DataType>(
              data_or_null<DataType>(has_bias(down_bias), down_bias),
              {shape.Nk_d, shape.Hk_d})) {}

// Gate and up weights have the same shape (checked by the op), so the shape
// and tile size come from up.
BF16WeightPolicy::BF16WeightPolicy(
    const c10::optional<at::Tensor>& wt_gate,
    const at::Tensor& wt_up,
    const at::Tensor& wt_down,
    const c10::optional<at::Tensor>& gate_bias,
    const c10::optional<at::Tensor>& up_bias,
    const c10::optional<at::Tensor>& down_bias)
    : gated_(has_weight(wt_gate)),
      shape_{
          wt_up.size(1),
          wt_up.size(2),
          wt_up.size(4),
          wt_down.size(1),
          wt_down.size(2),
          wt_down.size(4)},
      gate_(
          GetVLAPtr<DataType>(
              data_or_null<DataType>(gated_, wt_gate),
              {shape_.Nk, shape_.Nc, tile_numel(wt_up)})),
      up_(GetVLAPtr<DataType>(
          wt_up,
          {shape_.Nk, shape_.Nc, tile_numel(wt_up)})),
      down_(
          GetVLAPtr<DataType>(
              wt_down,
              {shape_.Nk_d, shape_.Nc_d, tile_numel(wt_down)})),
      bias_(gate_bias, up_bias, down_bias, gated_, shape_) {}

MXFP4WeightPolicy::MXFP4WeightPolicy(
    const c10::optional<at::Tensor>& nib_gate,
    const c10::optional<at::Tensor>& exp_gate,
    const at::Tensor& nib_up,
    const at::Tensor& exp_up,
    const at::Tensor& nib_down,
    const at::Tensor& exp_down,
    const c10::optional<at::Tensor>& gate_bias,
    const c10::optional<at::Tensor>& up_bias,
    const c10::optional<at::Tensor>& down_bias)
    : gated_(has_weight(nib_gate)),
      shape_{
          nib_up.size(1),
          nib_up.size(2),
          nib_up.size(4),
          nib_down.size(1),
          nib_down.size(2),
          nib_down.size(4)},
      nib_gate_(
          GetVLAPtr<uint8_t>(
              data_or_null<uint8_t>(gated_, nib_gate),
              {shape_.Nk, shape_.Nc, tile_numel(nib_up)})),
      exp_gate_(
          GetVLAPtr<uint8_t>(
              data_or_null<uint8_t>(gated_, exp_gate),
              {shape_.Nk, shape_.Nc, tile_numel(exp_up)})),
      nib_up_(
          GetVLAPtr<uint8_t>(
              nib_up,
              {shape_.Nk, shape_.Nc, tile_numel(nib_up)})),
      exp_up_(
          GetVLAPtr<uint8_t>(
              exp_up,
              {shape_.Nk, shape_.Nc, tile_numel(exp_up)})),
      nib_down_(
          GetVLAPtr<uint8_t>(
              nib_down,
              {shape_.Nk_d, shape_.Nc_d, tile_numel(nib_down)})),
      exp_down_(
          GetVLAPtr<uint8_t>(
              exp_down,
              {shape_.Nk_d, shape_.Nc_d, tile_numel(exp_down)})),
      bias_(gate_bias, up_bias, down_bias, gated_, shape_) {}

// Kept across calls: allocating a buffer this size on every MoE call slows
// unrelated ops later in the decode step. thread_local so that concurrent
// dispatches don't share it.
static DataType* moe_wscratch(long elems_total, const at::TensorOptions& opts) {
  thread_local at::Tensor buf;
  if (!buf.defined() || buf.numel() < elems_total ||
      buf.dtype() != opts.dtype())
    buf = at::empty({elems_total}, opts);
  return buf.data_ptr<DataType>();
}

void MXFP4WeightPolicy::prepare_execution(
    const MoEKernelContext& ctx,
    bool use_flat,
    int max_threads,
    const at::TensorOptions& opts) {
  // Up gets its own scratch slot only on the SEQ path, where unpack-once keeps
  // gate and up resident together. Down reuses the gate slot: the two phases
  // are barrier-separated.
  unpack_once_ = !use_flat;
  const long gu_tile = ctx.Nc * ctx.Hc * ctx.Hk;
  const long down_tile = ctx.Ncb_d * ctx.Hc_d * ctx.Hk_d;
  ws_up_off_ = unpack_once_ ? gu_tile : 0L;
  wscratch_elems_ = std::max(unpack_once_ ? 2 * gu_tile : gu_tile, down_tile);
  wscratch_ = moe_wscratch((long)max_threads * wscratch_elems_, opts);
  if (unpack_once_)
    unpack_keys_.assign((size_t)max_threads * 3, -1L);
  fused_rows_ = mxfp4::gemv_supported(ctx.Hk, ctx.Hc) &&
          mxfp4::gemv_supported(ctx.Hk_d, ctx.Hc_d)
      ? mxfp4::gemv_max_rows()
      : 0;
}

} // namespace kernels
} // namespace pace
