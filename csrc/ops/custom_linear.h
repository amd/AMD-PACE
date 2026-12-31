/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#ifndef CUSTOM_LINEAR_H
#define CUSTOM_LINEAR_H

#include <ATen/ATen.h>

namespace pace {

// Pack [N, K] float16 into the CUSTOM panel layout (same shape [N, K]).
// Returns an empty tensor if packing is unsupported (caller should fall back).
at::Tensor custom_pack_weight(const at::Tensor& weight);

at::Tensor custom_linear(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const c10::optional<at::Tensor>& bias_opt);

at::Tensor custom_fused_mlp(
    const at::Tensor& input,
    const at::Tensor& gate_packed,
    const at::Tensor& up_packed,
    const at::Tensor& down_packed,
    const c10::optional<at::Tensor>& gate_bias,
    const c10::optional<at::Tensor>& up_bias,
    const c10::optional<at::Tensor>& down_bias);

} // namespace pace

#endif // CUSTOM_LINEAR_H
