/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#ifndef PACE_DF11_KERNEL_H
#define PACE_DF11_KERNEL_H

#include <ATen/ATen.h>

namespace pace {
namespace kernels {

/**
 * DF11 encoder behind pace::df11_encode, which checks the inputs. Splits each
 * value into its sign/mantissa byte and exponent, builds a canonical Huffman
 * code of at most max_code_length bits for the exponents, and packs the codes
 * chunk by chunk (chunk_size values each) in parallel.
 *
 * @return (sign_mantissa uint8[n], exponent_bits uint8[ceil(bits / 8) + 8],
 *         chunk_bit_offsets int64[ceil(n / chunk_size) + 1],
 *         code_lengths uint8[256])
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> df11_encode_kernel(
    const at::Tensor& weight,
    int64_t chunk_size,
    int64_t max_code_length);

} // namespace kernels
} // namespace pace

#endif // PACE_DF11_KERNEL_H
