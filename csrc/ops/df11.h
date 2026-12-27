/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#ifndef PACE_DF11_H
#define PACE_DF11_H

#include <ATen/ATen.h>

namespace pace {

/**
 * Encode a BF16 tensor losslessly in DFloat11 (DF11) form, format v1 (described
 * in pace/utils/df11.py).
 *
 * The sign and mantissa bits of each value are kept as one byte. The exponents
 * are stored as canonical Huffman codes, in chunks of chunk_size values that
 * decode independently.
 *
 * @param weight          BF16 CPU tensor, contiguous, any shape. Its physical
 *                        element order is what gets stored.
 * @param chunk_size      Values per chunk: a multiple of 64 in [64, 32768].
 * @param max_code_length Longest code allowed, in [8, 16].
 * @return (sign_mantissa uint8[n], exponent_bits uint8[ceil(bits / 8) + 8],
 *         chunk_bit_offsets int64[ceil(n / chunk_size) + 1],
 *         code_lengths uint8[256])
 */
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> df11_encode(
    const at::Tensor& weight,
    int64_t chunk_size,
    int64_t max_code_length);

} // namespace pace

#endif // PACE_DF11_H
