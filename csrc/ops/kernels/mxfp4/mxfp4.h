// ******************************************************************************
// Copyright (c) 2026 Advanced Micro Devices, Inc.
// All rights reserved.
// Portions of this file consist of AI-generated content
// ******************************************************************************

// MXFP4 weight primitives on packed codes. A weight tile is ncblk blocks of 64
// contraction rows by hk columns, stored as
//   nibbles [ncblk, 32, hk]: two FP4 codes per byte (VNNI row pair), repacked
//                            once by repack_codes();
//   scales  [ncblk, 2, hk]:  one E8M0 scale byte per 32-row half of a block.
// Decoded value = FP4_VALUES[nibble] * 2^(scale - 127), as in
// pace/utils/mxfp4.py.

#ifndef PACE_MXFP4_H
#define PACE_MXFP4_H

#include <ATen/ATen.h>

#include <cstdint>

namespace pace {
namespace kernels {
namespace mxfp4 {

// Rearrange nblocks [32, hk] nibble blocks in place into the layout that
// unpack_tile() and gemv_tile() read. Call once at load time; requires
// hk % 16 == 0.
void repack_codes(uint8_t* nib, long nblocks, long hk);

// Decode one weight tile into BF16 VNNI layout [ncblk, 32, hk, 2], the layout
// the BF16 BRGEMM consumes. Called per tile at run time by each worker thread.
void unpack_tile(
    const uint8_t* nib,
    const uint8_t* exp,
    at::BFloat16* dst,
    long ncblk,
    long hk);

// Fused GEMV straight from the codes, without a BF16 copy of the weights:
// out[m, :] = bf16(init + a[m, :] . W) for m < rows, where W is the
// [ncblk * 64, hk] tile. init (hk values, broadcast to every row) may be
// nullptr. Only valid when gemv_supported(hk, 64) is true.
void gemv_tile(
    const at::BFloat16* a,
    long lda,
    const uint8_t* nib,
    const uint8_t* exp,
    long ncblk,
    long hk,
    const at::BFloat16* init,
    at::BFloat16* out,
    long ldo,
    long rows);

// Whether gemv_tile() handles tiles of hc contraction rows per block by hk
// columns on this CPU: needs AVX512-BF16, hc == 64 and hk in {16, 32, 48, 64}.
bool gemv_supported(long hk, long hc);

// Largest row count for which gemv_tile() beats unpack_tile() + BRGEMM.
long gemv_max_rows();

namespace impl {

// The 16 FP4 values as bf16, indexed by nibble, for vpermw lookups in the
// AVX-512 kernels. Stored twice because vpermw reads 5 index bits.
alignas(64) inline constexpr uint16_t kFp4Bf16Lut[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0};

} // namespace impl
} // namespace mxfp4
} // namespace kernels
} // namespace pace

#endif // PACE_MXFP4_H
