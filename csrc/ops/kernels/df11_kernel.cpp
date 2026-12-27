/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#include <omp.h>
#include <ops/kernels/df11_kernel.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pace {
namespace kernels {
namespace impl {

// Number of values an 8-bit exponent can have
constexpr int kExponents = 256;

struct Code {
  uint16_t bits;
  uint8_t length; // 0 if the exponent doesn't occur
};

using Histogram = std::array<int64_t, kExponents>;
using CodeTable = std::array<Code, kExponents>;

// Returns the 8 exponent bits of a BF16 value
static inline int get_exponent(uint16_t value) {
  return (value >> 7) & 0xFF;
}

// Returns the sign bit and the 7 mantissa bits of a BF16 value as one byte
static inline uint8_t get_sign_mantissa(uint16_t value) {
  return static_cast<uint8_t>(((value >> 8) & 0x80) | (value & 0x7F));
}

// Writes the sign/mantissa byte of each value and counts how often each
// exponent occurs: per chunk in chunk_hist [n_chunks, 256], and in total in the
// returned histogram.
static Histogram split_and_count(
    const uint16_t* w,
    int64_t n,
    int64_t chunk_size,
    uint8_t* sign_mantissa,
    uint16_t* chunk_hist) {
  const int64_t n_chunks = (n + chunk_size - 1) / chunk_size;
  Histogram hist{};
  int64_t* total = hist.data();

#pragma omp parallel for schedule(static) reduction(+ : total[0 : kExponents])
  for (int64_t k = 0; k < n_chunks; ++k) {
    const int64_t begin = k * chunk_size;
    const int64_t end = std::min(n, begin + chunk_size);
    uint16_t* counts = chunk_hist + k * kExponents;
    std::fill(counts, counts + kExponents, 0);
    for (int64_t i = begin; i < end; ++i) {
      sign_mantissa[i] = get_sign_mantissa(w[i]);
      ++counts[get_exponent(w[i])];
    }
    for (int e = 0; e < kExponents; ++e) {
      total[e] += counts[e];
    }
  }
  return hist;
}

// Finds the code length of each exponent that gives the smallest total size
// with no code longer than max_len (package-merge algorithm). Ties are kept in
// a fixed order, so the same weights always give the same codes.
static void build_code_lengths(
    const Histogram& hist,
    int64_t max_len,
    uint8_t* lengths) {
  std::vector<int> present;
  for (int e = 0; e < kExponents; ++e) {
    lengths[e] = 0;
    if (hist[e] > 0) {
      present.push_back(e);
    }
  }
  const size_t m = present.size();
  if (m == 1) {
    lengths[present[0]] = 1;
  }
  if (m < 2) {
    return;
  }

  std::stable_sort(present.begin(), present.end(), [&](int a, int b) {
    return hist[a] < hist[b];
  });

  struct Item {
    int64_t weight;
    std::vector<uint8_t> count;
  };
  std::vector<Item> leaves(m);
  for (size_t j = 0; j < m; ++j) {
    leaves[j].weight = hist[present[j]];
    leaves[j].count.assign(m, 0);
    leaves[j].count[j] = 1;
  }

  std::vector<Item> items = leaves;
  for (int64_t level = 1; level < max_len; ++level) {
    std::vector<Item> merged = leaves;
    for (size_t i = 0; i + 1 < items.size(); i += 2) {
      Item package{items[i].weight + items[i + 1].weight, items[i].count};
      for (size_t j = 0; j < m; ++j) {
        package.count[j] += items[i + 1].count[j];
      }
      merged.push_back(std::move(package));
    }
    std::stable_sort(
        merged.begin(), merged.end(), [](const Item& a, const Item& b) {
          return a.weight < b.weight;
        });
    items = std::move(merged);
  }

  for (size_t i = 0; i < 2 * m - 2; ++i) {
    for (size_t j = 0; j < m; ++j) {
      lengths[present[j]] += items[i].count[j];
    }
  }
}

// Gives out the codes from left to right through the code tree, shortest first
// and in exponent order within a length. The lengths alone define the codes.
static CodeTable canonical_codes(const uint8_t* lengths, int64_t max_len) {
  CodeTable codes{};
  uint32_t next = 0;
  for (int64_t length = 1; length <= max_len; ++length) {
    next <<= 1;
    for (int e = 0; e < kExponents; ++e) {
      if (lengths[e] == length) {
        codes[e] = {static_cast<uint16_t>(next), lengths[e]};
        ++next;
      }
    }
  }
  return codes;
}

// Finds the bit where each chunk's codes start. offsets[n_chunks] is the total.
static void chunk_offsets(
    const uint16_t* chunk_hist,
    int64_t n_chunks,
    const uint8_t* lengths,
    int64_t* offsets) {
#pragma omp parallel for schedule(static)
  for (int64_t k = 0; k < n_chunks; ++k) {
    const uint16_t* counts = chunk_hist + k * kExponents;
    int64_t bits = 0;
    for (int e = 0; e < kExponents; ++e) {
      bits += static_cast<int64_t>(counts[e]) * lengths[e];
    }
    offsets[k + 1] = bits;
  }

  offsets[0] = 0;
  for (int64_t k = 0; k < n_chunks; ++k) {
    offsets[k + 1] += offsets[k];
  }
}

// Writes the codes of n values into the stream from bit start_bit onwards,
// first bit first. The bits are OR-ed in, because the first and last byte can
// hold bits of the neighbouring chunks.
static void pack_chunk(
    const uint16_t* w,
    int64_t n,
    const CodeTable& codes,
    int64_t start_bit,
    uint8_t* stream) {
  uint8_t* out = stream + (start_bit >> 3);
  int64_t nbits = start_bit & 7;
  uint64_t acc = 0;
  for (int64_t i = 0; i < n; ++i) {
    const Code code = codes[get_exponent(w[i])];
    acc = (acc << code.length) | code.bits;
    nbits += code.length;
    if (nbits >= 32) {
      nbits -= 32;
      uint32_t word;
      std::memcpy(&word, out, sizeof(word));
      word |= __builtin_bswap32(static_cast<uint32_t>(acc >> nbits));
      std::memcpy(out, &word, sizeof(word));
      out += sizeof(word);
    }
  }
  for (; nbits > 0; nbits -= 8) {
    *out++ |= static_cast<uint8_t>(
        nbits >= 8 ? acc >> (nbits - 8) : acc << (8 - nbits));
  }
}

// Packs all chunks. Neighbouring chunks can share a byte, so they are never
// packed at the same time: first the even chunks, then the odd ones.
static void pack_exponents(
    const uint16_t* w,
    int64_t n,
    int64_t chunk_size,
    const CodeTable& codes,
    const int64_t* offsets,
    uint8_t* stream) {
  const int64_t n_chunks = (n + chunk_size - 1) / chunk_size;
  for (int64_t first : {0, 1}) {
#pragma omp parallel for schedule(static)
    for (int64_t k = first; k < n_chunks; k += 2) {
      const int64_t begin = k * chunk_size;
      const int64_t count = std::min(chunk_size, n - begin);
      pack_chunk(w + begin, count, codes, offsets[k], stream);
    }
  }
}

} // namespace impl

// Runs the encoder steps. exponent_bits starts as zeros because the codes are
// OR-ed in, and has 8 extra bytes so that a decoder can read 8 bytes at a time.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> df11_encode_kernel(
    const at::Tensor& weight,
    int64_t chunk_size,
    int64_t max_code_length) {
  const int64_t n = weight.numel();
  const int64_t n_chunks = (n + chunk_size - 1) / chunk_size;

  auto sign_mantissa = at::empty({n}, weight.options().dtype(at::kByte));
  auto chunk_bit_offsets =
      at::empty({n_chunks + 1}, weight.options().dtype(at::kLong));
  auto code_lengths =
      at::empty({impl::kExponents}, weight.options().dtype(at::kByte));
  auto chunk_hist = at::empty(
      {n_chunks, impl::kExponents}, weight.options().dtype(at::kUInt16));

  const uint16_t* w_ptr =
      reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
  uint16_t* chunk_hist_ptr = chunk_hist.data_ptr<uint16_t>();
  uint8_t* lengths_ptr = code_lengths.data_ptr<uint8_t>();
  int64_t* offsets_ptr = chunk_bit_offsets.data_ptr<int64_t>();

  const impl::Histogram hist = impl::split_and_count(
      w_ptr, n, chunk_size, sign_mantissa.data_ptr<uint8_t>(), chunk_hist_ptr);
  impl::build_code_lengths(hist, max_code_length, lengths_ptr);
  const impl::CodeTable codes =
      impl::canonical_codes(lengths_ptr, max_code_length);
  impl::chunk_offsets(chunk_hist_ptr, n_chunks, lengths_ptr, offsets_ptr);

  const int64_t stream_bytes = (offsets_ptr[n_chunks] + 7) / 8 + 8;
  auto exponent_bits =
      at::zeros({stream_bytes}, weight.options().dtype(at::kByte));
  impl::pack_exponents(
      w_ptr,
      n,
      chunk_size,
      codes,
      offsets_ptr,
      exponent_bits.data_ptr<uint8_t>());

  return {sign_mantissa, exponent_bits, chunk_bit_offsets, code_lengths};
}

} // namespace kernels
} // namespace pace
