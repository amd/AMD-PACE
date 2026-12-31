/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 *
 * SlabPool: Pool management, sequence management, and cache update.
 *
 * attention() lives in slab_attention_ragged_avx512.cpp and handles
 * both 3D [T,H,D] and 4D [B,S,H,D] input (auto-reshape).
 * cache_update() lives here and handles both 3D and 4D likewise.
 ******************************************************************************/

#include <omp.h>
#include <ops/attention/slab/attn_dispatch.h>
#include <ops/attention/slab/dpbf16_kernels.h>
#include <ops/attention/slab/dpfp16_kernels.h>
#include <ops/attention/slab/slab_kernels.h>
#include <ops/attention/slab/slab_pool.h>
#include <utils/utils.h>
#include <cstdlib>
#include <cstring>
#include <fstream>

#ifdef __x86_64__
#include <cpuid.h>
#endif

#ifndef __AVX512F__
#error "slab_pool_avx512.cpp requires AVX512F."
#endif

#include <immintrin.h>

namespace pace {
namespace kernels {

namespace {

int64_t read_sysfs_cache_size(const char* path) {
  std::ifstream f(path);
  if (!f.is_open())
    return 0;
  std::string s;
  f >> s;
  if (s.empty())
    return 0;
  try {
    int64_t sz = std::stoll(s);
    char c = s.back();
    if (c == 'K' || c == 'k')
      sz *= 1024;
    else if (c == 'M' || c == 'm')
      sz *= 1024 * 1024;
    return sz > 0 ? sz : 0;
  } catch (...) {
    return 0;
  }
}

#ifdef __x86_64__
// cpuid leaf 0x04: deterministic cache parameters.
// index: 0=L1d, 1=L1i, 2=L2, 3=L3
int64_t read_cpuid_cache_size(int index) {
  unsigned int eax, ebx, ecx, edx;
  __cpuid(0, eax, ebx, ecx, edx);
  if (eax < 0x04)
    return 0;
  __cpuid_count(0x04, index, eax, ebx, ecx, edx);
  if ((eax & 0x1F) == 0)
    return 0;
  int64_t line_size = (ebx & 0xFFF) + 1;
  int64_t partitions = ((ebx >> 12) & 0x3FF) + 1;
  int64_t ways = ((ebx >> 22) & 0x3FF) + 1;
  int64_t sets = ecx + 1;
  int64_t sz = line_size * partitions * ways * sets;
  return sz > 0 ? sz : 0;
}
#endif

void check_pool_block_indices(
    const std::vector<int64_t>& pool_block_indices,
    int64_t total_blocks) {
  for (int64_t idx : pool_block_indices) {
    TORCH_CHECK(
        idx >= 0 && idx < total_blocks,
        "SlabPool: block index ",
        idx,
        " out of range [0, ",
        total_blocks,
        ")");
  }
}

} // namespace

int64_t autotune_block_size(
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t elem_size) {
  if (const char* env_block_size = std::getenv("SLAB_BLOCK_SIZE")) {
    char* end = nullptr;
    const int64_t block_size = std::strtoll(env_block_size, &end, 10);
    TORCH_CHECK(
        end != env_block_size && *end == '\0' && block_size > 0 &&
            block_size <= 256 && block_size % 16 == 0,
        "SLAB_BLOCK_SIZE must be a positive multiple of 16 no greater than 256");
    return block_size;
  }
  TORCH_CHECK(elem_size > 0, "autotune_block_size: elem_size must be > 0");
  int64_t l2_size =
      read_sysfs_cache_size("/sys/devices/system/cpu/cpu0/cache/index2/size");
#ifdef __x86_64__
  if (l2_size == 0)
    l2_size = read_cpuid_cache_size(2);
#endif
  if (l2_size == 0)
    return 64;
  int64_t bytes_per_token = 2 * num_kv_heads * head_dim * elem_size;
  int64_t target_bytes = l2_size / 4;

  for (int64_t block_size : {256, 128, 64, 32}) {
    int64_t block_bytes = block_size * bytes_per_token;
    if (block_bytes <= target_bytes) {
      return block_size;
    }
  }

  return 32;
}

SlabPool::SlabPool(
    int64_t total_blocks,
    int64_t num_kv_heads,
    int64_t head_dim,
    int64_t block_size,
    at::ScalarType dtype) {
  TORCH_CHECK(
      total_blocks > 0,
      "SlabPool: total_blocks=",
      total_blocks,
      " must be positive");
  TORCH_CHECK(
      num_kv_heads > 0,
      "SlabPool: num_kv_heads=",
      num_kv_heads,
      " must be positive");
  TORCH_CHECK(
      head_dim > 0, "SlabPool: head_dim=", head_dim, " must be positive");
  TORCH_CHECK(
      block_size > 0 && block_size <= 256 && block_size % 16 == 0,
      "SlabPool: block_size=",
      block_size,
      " must be in {16, 32, 64, 128, 256} (multiple of 16, BRGeMM sub-blocking)");

  TORCH_CHECK(
      head_dim <= 512,
      "SlabPool: head_dim=",
      head_dim,
      " exceeds PartialSoftmax buffer size (512) and is currently not supported");

  TORCH_CHECK(
      dtype == at::kBFloat16 || dtype == at::kHalf,
      "SlabPool: dtype must be bfloat16 or float16, got ",
      dtype);
  if (dtype == at::kHalf) {
    TORCH_CHECK(
        cpu_has_avx512fp16(),
        "SlabPool: float16 requires AVX512_FP16 on this CPU");
  }

  this->total_blocks = total_blocks;
  this->block_size = block_size;
  this->num_kv_heads = num_kv_heads;
  this->head_dim = head_dim;
  this->allocated_blocks = 0;
  this->pool_dtype = dtype;

  const char* layout_env = std::getenv("SLAB_LAYOUT");
  this->block_major =
      (layout_env != nullptr && std::string(layout_env) == "block_major");

  auto options = at::TensorOptions()
                     .dtype(this->pool_dtype)
                     .device(at::kCPU)
                     .requires_grad(false);

  if (this->block_major) {
    this->pool_tensor = at::zeros(
        {total_blocks, num_kv_heads, 2, block_size, head_dim}, options);
    this->pool_head_stride = 2 * block_size * head_dim;
    this->pool_blk_stride = num_kv_heads * 2 * block_size * head_dim;
  } else {
    this->pool_tensor = at::zeros(
        {num_kv_heads, total_blocks, 2, block_size, head_dim}, options);
    this->pool_head_stride = total_blocks * 2 * block_size * head_dim;
    this->pool_blk_stride = 2 * block_size * head_dim;
  }
  this->pool_kv_offset = block_size * head_dim;

  // Default cap lets a single decode sequence's num_kv_heads groups fill all
  // threads; attention() lowers sp further as more sequences decode.
  {
    int64_t num_threads = omp_get_max_threads();
    const char* env_ms = std::getenv("SLAB_MAX_SPLITS");
    this->splitk_max_splits = env_ms
        ? std::atoi(env_ms)
        : std::min(
              num_threads / std::max(num_kv_heads, int64_t(1)),
              int64_t(SLAB_MAX_SPLITS));
    if (this->splitk_max_splits < 2)
      this->splitk_max_splits = 2;
  }

  // Pre-allocate Split-K partials: num_threads * SLAB_MAX_REP entries, so
  // attention() does no per-call heap allocation for them.
  // Invariant: attention() takes Split-K only when gqa_items < num_threads / 2
  // and caps sp at floor(num_threads / gqa_items), so total_partials <=
  // gqa_items * sp * n_rep <= num_threads * n_rep <= num_threads *
  // SLAB_MAX_REP. The TORCH_CHECK in attention() catches overflow at runtime.
  // If the Split-K dispatch in attention() changes, re-evaluate this sizing.
  {
    int64_t num_threads = omp_get_max_threads();
    this->splitk_partials_buf.resize(
        static_cast<size_t>(num_threads * SLAB_MAX_REP));
  }

  this->blocks.resize(total_blocks);
  this->free_list.reserve(total_blocks);

  for (int64_t i = 0; i < total_blocks; ++i) {
    this->blocks[i].sequence_id = -1;
    this->blocks[i].block_index = -1;
    this->free_list.push_back(total_blocks - 1 - i);
  }
}

int64_t SlabPool::get_free_block_count() {
  std::lock_guard<std::mutex> lock(pool_mutex);
  return static_cast<int64_t>(free_list.size());
}

void SlabPool::create_sequence(int64_t seq_id, int64_t max_seq_len) {
  int64_t blocks_needed = (max_seq_len + block_size - 1) / block_size;

  SequenceState seq_state;
  seq_state.sequence_id = seq_id;
  seq_state.seq_len = 0;
  seq_state.max_seq_len = max_seq_len;
  seq_state.block_indices.reserve(blocks_needed);

  {
    std::lock_guard<std::mutex> lock(sequence_mutex);
    TORCH_CHECK(
        sequences.find(seq_id) == sequences.end(),
        "SlabPool: sequence ",
        seq_id,
        " already exists");
    sequences[seq_id] = std::move(seq_state);
  }
}

void SlabPool::remove_sequence(int64_t sequence_id) {
  std::lock_guard<std::mutex> seq_lock(sequence_mutex);

  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");

  SequenceState& seq = it->second;

  {
    std::lock_guard<std::mutex> pool_lock(pool_mutex);
    for (int64_t block_idx : seq.block_indices) {
      if (retained_blocks_.count(block_idx))
        continue;
      if (blocks[block_idx].sequence_id < 0)
        continue; // already released while still referenced here
      blocks[block_idx].sequence_id = -1;
      blocks[block_idx].block_index = -1;
      free_list.push_back(block_idx);
      allocated_blocks--;
    }
  }

  sequences.erase(it);
}

void SlabPool::truncate_sequence(int64_t sequence_id, int64_t remove_len) {
  TORCH_CHECK(remove_len >= 0, "SlabPool: remove_len must be non-negative");

  std::lock_guard<std::mutex> seq_lock(sequence_mutex);

  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");

  SequenceState& seq = it->second;

  TORCH_CHECK(
      remove_len <= seq.seq_len,
      "SlabPool: cannot remove ",
      remove_len,
      " tokens from sequence with ",
      seq.seq_len,
      " tokens");

  int64_t new_len = seq.seq_len - remove_len;
  int64_t old_blocks_needed = (seq.seq_len + block_size - 1) / block_size;
  int64_t new_blocks_needed =
      (new_len > 0) ? (new_len + block_size - 1) / block_size : 0;

  if (new_blocks_needed < old_blocks_needed) {
    std::lock_guard<std::mutex> pool_lock(pool_mutex);

    int64_t actually_freed = 0;
    for (int64_t i = new_blocks_needed; i < old_blocks_needed; ++i) {
      int64_t block_idx = seq.block_indices[i];
      if (retained_blocks_.count(block_idx))
        continue;
      blocks[block_idx].sequence_id = -1;
      blocks[block_idx].block_index = -1;
      free_list.push_back(block_idx);
      actually_freed++;
    }

    allocated_blocks -= actually_freed;
    seq.block_indices.resize(new_blocks_needed);
  }

  seq.seq_len = new_len;
}

int64_t SlabPool::get_sequence_length(int64_t sequence_id) {
  std::lock_guard<std::mutex> lock(sequence_mutex);
  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");
  return it->second.seq_len;
}

int64_t SlabPool::allocate_block(int64_t sequence_id, int64_t block_index) {
  std::lock_guard<std::mutex> lock(pool_mutex);

  TORCH_CHECK(!free_list.empty(), "SlabPool: no free blocks available");

  int64_t block_idx = free_list.back();
  free_list.pop_back();

  blocks[block_idx].sequence_id = sequence_id;
  blocks[block_idx].block_index = block_index;

  allocated_blocks++;

  return block_idx;
}

std::vector<int64_t> SlabPool::get_block_indices(int64_t sequence_id) {
  std::lock_guard<std::mutex> lock(sequence_mutex);
  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");
  return it->second.block_indices;
}

// Eagerly allocate blocks without advancing seq_len; cache_update then reuses
// the already-present block_indices instead of allocating fresh ones.
void SlabPool::reserve_blocks(int64_t sequence_id, int64_t num_blocks) {
  std::lock_guard<std::mutex> seq_lock(sequence_mutex);
  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");
  SequenceState& seq = it->second;
  while (static_cast<int64_t>(seq.block_indices.size()) < num_blocks) {
    int64_t blk = static_cast<int64_t>(seq.block_indices.size());
    seq.block_indices.push_back(allocate_block(sequence_id, blk));
  }
}

void SlabPool::assign_prefix_blocks(
    int64_t dst_sequence_id,
    const std::vector<int64_t>& pool_block_indices,
    int64_t num_tokens) {
  TORCH_CHECK(num_tokens > 0, "SlabPool: num_tokens must be > 0");
  check_pool_block_indices(pool_block_indices, total_blocks);

  std::lock_guard<std::mutex> seq_lock(sequence_mutex);
  auto it = sequences.find(dst_sequence_id);
  TORCH_CHECK(
      it != sequences.end(),
      "SlabPool: destination sequence ",
      dst_sequence_id,
      " not found");
  SequenceState& dst = it->second;
  TORCH_CHECK(
      dst.seq_len == 0,
      "SlabPool: assign_prefix_blocks requires empty destination (seq_len=0)");
  TORCH_CHECK(
      num_tokens <= dst.max_seq_len,
      "SlabPool: num_tokens ",
      num_tokens,
      " exceeds destination max_seq_len ",
      dst.max_seq_len);

  const int64_t bsize = this->block_size;
  const int64_t needed_blocks = (num_tokens + bsize - 1) / bsize;
  TORCH_CHECK(
      static_cast<int64_t>(pool_block_indices.size()) >= needed_blocks,
      "SlabPool: not enough source blocks (",
      pool_block_indices.size(),
      ") to cover ",
      num_tokens,
      " tokens");

  {
    std::lock_guard<std::mutex> pool_lock(pool_mutex);
    std::unordered_set<int64_t> unique_blocks;
    for (int64_t i = 0; i < needed_blocks; ++i) {
      const int64_t block = pool_block_indices[i];
      TORCH_CHECK(
          blocks[block].sequence_id >= 0,
          "SlabPool: prefix source block ",
          block,
          " is not allocated");
      TORCH_CHECK(
          retained_blocks_.count(block) > 0,
          "SlabPool: prefix source block ",
          block,
          " is not retained");
      TORCH_CHECK(
          unique_blocks.insert(block).second,
          "SlabPool: duplicate prefix source block ",
          block);
    }
    dst.block_indices.assign(
        pool_block_indices.begin(), pool_block_indices.begin() + needed_blocks);
    for (int64_t i = 0; i < needed_blocks; ++i) {
      const int64_t block = pool_block_indices[i];
      blocks[block].sequence_id = dst_sequence_id;
      blocks[block].block_index = i;
    }
  }

  dst.seq_len = num_tokens;
}

void SlabPool::reassign_block(
    int64_t sequence_id,
    int64_t block_pos,
    int64_t new_pool_block) {
  std::lock_guard<std::mutex> seq_lock(sequence_mutex);
  auto it = sequences.find(sequence_id);
  TORCH_CHECK(
      it != sequences.end(), "SlabPool: sequence ", sequence_id, " not found");
  SequenceState& seq = it->second;
  TORCH_CHECK(
      block_pos >= 0 &&
          block_pos < static_cast<int64_t>(seq.block_indices.size()),
      "SlabPool: reassign_block block_pos out of range");
  TORCH_CHECK(
      new_pool_block >= 0 && new_pool_block < total_blocks,
      "SlabPool: reassign_block new_pool_block out of range");
  seq.block_indices[block_pos] = new_pool_block;
}

int64_t SlabPool::retain_blocks(
    const std::vector<int64_t>& pool_block_indices) {
  check_pool_block_indices(pool_block_indices, total_blocks);
  std::lock_guard<std::mutex> lock(pool_mutex);
  for (int64_t idx : pool_block_indices) {
    TORCH_CHECK(
        blocks[idx].sequence_id >= 0,
        "SlabPool: cannot retain unallocated block ",
        idx);
  }
  int64_t newly_retained = 0;
  for (int64_t idx : pool_block_indices) {
    if (retained_blocks_.insert(idx).second)
      ++newly_retained;
  }
  return newly_retained;
}

void SlabPool::release_retained_blocks(
    const std::vector<int64_t>& pool_block_indices) {
  check_pool_block_indices(pool_block_indices, total_blocks);
  std::lock_guard<std::mutex> lock(pool_mutex);
  for (int64_t idx : pool_block_indices) {
    if (retained_blocks_.erase(idx)) {
      blocks[idx].sequence_id = -1;
      blocks[idx].block_index = -1;
      free_list.push_back(idx);
      allocated_blocks--;
    }
  }
}

template <typename scalar_t>
void SlabPool::cache_update_typed(
    const std::vector<int64_t>& sequence_ids,
    const at::Tensor& keys,
    const at::Tensor& values,
    const std::vector<int64_t>& token_counts) {
  SlabPool* self = this;
  const int64_t n_seq = static_cast<int64_t>(sequence_ids.size());
  const int64_t bsize = self->block_size;

  const bool is_4d = (keys.dim() == 4);
  const int64_t n_kv_heads = is_4d ? keys.size(2) : keys.size(1);
  const int64_t hdim = is_4d ? keys.size(3) : keys.size(2);
  const int64_t new_tokens_max = is_4d ? keys.size(1) : 0;

  bool all_single = false;
  if (is_4d && new_tokens_max == 1) {
    all_single = true;
  } else if (!is_4d && !token_counts.empty()) {
    all_single = true;
    for (int64_t i = 0; i < n_seq && all_single; ++i)
      if (token_counts[i] != 1)
        all_single = false;
  }

  if (all_single) {
    struct DecodeInfo {
      SequenceState* seq;
      int64_t pool_blk;
      int64_t pos_in_blk;
    };
    std::vector<DecodeInfo> dinfos(static_cast<size_t>(n_seq));

    {
      std::lock_guard<std::mutex> lock(self->sequence_mutex);
      for (int64_t i = 0; i < n_seq; ++i) {
        auto it = self->sequences.find(sequence_ids[i]);
        TORCH_CHECK(
            it != self->sequences.end(), "SlabPool: sequence not found");
        SequenceState& seq = it->second;
        TORCH_CHECK(
            seq.seq_len + 1 <= seq.max_seq_len,
            "SlabPool: sequence would exceed max_seq_len");
        int64_t target_blk = seq.seq_len / bsize;
        if (target_blk >= static_cast<int64_t>(seq.block_indices.size())) {
          int64_t new_block = self->allocate_block(sequence_ids[i], target_blk);
          seq.block_indices.push_back(new_block);
        }
        dinfos[i].seq = &seq;
        dinfos[i].pool_blk = seq.block_indices[target_blk];
        dinfos[i].pos_in_blk = seq.seq_len % bsize;
      }
    }

    const scalar_t* key_ptr = keys.data_ptr<scalar_t>();
    const scalar_t* val_ptr = values.data_ptr<scalar_t>();
    scalar_t* pool_ptr = self->pool_tensor.data_ptr<scalar_t>();

    const int64_t ph = self->pool_head_stride;
    const int64_t pb = self->pool_blk_stride;
    const int64_t pvo = self->pool_kv_offset;

    const int64_t key_batch_stride = is_4d ? keys.stride(0) : n_kv_heads * hdim;
    const int64_t key_head_stride = is_4d ? keys.stride(2) : hdim;
    const int64_t val_batch_stride =
        is_4d ? values.stride(0) : n_kv_heads * hdim;
    const int64_t val_head_stride = is_4d ? values.stride(2) : hdim;

    const int64_t total_work = n_seq * n_kv_heads;
    const int64_t total_bytes =
        total_work * hdim * int64_t(sizeof(scalar_t)) * 2;

#pragma omp parallel for schedule(static) if (total_bytes > 64 * 1024)
    for (int64_t wi = 0; wi < total_work; ++wi) {
      const int64_t i = wi / n_kv_heads;
      const int64_t h = wi % n_kv_heads;
      const DecodeInfo& di = dinfos[i];

      scalar_t* dst_k =
          pool_ptr + h * ph + di.pool_blk * pb + di.pos_in_blk * hdim;
      scalar_t* dst_v = dst_k + pvo;

      const scalar_t* src_k =
          key_ptr + i * key_batch_stride + h * key_head_stride;
      const scalar_t* src_v =
          val_ptr + i * val_batch_stride + h * val_head_stride;

      attn::copy_avx512<scalar_t>(dst_k, src_k, hdim);
      attn::copy_avx512<scalar_t>(dst_v, src_v, hdim);
    }

    {
      std::lock_guard<std::mutex> lock(self->sequence_mutex);
      for (int64_t i = 0; i < n_seq; ++i)
        dinfos[i].seq->seq_len += 1;
    }
    return;
  }

  const int64_t uniform_tokens = is_4d ? keys.size(1) : 0;
  const bool use_uniform = is_4d && token_counts.empty();

  if (!is_4d && token_counts.empty()) {
    TORCH_CHECK(
        keys.size(0) % n_seq == 0,
        "SlabPool: 3D input size(0)=",
        keys.size(0),
        " not divisible by n_seq=",
        n_seq,
        "; provide explicit token_counts");
  }

  struct SeqInfo {
    SequenceState* seq;
    int64_t old_seq_len;
    int64_t new_tokens;
    int64_t src_offset;
  };
  std::vector<SeqInfo> infos(static_cast<size_t>(n_seq));

  {
    std::lock_guard<std::mutex> lock(self->sequence_mutex);
    for (int64_t i = 0; i < n_seq; ++i) {
      auto it = self->sequences.find(sequence_ids[i]);
      TORCH_CHECK(it != self->sequences.end(), "SlabPool: sequence not found");
      SequenceState* seq = &it->second;
      int64_t nt = use_uniform   ? uniform_tokens
          : token_counts.empty() ? (keys.size(is_4d ? 1 : 0) / n_seq)
                                 : token_counts[i];
      TORCH_CHECK(
          seq->seq_len + nt <= seq->max_seq_len,
          "SlabPool: sequence would exceed max_seq_len");

      infos[i].seq = seq;
      infos[i].old_seq_len = seq->seq_len;
      infos[i].new_tokens = nt;
      infos[i].src_offset = is_4d ? (keys.size(1) - nt) : 0;

      int64_t new_seq_len = seq->seq_len + nt;
      int64_t first_blk = seq->seq_len / bsize;
      int64_t last_blk = (new_seq_len - 1) / bsize;
      for (int64_t blk = first_blk; blk <= last_blk; ++blk) {
        if (blk >= static_cast<int64_t>(seq->block_indices.size())) {
          int64_t new_block = self->allocate_block(sequence_ids[i], blk);
          seq->block_indices.push_back(new_block);
        }
      }
    }
  }

  const scalar_t* key_ptr = keys.data_ptr<scalar_t>();
  const scalar_t* val_ptr = values.data_ptr<scalar_t>();
  scalar_t* pool_ptr = self->pool_tensor.data_ptr<scalar_t>();

  const int64_t ph = self->pool_head_stride;
  const int64_t pb = self->pool_blk_stride;
  const int64_t pvo = self->pool_kv_offset;

  const int64_t src_batch_stride = is_4d ? keys.stride(0) : 0;
  const int64_t src_seq_stride = is_4d ? keys.stride(1) : n_kv_heads * hdim;
  const int64_t src_head_stride = is_4d ? keys.stride(2) : hdim;
  const int64_t vsrc_batch_stride = is_4d ? values.stride(0) : 0;
  const int64_t vsrc_seq_stride = is_4d ? values.stride(1) : n_kv_heads * hdim;
  const int64_t vsrc_head_stride = is_4d ? values.stride(2) : hdim;

  std::vector<int64_t> seq_tok_offset(static_cast<size_t>(n_seq), 0);
  if (!is_4d) {
    int64_t off = 0;
    for (int64_t i = 0; i < n_seq; ++i) {
      seq_tok_offset[i] = off;
      off += infos[i].new_tokens;
    }
  }

  int64_t total_tokens = 0;
  for (int64_t i = 0; i < n_seq; ++i)
    total_tokens += infos[i].new_tokens;
  const int64_t prefill_bytes =
      total_tokens * n_kv_heads * hdim * int64_t(sizeof(scalar_t)) * 2;

#pragma omp parallel for schedule(static) if (prefill_bytes > 64 * 1024)
  for (int64_t wi = 0; wi < n_seq * n_kv_heads; ++wi) {
    const int64_t i = wi / n_kv_heads;
    const int64_t h = wi % n_kv_heads;
    const auto& info = infos[i];

    const scalar_t* k_seq_base = is_4d
        ? (key_ptr + i * src_batch_stride + info.src_offset * src_seq_stride +
           h * src_head_stride)
        : (key_ptr + seq_tok_offset[i] * src_seq_stride + h * src_head_stride);
    const scalar_t* v_seq_base = is_4d
        ? (val_ptr + i * vsrc_batch_stride + info.src_offset * vsrc_seq_stride +
           h * vsrc_head_stride)
        : (val_ptr + seq_tok_offset[i] * vsrc_seq_stride +
           h * vsrc_head_stride);

    for (int64_t t = 0; t < info.new_tokens; ++t) {
      int64_t global_pos = info.old_seq_len + t;
      int64_t blk_idx = global_pos / bsize;
      int64_t pos_in_blk = global_pos % bsize;
      int64_t pool_blk = info.seq->block_indices[blk_idx];

      scalar_t* dst_k = pool_ptr + h * ph + pool_blk * pb + pos_in_blk * hdim;
      scalar_t* dst_v = dst_k + pvo;

      attn::copy_avx512<scalar_t>(dst_k, k_seq_base + t * src_seq_stride, hdim);
      attn::copy_avx512<scalar_t>(
          dst_v, v_seq_base + t * vsrc_seq_stride, hdim);
    }
  }

  {
    std::lock_guard<std::mutex> lock(self->sequence_mutex);
    for (int64_t i = 0; i < n_seq; ++i)
      infos[i].seq->seq_len += infos[i].new_tokens;
  }
}

void SlabPool::cache_update(
    const std::vector<int64_t>& sequence_ids,
    const at::Tensor& keys,
    const at::Tensor& values,
    const std::vector<int64_t>& token_counts) {
  if (this->pool_dtype == at::kHalf) {
    cache_update_typed<at::Half>(sequence_ids, keys, values, token_counts);
  } else {
    cache_update_typed<at::BFloat16>(sequence_ids, keys, values, token_counts);
  }
}

} // namespace kernels
} // namespace pace
