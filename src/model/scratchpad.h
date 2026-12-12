#pragma once

#include "gguf/tensor_types.h"
#include "hwy/aligned_allocator.h"
#include "model/config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hymt {

// Pre-allocated 64-byte aligned buffers for zero-allocation prefill & decode.
struct Scratchpad {
  static constexpr int kPrefillBatch = 128;

  hwy::AlignedFreeUniquePtr<float[]> x;         // [kPrefillBatch * hidden_size]
  hwy::AlignedFreeUniquePtr<float[]> xb;        // [kPrefillBatch * hidden_size]
  hwy::AlignedFreeUniquePtr<float[]> xb2;       // [kPrefillBatch * hidden_size]
  hwy::AlignedFreeUniquePtr<float[]> q;         // [kPrefillBatch * num_heads * head_dim]
  hwy::AlignedFreeUniquePtr<float[]> k;         // [kPrefillBatch * num_kv_heads * head_dim]
  hwy::AlignedFreeUniquePtr<float[]> v;         // [kPrefillBatch * num_kv_heads * head_dim]
  hwy::AlignedFreeUniquePtr<float[]> hb;        // [kPrefillBatch * intermediate_size]
  hwy::AlignedFreeUniquePtr<float[]> hb2;       // [kPrefillBatch * intermediate_size]
  hwy::AlignedFreeUniquePtr<float[]> att;       // [att_slots * 4 * att_capacity]
  hwy::AlignedFreeUniquePtr<float[]> logits;    // [max_logits * vocab_size]
  hwy::AlignedFreeUniquePtr<float[]> rope_cos;  // [kPrefillBatch * (head_dim / 2)]
  hwy::AlignedFreeUniquePtr<float[]> rope_sin;  // [kPrefillBatch * (head_dim / 2)]
  hwy::AlignedFreeUniquePtr<uint8_t[]> q_buf;   // [kPrefillBatch * q_stride] (token-major for B<=3, block-major for B>3)
  size_t q_stride = 0;
  size_t att_slots = 1;
  int att_capacity = 0;

  void EnsureAttCapacity(int required_len) {
    if (required_len <= att_capacity) return;
    att = hwy::AllocateAligned<float>(att_slots * 4 * static_cast<size_t>(required_len));
    att_capacity = required_len;
  }

  void ShrinkAtt(int target_len) {
    if (target_len >= att_capacity) return;
    att.reset();
    att_capacity = 0;
    EnsureAttCapacity(target_len);
  }

  void Init(const ModelConfig& cfg, int initial_seq_len, size_t num_workers = 1, int max_batch = 1) {
    constexpr size_t B = static_cast<size_t>(kPrefillBatch);
    att_slots = std::max<size_t>(1, num_workers);
    att_capacity = 0;
    // After the last layer, x can hold zero-padded inputs for the Q2 output projection.
    const size_t padded = (cfg.hidden_size + kQk2_0C - 1) / kQk2_0C * kQk2_0C;
    x = hwy::AllocateAligned<float>(B * padded);
    xb = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.hidden_size));
    xb2 = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.hidden_size));
    q = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.q_dim()));
    k = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.kv_dim()));
    v = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.kv_dim()));
    hb = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.intermediate_size));
    hb2 = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.intermediate_size));
    EnsureAttCapacity(initial_seq_len);
    logits = hwy::AllocateAligned<float>(
        static_cast<size_t>(std::max(1, max_batch)) * static_cast<size_t>(cfg.vocab_size));
    rope_cos = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.head_dim / 2));
    rope_sin = hwy::AllocateAligned<float>(B * static_cast<size_t>(cfg.head_dim / 2));

    const int max_cols = std::max({static_cast<int>(padded), cfg.intermediate_size, cfg.q_dim()});
    const size_t q_bytes = std::max<size_t>({
        static_cast<size_t>(max_cols) * sizeof(float),
        static_cast<size_t>((max_cols + kQkK - 1) / kQkK) * sizeof(BlockQ8K),
        static_cast<size_t>((max_cols + kQk8_0 - 1) / kQk8_0) * sizeof(ActQ8_0),
        static_cast<size_t>((max_cols + kActQ2_0CBlock - 1) / kActQ2_0CBlock) * sizeof(ActQ2_0C),
    });
    q_stride = (q_bytes + 63) & ~static_cast<size_t>(63);
    q_buf = hwy::AllocateAligned<uint8_t>(B * q_stride + 64);
  }
};

}  // namespace hymt
