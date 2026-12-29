#pragma once

#include "hwy/aligned_allocator.h"
#include "model/config.h"

#include <cstddef>
#include <cstdint>

namespace hymt {

// 64-byte aligned Q8_0 KV Cache with on-demand growth.
// Stores per-head-vector symmetric int8 quantized K/V (~33 KB/token for 32L/4KVH/128D)
// with contiguous layout [layer][kv_head][pos][head_dim] (stride `capacity_`) and
// parallel per-position float scales [layer][kv_head][pos].
class KvCache {
 public:
  static constexpr int kInitialCapacity = 4096;

  // Configure dimensions. Reserve storage before accessing any token.
  void Init(const ModelConfig& cfg, int max_seq_len);

  // Ensures allocated capacity >= required_len.
  // Preserves existing [0..current_len_-1] entries when growing.
  // Returns false on allocation failure or if required_len exceeds the limit.
  bool Reserve(int required_len);

  // Drop expanded buffers. The next Reserve starts at the initial capacity.
  void DropExpandedBuffers();

  int capacity() const { return capacity_; }
  int current_len() const { return current_len_; }
  void set_current_len(int len) { current_len_ = len; }

  // Quantize and store one token's K and V vectors (size num_kv_heads * head_dim) at `pos`.
  void Store(int layer, int pos, const float* k_vec, const float* v_vec);

  const int8_t* KeyPtr(int layer, int kv_head, int pos) const {
    return k_q8_.get() + ScaleOffset(layer, kv_head, pos) * head_dim_;
  }
  const float* KeyScale(int layer, int kv_head, int pos) const {
    return k_scale_.get() + ScaleOffset(layer, kv_head, pos);
  }
  const int8_t* ValPtr(int layer, int kv_head, int pos) const {
    return v_q8_.get() + ScaleOffset(layer, kv_head, pos) * head_dim_;
  }
  const float* ValScale(int layer, int kv_head, int pos) const {
    return v_scale_.get() + ScaleOffset(layer, kv_head, pos);
  }

 private:
  size_t ScaleOffset(int layer, int kv_head, int pos) const {
    return (static_cast<size_t>(layer) * num_kv_heads_ + kv_head) * capacity_ + pos;
  }

  template <typename T>
  hwy::AlignedFreeUniquePtr<T[]> AllocAndCopy(const hwy::AlignedFreeUniquePtr<T[]>& src,
                                              int new_cap,
                                              int elem_dim) const;
  bool Reallocate(int new_cap);
  void ResetBuffers();

  int num_layers_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 0;
  int max_seq_len_ = 0;
  int capacity_ = 0;
  int current_len_ = 0;

  hwy::AlignedFreeUniquePtr<int8_t[]> k_q8_;
  hwy::AlignedFreeUniquePtr<int8_t[]> v_q8_;
  hwy::AlignedFreeUniquePtr<float[]> k_scale_;
  hwy::AlignedFreeUniquePtr<float[]> v_scale_;
};

}  // namespace hymt
