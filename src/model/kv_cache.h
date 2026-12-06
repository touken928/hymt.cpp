#pragma once

#include "hwy/aligned_allocator.h"
#include "model/config.h"

#include <cstddef>
#include <cstdint>

namespace hymt {

// 64-byte aligned KV Cache supporting F16 or F32 storage with on-demand growth.
// Layout: [layer][kv_head][pos][head_dim] with stride `capacity_` for contiguous
// per-head SIMD attention reads. Starts at min(kInitialCapacity, max_seq_len)
// and doubles on demand up to `max_seq_len`.
class KvCache {
 public:
  static constexpr int kInitialCapacity = 4096;

  void Init(const ModelConfig& cfg, int max_seq_len, bool use_fp16);
  void Reset();

  // Ensures allocated capacity >= required_len (clamped to max_seq_len_).
  // Preserves existing [0..current_len_-1] entries when growing.
  // Returns false only if required_len > max_seq_len_.
  bool Reserve(int required_len);

  int max_seq_len() const { return max_seq_len_; }
  int capacity() const { return capacity_; }
  bool use_fp16() const { return use_fp16_; }
  int current_len() const { return current_len_; }
  void set_current_len(int len) { current_len_ = len; }

  // Store one token's K and V vectors (each of size num_kv_heads * head_dim) at `pos`
  void Store(int layer, int pos, const float* k_vec, const float* v_vec);

  // Contiguous pointer to [pos=0..][head_dim] for (layer, kv_head)
  const uint16_t* KeyPtrF16(int layer, int kv_head, int pos) const {
    return k_f16_.get() + Offset(layer, kv_head, pos);
  }
  const uint16_t* ValPtrF16(int layer, int kv_head, int pos) const {
    return v_f16_.get() + Offset(layer, kv_head, pos);
  }
  const float* KeyPtrF32(int layer, int kv_head, int pos) const {
    return k_f32_.get() + Offset(layer, kv_head, pos);
  }
  const float* ValPtrF32(int layer, int kv_head, int pos) const {
    return v_f32_.get() + Offset(layer, kv_head, pos);
  }

 private:
  size_t Offset(int layer, int kv_head, int pos) const {
    return ((static_cast<size_t>(layer) * num_kv_heads_ + kv_head) * capacity_ + pos) * head_dim_;
  }

  template <typename T>
  void GrowPair(hwy::AlignedFreeUniquePtr<T[]>& k_buf,
                hwy::AlignedFreeUniquePtr<T[]>& v_buf,
                int new_cap) const;

  int num_layers_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 0;
  int max_seq_len_ = 0;
  int capacity_ = 0;
  int current_len_ = 0;
  bool use_fp16_ = true;

  hwy::AlignedFreeUniquePtr<uint16_t[]> k_f16_;
  hwy::AlignedFreeUniquePtr<uint16_t[]> v_f16_;
  hwy::AlignedFreeUniquePtr<float[]> k_f32_;
  hwy::AlignedFreeUniquePtr<float[]> v_f32_;
};

}  // namespace hymt
