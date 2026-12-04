#pragma once

#include "hwy/aligned_allocator.h"
#include "model/config.h"

#include <cstddef>
#include <cstdint>

namespace hymt {

// 64-byte aligned KV Cache supporting F16 or F32 storage.
// Layout: [layer][kv_head][pos][head_dim] for contiguous per-head attention reads.
class KvCache {
 public:
  void Init(const ModelConfig& cfg, int max_seq_len, bool use_fp16);
  void Reset();

  int max_seq_len() const { return max_seq_len_; }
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
    return ((static_cast<size_t>(layer) * num_kv_heads_ + kv_head) * max_seq_len_ + pos) *
           head_dim_;
  }

  int num_layers_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 0;
  int max_seq_len_ = 0;
  int current_len_ = 0;
  bool use_fp16_ = true;

  hwy::AlignedFreeUniquePtr<uint16_t[]> k_f16_;
  hwy::AlignedFreeUniquePtr<uint16_t[]> v_f16_;
  hwy::AlignedFreeUniquePtr<float[]> k_f32_;
  hwy::AlignedFreeUniquePtr<float[]> v_f32_;
};

}  // namespace hymt
