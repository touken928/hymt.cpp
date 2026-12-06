#include "model/kv_cache.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cstring>

namespace hymt {

template <typename T>
void KvCache::GrowPair(hwy::AlignedFreeUniquePtr<T[]>& k_buf,
                       hwy::AlignedFreeUniquePtr<T[]>& v_buf,
                       int new_cap) const {
  const size_t heads = static_cast<size_t>(num_layers_) * num_kv_heads_;
  const size_t total = heads * static_cast<size_t>(new_cap) * head_dim_;
  // Allocate both buffers before mutating state for strong exception safety on OOM.
  auto next_k = hwy::AllocateAligned<T>(total);
  auto next_v = hwy::AllocateAligned<T>(total);

  if (current_len_ > 0 && k_buf && v_buf) {
    const size_t copy_bytes = static_cast<size_t>(current_len_) * head_dim_ * sizeof(T);
    const size_t old_stride = static_cast<size_t>(capacity_) * head_dim_;
    const size_t new_stride = static_cast<size_t>(new_cap) * head_dim_;
    for (size_t i = 0; i < heads; ++i) {
      std::memcpy(next_k.get() + i * new_stride, k_buf.get() + i * old_stride, copy_bytes);
      std::memcpy(next_v.get() + i * new_stride, v_buf.get() + i * old_stride, copy_bytes);
    }
  }
  k_buf = std::move(next_k);
  v_buf = std::move(next_v);
}

void KvCache::Init(const ModelConfig& cfg, int max_seq_len, bool use_fp16) {
  num_layers_ = cfg.num_layers;
  num_kv_heads_ = cfg.num_kv_heads;
  head_dim_ = cfg.head_dim;
  max_seq_len_ = std::max(2, max_seq_len);
  capacity_ = 0;
  current_len_ = 0;
  use_fp16_ = use_fp16;
  k_f16_.reset();
  v_f16_.reset();
  k_f32_.reset();
  v_f32_.reset();

  Reserve(std::min(kInitialCapacity, max_seq_len_));
}

bool KvCache::Reserve(int required_len) {
  if (required_len <= capacity_) return true;
  if (required_len > max_seq_len_) return false;

  int new_cap = capacity_ > 0 ? capacity_ : std::min(kInitialCapacity, max_seq_len_);
  while (new_cap < required_len) {
    new_cap = (new_cap <= max_seq_len_ / 2) ? (new_cap * 2) : max_seq_len_;
  }

  if (use_fp16_) {
    GrowPair(k_f16_, v_f16_, new_cap);
  } else {
    GrowPair(k_f32_, v_f32_, new_cap);
  }
  capacity_ = new_cap;
  return true;
}

void KvCache::Reset() {
  current_len_ = 0;
}

void KvCache::Store(int layer, int pos, const float* k_vec, const float* v_vec) {
  for (int h = 0; h < num_kv_heads_; ++h) {
    const float* kh = k_vec + static_cast<size_t>(h) * head_dim_;
    const float* vh = v_vec + static_cast<size_t>(h) * head_dim_;
    const size_t off = Offset(layer, h, pos);
    if (use_fp16_) {
      kernels::ConvertF32ToF16(k_f16_.get() + off, kh, head_dim_);
      kernels::ConvertF32ToF16(v_f16_.get() + off, vh, head_dim_);
    } else {
      std::memcpy(k_f32_.get() + off, kh, static_cast<size_t>(head_dim_) * sizeof(float));
      std::memcpy(v_f32_.get() + off, vh, static_cast<size_t>(head_dim_) * sizeof(float));
    }
  }
}

}  // namespace hymt
