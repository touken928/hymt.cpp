#include "model/kv_cache.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cstring>

namespace hymt {

template <typename T>
hwy::AlignedFreeUniquePtr<T[]> KvCache::AllocAndCopy(const hwy::AlignedFreeUniquePtr<T[]>& src,
                                                     int new_cap,
                                                     int elem_dim) const {
  const size_t heads = static_cast<size_t>(num_layers_) * num_kv_heads_;
  auto next = hwy::AllocateAligned<T>(heads * static_cast<size_t>(new_cap) * elem_dim);
  if (current_len_ > 0 && src) {
    const size_t copy_bytes = static_cast<size_t>(current_len_) * elem_dim * sizeof(T);
    const size_t old_stride = static_cast<size_t>(capacity_) * elem_dim;
    const size_t new_stride = static_cast<size_t>(new_cap) * elem_dim;
    for (size_t i = 0; i < heads; ++i) {
      std::memcpy(next.get() + i * new_stride, src.get() + i * old_stride, copy_bytes);
    }
  }
  return next;
}

void KvCache::Init(const ModelConfig& cfg, int max_seq_len) {
  num_layers_ = cfg.num_layers;
  num_kv_heads_ = cfg.num_kv_heads;
  head_dim_ = cfg.head_dim;
  max_seq_len_ = std::max(2, max_seq_len);
  capacity_ = 0;
  current_len_ = 0;
  k_q8_.reset();
  v_q8_.reset();
  k_scale_.reset();
  v_scale_.reset();

  Reserve(std::min(kInitialCapacity, max_seq_len_));
}

void KvCache::Reallocate(int new_cap) {
  // Allocate all buffers before mutating state for strong exception safety on OOM.
  auto nk = AllocAndCopy(k_q8_, new_cap, head_dim_);
  auto nv = AllocAndCopy(v_q8_, new_cap, head_dim_);
  auto nks = AllocAndCopy(k_scale_, new_cap, 1);
  auto nvs = AllocAndCopy(v_scale_, new_cap, 1);
  k_q8_ = std::move(nk);
  v_q8_ = std::move(nv);
  k_scale_ = std::move(nks);
  v_scale_ = std::move(nvs);
  capacity_ = new_cap;
}

bool KvCache::Reserve(int required_len) {
  if (required_len <= capacity_) return true;
  if (required_len > max_seq_len_) return false;

  int new_cap = capacity_ > 0 ? capacity_ : std::min(kInitialCapacity, max_seq_len_);
  while (new_cap < required_len) {
    new_cap = (new_cap <= max_seq_len_ / 2) ? (new_cap * 2) : max_seq_len_;
  }
  Reallocate(new_cap);
  return true;
}

void KvCache::ShrinkToInitial() {
  current_len_ = 0;
  const int target = std::min(kInitialCapacity, max_seq_len_);
  if (capacity_ <= target) return;
  // Release expanded buffers before allocating smaller ones to avoid a transient peak.
  k_q8_.reset();
  v_q8_.reset();
  k_scale_.reset();
  v_scale_.reset();
  capacity_ = 0;
  Reallocate(target);
}

void KvCache::Reset() {
  current_len_ = 0;
}

void KvCache::Store(int layer, int pos, const float* k_vec, const float* v_vec) {
  for (int h = 0; h < num_kv_heads_; ++h) {
    const float* kh = k_vec + static_cast<size_t>(h) * head_dim_;
    const float* vh = v_vec + static_cast<size_t>(h) * head_dim_;
    const size_t soff = ScaleOffset(layer, h, pos);
    const size_t off = soff * head_dim_;
    k_scale_[soff] = kernels::QuantizeF32ToQ8(k_q8_.get() + off, kh, head_dim_);
    v_scale_[soff] = kernels::QuantizeF32ToQ8(v_q8_.get() + off, vh, head_dim_);
  }
}

}  // namespace hymt
