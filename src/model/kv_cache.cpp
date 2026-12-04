#include "model/kv_cache.h"

#include "kernels/kernels.h"

#include <cstring>

namespace hymt {

void KvCache::Init(const ModelConfig& cfg, int max_seq_len, bool use_fp16) {
  num_layers_ = cfg.num_layers;
  num_kv_heads_ = cfg.num_kv_heads;
  head_dim_ = cfg.head_dim;
  max_seq_len_ = max_seq_len;
  use_fp16_ = use_fp16;
  current_len_ = 0;

  const size_t total = static_cast<size_t>(num_layers_) * num_kv_heads_ * max_seq_len_ * head_dim_;
  if (use_fp16_) {
    k_f16_ = hwy::AllocateAligned<uint16_t>(total);
    v_f16_ = hwy::AllocateAligned<uint16_t>(total);
    k_f32_.reset();
    v_f32_.reset();
  } else {
    k_f32_ = hwy::AllocateAligned<float>(total);
    v_f32_ = hwy::AllocateAligned<float>(total);
    k_f16_.reset();
    v_f16_.reset();
  }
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
