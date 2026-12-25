#pragma once

#include "hymt/engine.h"

namespace hymt {

struct ModelConfig : ModelInfo {
  ModelConfig() {
    architecture = "hunyuan-dense";
    num_layers = 32;
    hidden_size = 2048;
    intermediate_size = 6144;
    num_heads = 16;
    num_kv_heads = 4;
    head_dim = 128;
    vocab_size = 120818;
    max_position_embeddings = 262144;
    rope_freq_base = 11158840.0f;
  }

  float rms_norm_eps = 1e-5f;

  int q_dim() const { return num_heads * head_dim; }
  int kv_dim() const { return num_kv_heads * head_dim; }
  int kv_group_size() const { return num_heads / num_kv_heads; }
};

}  // namespace hymt
