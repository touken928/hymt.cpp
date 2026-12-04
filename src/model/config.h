#pragma once

#include <string>

namespace hymt {

struct ModelConfig {
  std::string architecture = "hunyuan-dense";
  std::string name;
  int num_layers = 32;
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int num_heads = 16;
  int num_kv_heads = 4;
  int head_dim = 128;
  int vocab_size = 120818;
  int max_position_embeddings = 262144;
  float rope_freq_base = 11158840.0f;
  float rms_norm_eps = 1e-5f;

  int q_dim() const { return num_heads * head_dim; }
  int kv_dim() const { return num_kv_heads * head_dim; }
  int kv_group_size() const { return num_heads / num_kv_heads; }
};

}  // namespace hymt
