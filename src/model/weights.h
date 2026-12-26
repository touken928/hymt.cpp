#pragma once

#include "gguf/gguf_fwd.h"
#include "gguf/tensor_types.h"
#include "model/config.h"

#include <string>
#include <vector>

namespace hymt {

struct LayerWeights {
  TensorView attn_norm;
  TensorView attn_q;
  TensorView attn_k;
  TensorView attn_v;
  TensorView attn_q_norm;  // Optional per-head Q RMSNorm (present in hunyuan-dense)
  TensorView attn_k_norm;  // Optional per-head K RMSNorm (present in hunyuan-dense)
  TensorView attn_output;

  TensorView ffn_norm;
  TensorView ffn_gate;
  TensorView ffn_up;
  TensorView ffn_down;
};

struct ModelWeights {
  ModelConfig config;
  TensorView token_embd;
  TensorView output_norm;
  TensorView output;  // Tied to token_embd when output.weight is absent
  std::vector<LayerWeights> layers;

  LoadError LoadFromGguf(const GgufFile& gguf, std::string& error);
};

}  // namespace hymt
