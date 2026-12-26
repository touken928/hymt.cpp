#include "model/weights.h"

#include "gguf/gguf_parser.h"
#include <string>

namespace hymt {

namespace {

bool RequireTensor(const GgufFile& gguf, const std::string& name, TensorView& out,
                   std::string& error) {
  const TensorView* tv = gguf.FindTensor(name);
  if (!tv || !tv->Valid()) {
    error = "Missing required GGUF tensor: " + name;
    return false;
  }
  out = *tv;
  return true;
}

}  // namespace

LoadError ModelWeights::LoadFromGguf(const GgufFile& gguf, std::string& error) {
  config = ModelConfig{};
  const std::string p = gguf.GetString("general.architecture", "hunyuan-dense") + ".";
  auto dimension = [&](const char* key, int fallback) {
    return static_cast<int>(gguf.GetUInt(p + key, fallback));
  };
  config.num_layers = dimension("block_count", config.num_layers);
  config.hidden_size = dimension("embedding_length", config.hidden_size);
  config.intermediate_size = dimension("feed_forward_length", config.intermediate_size);
  config.num_heads = dimension("attention.head_count", config.num_heads);
  config.num_kv_heads = dimension("attention.head_count_kv", config.num_kv_heads);
  if (config.num_heads <= 0 || config.num_kv_heads <= 0 ||
      config.num_heads % config.num_kv_heads != 0) {
    error = "Invalid attention head counts in GGUF";
    return LoadError::CorruptModel;
  }
  config.head_dim = dimension("attention.key_length", config.hidden_size / config.num_heads);
  config.max_position_embeddings = dimension("context_length", config.max_position_embeddings);
  config.rope_freq_base = gguf.GetFloat(p + "rope.freq_base", config.rope_freq_base);
  config.rms_norm_eps = gguf.GetFloat(p + "attention.layer_norm_rms_epsilon", config.rms_norm_eps);

  if (!RequireTensor(gguf, "token_embd.weight", token_embd, error)) return LoadError::CorruptModel;
  if (!RequireTensor(gguf, "output_norm.weight", output_norm, error)) return LoadError::CorruptModel;

  config.vocab_size = static_cast<int>(token_embd.rows);

  if (const TensorView* out_w = gguf.FindTensor("output.weight"); out_w && out_w->Valid()) {
    output = *out_w;
  } else {
    // Tied word embeddings (standard for Hy-MT2 & Hy-MT3 1.8B)
    output = token_embd;
  }

  if (output.cols != static_cast<uint64_t>(config.hidden_size) || output.rows != token_embd.rows) {
    error = "LM head shape does not match hidden size and vocabulary";
    return LoadError::CorruptModel;
  }
  if (output.type == GgmlType::BF16 || output.type == GgmlType::Q8_K) {
    error = std::string("Unsupported LM head type: ") + FormatOf(output.type).name;
    return LoadError::Unsupported;
  }

  layers.clear();
  if (config.num_layers <= 0) {
    error = "Invalid transformer block count";
    return LoadError::CorruptModel;
  }

  for (int l = 0; l < config.num_layers; ++l) {
    const std::string lp = "blk." + std::to_string(l) + ".";
    LayerWeights& lw = layers.emplace_back();

    auto require = [&](const char* name, TensorView& tensor) {
      return RequireTensor(gguf, lp + name, tensor, error);
    };
    if (!require("attn_norm.weight", lw.attn_norm) ||
        !require("attn_q.weight", lw.attn_q) ||
        !require("attn_k.weight", lw.attn_k) ||
        !require("attn_v.weight", lw.attn_v) ||
        !require("attn_output.weight", lw.attn_output) ||
        !require("ffn_norm.weight", lw.ffn_norm) ||
        !require("ffn_gate.weight", lw.ffn_gate) ||
        !require("ffn_up.weight", lw.ffn_up) ||
        !require("ffn_down.weight", lw.ffn_down)) {
      return LoadError::CorruptModel;
    }
    if (const auto* qn = gguf.FindTensor(lp + "attn_q_norm.weight")) lw.attn_q_norm = *qn;
    if (const auto* kn = gguf.FindTensor(lp + "attn_k_norm.weight")) lw.attn_k_norm = *kn;
  }

  return LoadError::None;
}

}  // namespace hymt
