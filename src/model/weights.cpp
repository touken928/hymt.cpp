#include "model/weights.h"

#include <string>

namespace hymt {

namespace {

bool RequireTensor(const GgufFile& gguf, const std::string& name, TensorView& out,
                   std::string* out_error) {
  const TensorView* tv = gguf.FindTensor(name);
  if (!tv || !tv->Valid()) {
    if (out_error) *out_error = "Missing required GGUF tensor: " + name;
    return false;
  }
  out = *tv;
  return true;
}

}  // namespace

bool ModelWeights::LoadFromGguf(const GgufFile& gguf, std::string* out_error) {
  config = ModelConfig{};
  config.architecture = gguf.GetString("general.architecture", config.architecture);
  config.name = gguf.GetString("general.name", "Hy-MT");

  const std::string p = config.architecture + ".";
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
    if (out_error) *out_error = "Invalid attention head counts in GGUF";
    return false;
  }
  config.head_dim = dimension("attention.key_length", config.hidden_size / config.num_heads);
  config.max_position_embeddings = dimension("context_length", config.max_position_embeddings);
  config.rope_freq_base = gguf.GetFloat(p + "rope.freq_base", config.rope_freq_base);
  config.rms_norm_eps = gguf.GetFloat(p + "attention.layer_norm_rms_epsilon", config.rms_norm_eps);

  if (!RequireTensor(gguf, "token_embd.weight", token_embd, out_error)) return false;
  if (!RequireTensor(gguf, "output_norm.weight", output_norm, out_error)) return false;

  config.vocab_size = static_cast<int>(token_embd.rows);

  if (const TensorView* out_w = gguf.FindTensor("output.weight"); out_w && out_w->Valid()) {
    output = *out_w;
  } else {
    // Tied word embeddings (standard for Hy-MT2 & Hy-MT3 1.8B)
    output = token_embd;
  }

  if (output.cols != static_cast<uint64_t>(config.hidden_size) || output.rows != token_embd.rows) {
    if (out_error) *out_error = "LM head shape does not match hidden size and vocabulary";
    return false;
  }
  if (output.type == GgmlType::BF16 || output.type == GgmlType::Q8_K) {
    if (out_error) *out_error = std::string("Unsupported LM head type: ") + GgmlTypeName(output.type);
    return false;
  }

  layers.clear();
  layers.resize(static_cast<size_t>(config.num_layers));

  for (int l = 0; l < config.num_layers; ++l) {
    const std::string lp = "blk." + std::to_string(l) + ".";
    LayerWeights& lw = layers[static_cast<size_t>(l)];

    if (!RequireTensor(gguf, lp + "attn_norm.weight", lw.attn_norm, out_error)) return false;
    if (!RequireTensor(gguf, lp + "attn_q.weight", lw.attn_q, out_error)) return false;
    if (!RequireTensor(gguf, lp + "attn_k.weight", lw.attn_k, out_error)) return false;
    if (!RequireTensor(gguf, lp + "attn_v.weight", lw.attn_v, out_error)) return false;
    if (!RequireTensor(gguf, lp + "attn_output.weight", lw.attn_output, out_error)) return false;

    if (const TensorView* qn = gguf.FindTensor(lp + "attn_q_norm.weight")) lw.attn_q_norm = *qn;
    if (const TensorView* kn = gguf.FindTensor(lp + "attn_k_norm.weight")) lw.attn_k_norm = *kn;

    if (!RequireTensor(gguf, lp + "ffn_norm.weight", lw.ffn_norm, out_error)) return false;
    if (!RequireTensor(gguf, lp + "ffn_gate.weight", lw.ffn_gate, out_error)) return false;
    if (!RequireTensor(gguf, lp + "ffn_up.weight", lw.ffn_up, out_error)) return false;
    if (!RequireTensor(gguf, lp + "ffn_down.weight", lw.ffn_down, out_error)) return false;
  }

  return true;
}

}  // namespace hymt
