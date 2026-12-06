#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace hymt {

struct EngineOptions {
  int num_threads = 0;      // 0 = auto-detect physical/logical cores
  int max_context = 32768;  // Max Q8_0 KV cache sequence length per session (grows on demand from 4096)
};

struct GenerateOptions {
  int max_new_tokens = 512;
  float temperature = 0.0f;         // 0.0 = greedy decoding
  int top_k = 20;
  float top_p = 0.8f;
  float repetition_penalty = 1.05f;
  uint64_t seed = 42;
};

struct GenerateStats {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;

  double prefill_tok_per_sec() const {
    return prefill_ms > 0.0 ? (prompt_tokens * 1000.0 / prefill_ms) : 0.0;
  }
  double decode_tok_per_sec() const {
    return decode_ms > 0.0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0;
  }
};

struct ModelInfo {
  std::string architecture;
  std::string name;
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int vocab_size = 0;
  int max_position_embeddings = 0;
  float rope_freq_base = 0.0f;
};

// Forward-declared opaque session (holds mutable KV cache & scratchpad)
class Session {
 public:
  ~Session();
  Session(Session&&) noexcept;
  Session& operator=(Session&&) noexcept;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // Reset KV cache for a fresh translation/generation
  void Reset();

  // Release expanded KV/attention buffers back to initial capacity (4096) and clear state
  void ShrinkToFit();

  // Translate source text into target_lang (e.g., "English", "Chinese", "Japanese")
  // using the standard Hy-MT prompt template.
  std::string Translate(const std::string& text,
                        const std::string& target_lang,
                        const GenerateOptions& gen_opts = {},
                        std::function<bool(const std::string&)> stream_cb = nullptr,
                        GenerateStats* out_stats = nullptr);

  // Raw chat generation (user prompt wrapped with Hy-MT chat template)
  std::string Chat(const std::string& user_prompt,
                   const std::string& system_prompt = "",
                   const GenerateOptions& gen_opts = {},
                   std::function<bool(const std::string&)> stream_cb = nullptr,
                   GenerateStats* out_stats = nullptr);

  // Low-level generation from pre-tokenized prompt IDs
  std::vector<int32_t> GenerateTokens(const std::vector<int32_t>& prompt_tokens,
                                      const GenerateOptions& gen_opts = {},
                                      std::function<bool(const std::string&)> stream_cb = nullptr,
                                      GenerateStats* out_stats = nullptr);

 private:
  friend class Engine;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit Session(std::unique_ptr<Impl> impl);
};

// Shared, thread-safe read-only model + tokenizer + thread pool handle
class Engine {
 public:
  ~Engine();
  Engine(Engine&&) noexcept;
  Engine& operator=(Engine&&) noexcept;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Load a GGUF model (zero-copy mmap)
  static std::unique_ptr<Engine> Load(const std::string& gguf_path,
                                      const EngineOptions& opts = {},
                                      std::string* out_error = nullptr);

  // Create an independent inference session (each holds its own KV cache & scratchpad)
  std::unique_ptr<Session> CreateSession(int max_context = 0) const;

  const ModelInfo& Info() const;
  std::string SimdTargetName() const;

  // Expose tokenizer utilities for debugging/testing
  std::vector<int32_t> Encode(const std::string& text, bool parse_special = true) const;
  std::string Decode(const std::vector<int32_t>& tokens) const;
  std::string DecodeToken(int32_t token_id) const;

 private:
  friend class Session;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit Engine(std::unique_ptr<Impl> impl);
};

}  // namespace hymt
