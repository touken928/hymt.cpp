#ifndef HYMT_HPP
#define HYMT_HPP

#include "hymt/hymt.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hymt {

enum class ErrorCode : int32_t {
  Ok = HYMT_OK,
  InvalidArg = HYMT_ERR_INVALID_ARG,
  Unsupported = HYMT_ERR_UNSUPPORTED,
  Io = HYMT_ERR_IO,
  CorruptModel = HYMT_ERR_CORRUPT_MODEL,
  OutOfMemory = HYMT_ERR_OUT_OF_MEMORY,
  ContextFull = HYMT_ERR_CONTEXT_FULL,
  Cancelled = HYMT_ERR_CANCELLED,
  Internal = HYMT_ERR_INTERNAL,
};

enum class FinishReason : int32_t {
  None = HYMT_FINISH_NONE,
  Stop = HYMT_FINISH_STOP,
  Length = HYMT_FINISH_LENGTH,
  Cancelled = HYMT_FINISH_CANCELLED,
  OutOfMemory = HYMT_FINISH_OUT_OF_MEMORY,
};

// Move-only RAII wrapper for ONNX Runtime-style hymt_status_t*.
// Works cleanly under -fno-exceptions -fno-rtti.
class Status {
 public:
  Status() noexcept = default;
  explicit Status(hymt_status_t* raw) noexcept : raw_(raw) {}
  ~Status() { hymt_status_release(raw_); }

  Status(Status&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}
  Status& operator=(Status&& other) noexcept {
    if (this != &other) {
      hymt_status_release(raw_);
      raw_ = std::exchange(other.raw_, nullptr);
    }
    return *this;
  }

  Status(const Status&) = delete;
  Status& operator=(const Status&) = delete;

  static Status Ok() noexcept { return Status{}; }

  bool ok() const noexcept { return raw_ == nullptr; }
  ErrorCode code() const noexcept { return static_cast<ErrorCode>(hymt_status_code(raw_)); }
  std::string_view message() const noexcept { return hymt_status_message(raw_); }
  const char* code_name() const noexcept { return hymt_error_code_name(hymt_status_code(raw_)); }

  const hymt_status_t* raw() const noexcept { return raw_; }
  hymt_status_t* release() noexcept { return std::exchange(raw_, nullptr); }

 private:
  hymt_status_t* raw_ = nullptr;
};

// Value-or-status result type (similar to std::expected<T, Status>), safe under -fno-exceptions.
// Even on non-OK statuses (such as ErrorCode::Cancelled), partial value/stats remain inspectable.
template <typename T>
class Result {
 public:
  Result(Status status, T value = T{}) noexcept(std::is_nothrow_move_constructible_v<T>)
      : status_(std::move(status)), value_(std::move(value)) {}

  Result(Result&&) noexcept(std::is_nothrow_move_constructible_v<T>) = default;
  Result& operator=(Result&&) noexcept(std::is_nothrow_move_assignable_v<T>) = default;
  Result(const Result&) = delete;
  Result& operator=(const Result&) = delete;

  bool ok() const noexcept { return status_.ok(); }
  explicit operator bool() const noexcept { return ok(); }

  const Status& status() const noexcept { return status_; }
  ErrorCode code() const noexcept { return status_.code(); }
  std::string_view message() const noexcept { return status_.message(); }

  T& value() & noexcept { return value_; }
  const T& value() const& noexcept { return value_; }
  T&& value() && noexcept { return std::move(value_); }

  T& operator*() & noexcept { return value_; }
  const T& operator*() const& noexcept { return value_; }
  T&& operator*() && noexcept { return std::move(value_); }

  T* operator->() noexcept { return &value_; }
  const T* operator->() const noexcept { return &value_; }

  T value_or(T fallback) && noexcept(std::is_nothrow_move_constructible_v<T>) {
    return ok() ? std::move(value_) : std::move(fallback);
  }

 private:
  Status status_;
  T value_{};
};

// Move-only RAII wrapper for lock-free thread-safe cancellation tokens.
class CancelToken {
 public:
  CancelToken() noexcept = default;
  explicit CancelToken(hymt_cancel_token_t* raw) noexcept : raw_(raw) {}
  ~CancelToken() { hymt_cancel_token_destroy(raw_); }

  CancelToken(CancelToken&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}
  CancelToken& operator=(CancelToken&& other) noexcept {
    if (this != &other) {
      hymt_cancel_token_destroy(raw_);
      raw_ = std::exchange(other.raw_, nullptr);
    }
    return *this;
  }

  CancelToken(const CancelToken&) = delete;
  CancelToken& operator=(const CancelToken&) = delete;

  static Result<CancelToken> Create() noexcept {
    hymt_cancel_token_t* tok = nullptr;
    Status st(hymt_cancel_token_create(&tok));
    return {std::move(st), CancelToken(tok)};
  }

  void Cancel() noexcept { hymt_cancel_token_cancel(raw_); }
  bool IsCancelled() const noexcept { return hymt_cancel_token_is_cancelled(raw_) != 0; }
  void Reset() noexcept { hymt_cancel_token_reset(raw_); }

  explicit operator bool() const noexcept { return raw_ != nullptr; }
  hymt_cancel_token_t* raw() noexcept { return raw_; }
  const hymt_cancel_token_t* raw() const noexcept { return raw_; }

 private:
  hymt_cancel_token_t* raw_ = nullptr;
};

struct EngineOptions {
  int32_t num_threads = 0;
  int32_t max_context = 32768;
  int32_t max_batch = 8;

  hymt_engine_options_t ToC() const noexcept {
    hymt_engine_options_t out{};
    out.struct_size = static_cast<uint32_t>(sizeof(hymt_engine_options_t));
    out.num_threads = num_threads;
    out.max_context = max_context;
    out.max_batch = max_batch;
    return out;
  }
};

struct GenerateOptions {
  int32_t max_new_tokens = -1;
  float temperature = 0.0f;
  int32_t top_k = 20;
  float top_p = 0.8f;
  float repetition_penalty = 1.05f;
  uint64_t seed = 42;
  const CancelToken* cancel_token = nullptr;

  hymt_generate_options_t ToC() const noexcept {
    hymt_generate_options_t out{};
    out.struct_size = static_cast<uint32_t>(sizeof(hymt_generate_options_t));
    out.max_new_tokens = max_new_tokens;
    out.temperature = temperature;
    out.top_k = top_k;
    out.top_p = top_p;
    out.repetition_penalty = repetition_penalty;
    out.seed = seed;
    out.cancel_token = cancel_token ? cancel_token->raw() : nullptr;
    return out;
  }
};

struct GenerateStats {
  int32_t prompt_tokens = 0;
  int32_t generated_tokens = 0;
  FinishReason finish_reason = FinishReason::None;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;

  double prefill_tok_per_sec() const noexcept {
    return prefill_ms > 0.0 ? (prompt_tokens * 1000.0 / prefill_ms) : 0.0;
  }
  double decode_tok_per_sec() const noexcept {
    return decode_ms > 0.0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0;
  }

  static GenerateStats FromC(const hymt_generate_stats_t& c) noexcept {
    return {c.prompt_tokens, c.generated_tokens, static_cast<FinishReason>(c.finish_reason),
            c.prefill_ms, c.decode_ms};
  }
};

struct TextResult {
  std::string text;
  GenerateStats stats;
};

struct TokensResult {
  std::vector<int32_t> tokens;
  GenerateStats stats;
};

struct ModelInfo {
  std::string_view architecture;
  std::string_view name;
  std::string_view simd_target;
  int32_t num_layers = 0;
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  int32_t num_heads = 0;
  int32_t num_kv_heads = 0;
  int32_t head_dim = 0;
  int32_t vocab_size = 0;
  int32_t max_position_embeddings = 0;
  float rope_freq_base = 0.0f;

  static ModelInfo FromC(const hymt_model_info_t& c) noexcept {
    ModelInfo out;
    out.architecture = c.architecture ? c.architecture : "";
    out.name = c.name ? c.name : "";
    out.simd_target = c.simd_target ? c.simd_target : "";
    out.num_layers = c.num_layers;
    out.hidden_size = c.hidden_size;
    out.intermediate_size = c.intermediate_size;
    out.num_heads = c.num_heads;
    out.num_kv_heads = c.num_kv_heads;
    out.head_dim = c.head_dim;
    out.vocab_size = c.vocab_size;
    out.max_position_embeddings = c.max_position_embeddings;
    out.rope_freq_base = c.rope_freq_base;
    return out;
  }
};

namespace detail {

template <typename Fn, typename = void>
struct IsStreamCallback : std::false_type {};

template <typename Fn>
struct IsStreamCallback<
    Fn,
    std::enable_if_t<std::is_invocable_v<Fn&, std::string_view> &&
                     (std::is_void_v<std::invoke_result_t<Fn&, std::string_view>> ||
                      std::is_convertible_v<std::invoke_result_t<Fn&, std::string_view>, bool>)>>
    : std::true_type {};

template <typename Fn>
using EnableIfStream = std::enable_if_t<IsStreamCallback<std::remove_reference_t<Fn>>::value>;

template <typename Fn>
int StreamAdapter(const char* chunk, size_t len, void* user_data) {
  auto* fn = static_cast<Fn*>(user_data);
  const std::string_view piece(chunk, len);
  if constexpr (std::is_void_v<std::invoke_result_t<Fn&, std::string_view>>) {
    (*fn)(piece);
    return 1;
  } else {
    return (*fn)(piece) ? 1 : 0;
  }
}

inline std::string TakeBuffer(hymt_buffer_t& buf) {
  std::string out = buf.data ? std::string(buf.data, buf.len) : std::string{};
  hymt_buffer_free(&buf);
  return out;
}

inline std::vector<int32_t> TakeTokens(hymt_tokens_t& toks) {
  std::vector<int32_t> out;
  if (toks.data && toks.len > 0) out.assign(toks.data, toks.data + toks.len);
  hymt_tokens_free(&toks);
  return out;
}

}  // namespace detail

// Header-only C++17 RAII interface strictly built on top of the hymt/hymt.h C99 ABI.
// Thread-safe for concurrent inference calls on the same Engine instance.
class Engine {
 public:
  Engine() noexcept = default;
  explicit Engine(hymt_engine_t* raw) noexcept : raw_(raw) {}
  ~Engine() { hymt_engine_destroy(raw_); }

  Engine(Engine&& other) noexcept : raw_(std::exchange(other.raw_, nullptr)) {}
  Engine& operator=(Engine&& other) noexcept {
    if (this != &other) {
      hymt_engine_destroy(raw_);
      raw_ = std::exchange(other.raw_, nullptr);
    }
    return *this;
  }

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  static Result<Engine> Load(std::string_view gguf_path, const EngineOptions& opts = {}) {
    const std::string path(gguf_path);
    const hymt_engine_options_t c_opts = opts.ToC();
    hymt_engine_t* handle = nullptr;
    Status st(hymt_engine_load(path.c_str(), &c_opts, &handle));
    return {std::move(st), Engine(handle)};
  }

  explicit operator bool() const noexcept { return raw_ != nullptr; }
  hymt_engine_t* raw() const noexcept { return raw_; }

  // --- Translation ---

  Result<TextResult> Translate(std::string_view text, std::string_view target_lang,
                               const GenerateOptions& opts = {}) const {
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_buffer_t buf{};
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_translate(raw_, text.data(), text.size(), target_lang.data(), target_lang.size(),
                             &c_opts, nullptr, nullptr, &buf, &c_stats));
    return {std::move(st), {detail::TakeBuffer(buf), GenerateStats::FromC(c_stats)}};
  }

  // Streaming callback may return `void` (always continue) or `bool` (`false` cancels).
  template <typename StreamFn, typename = detail::EnableIfStream<StreamFn>>
  Result<GenerateStats> Translate(std::string_view text, std::string_view target_lang,
                                  StreamFn&& on_chunk, const GenerateOptions& opts = {}) const {
    using Fn = std::remove_reference_t<StreamFn>;
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_translate(raw_, text.data(), text.size(), target_lang.data(), target_lang.size(),
                             &c_opts, &detail::StreamAdapter<Fn>, &on_chunk, nullptr, &c_stats));
    return {std::move(st), GenerateStats::FromC(c_stats)};
  }

  // --- Chat ---

  Result<TextResult> Chat(std::string_view user_prompt, const GenerateOptions& opts = {}) const {
    return Chat(user_prompt, std::string_view{}, opts);
  }

  Result<TextResult> Chat(std::string_view user_prompt, std::string_view system_prompt,
                          const GenerateOptions& opts = {}) const {
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_buffer_t buf{};
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_chat(raw_, user_prompt.data(), user_prompt.size(),
                        system_prompt.empty() ? nullptr : system_prompt.data(),
                        system_prompt.size(), &c_opts, nullptr, nullptr, &buf, &c_stats));
    return {std::move(st), {detail::TakeBuffer(buf), GenerateStats::FromC(c_stats)}};
  }

  template <typename StreamFn, typename = detail::EnableIfStream<StreamFn>>
  Result<GenerateStats> Chat(std::string_view user_prompt, StreamFn&& on_chunk,
                             const GenerateOptions& opts = {}) const {
    return Chat(user_prompt, std::string_view{}, std::forward<StreamFn>(on_chunk), opts);
  }

  template <typename StreamFn, typename = detail::EnableIfStream<StreamFn>>
  Result<GenerateStats> Chat(std::string_view user_prompt, std::string_view system_prompt,
                             StreamFn&& on_chunk, const GenerateOptions& opts = {}) const {
    using Fn = std::remove_reference_t<StreamFn>;
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_chat(raw_, user_prompt.data(), user_prompt.size(),
                        system_prompt.empty() ? nullptr : system_prompt.data(),
                        system_prompt.size(), &c_opts, &detail::StreamAdapter<Fn>, &on_chunk,
                        nullptr, &c_stats));
    return {std::move(st), GenerateStats::FromC(c_stats)};
  }

  // --- Token-level Generation ---

  Result<TokensResult> GenerateTokens(const int32_t* prompt_tokens, size_t prompt_len,
                                      const GenerateOptions& opts = {}) const {
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_tokens_t toks{};
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_generate_tokens(raw_, prompt_tokens, prompt_len, &c_opts, nullptr, nullptr,
                                   &toks, &c_stats));
    return {std::move(st), {detail::TakeTokens(toks), GenerateStats::FromC(c_stats)}};
  }

  Result<TokensResult> GenerateTokens(const std::vector<int32_t>& prompt_tokens,
                                      const GenerateOptions& opts = {}) const {
    return GenerateTokens(prompt_tokens.data(), prompt_tokens.size(), opts);
  }

  template <typename StreamFn, typename = detail::EnableIfStream<StreamFn>>
  Result<GenerateStats> GenerateTokens(const int32_t* prompt_tokens, size_t prompt_len,
                                       StreamFn&& on_chunk,
                                       const GenerateOptions& opts = {}) const {
    using Fn = std::remove_reference_t<StreamFn>;
    const hymt_generate_options_t c_opts = opts.ToC();
    hymt_generate_stats_t c_stats = HYMT_GENERATE_STATS_INIT;
    Status st(hymt_generate_tokens(raw_, prompt_tokens, prompt_len, &c_opts,
                                   &detail::StreamAdapter<Fn>, &on_chunk, nullptr, &c_stats));
    return {std::move(st), GenerateStats::FromC(c_stats)};
  }

  template <typename StreamFn, typename = detail::EnableIfStream<StreamFn>>
  Result<GenerateStats> GenerateTokens(const std::vector<int32_t>& prompt_tokens,
                                       StreamFn&& on_chunk,
                                       const GenerateOptions& opts = {}) const {
    return GenerateTokens(prompt_tokens.data(), prompt_tokens.size(),
                          std::forward<StreamFn>(on_chunk), opts);
  }

  // --- Metadata & Tokenizer ---

  ModelInfo Info() const noexcept {
    hymt_model_info_t c_info = HYMT_MODEL_INFO_INIT;
    Status st(hymt_engine_info(raw_, &c_info));
    return st.ok() ? ModelInfo::FromC(c_info) : ModelInfo{};
  }

  std::string_view SimdTargetName() const noexcept { return hymt_simd_target_name(raw_); }
  static std::string_view ActiveSimdTargetName() noexcept { return hymt_simd_target_name(nullptr); }

  Result<std::vector<int32_t>> Encode(std::string_view text, bool parse_special = true) const {
    hymt_tokens_t toks{};
    Status st(hymt_encode(raw_, text.data(), text.size(), parse_special ? 1 : 0, &toks));
    return {std::move(st), detail::TakeTokens(toks)};
  }

  Result<std::string> Decode(const int32_t* tokens, size_t len) const {
    hymt_buffer_t buf{};
    Status st(hymt_decode(raw_, tokens, len, &buf));
    return {std::move(st), detail::TakeBuffer(buf)};
  }

  Result<std::string> Decode(const std::vector<int32_t>& tokens) const {
    return Decode(tokens.data(), tokens.size());
  }

  // Zero-copy borrowed lookup valid for the lifetime of this Engine.
  std::string_view DecodeToken(int32_t token_id) const noexcept {
    const char* ptr = nullptr;
    size_t len = 0;
    Status st(hymt_decode_token(raw_, token_id, &ptr, &len));
    return (st.ok() && ptr) ? std::string_view(ptr, len) : std::string_view{};
  }

 private:
  hymt_engine_t* raw_ = nullptr;
};

}  // namespace hymt

#endif  // HYMT_HPP
