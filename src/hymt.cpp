#include "hymt/hymt.h"

#include "engine/engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

struct hymt_status {
  hymt_error_code_t code;
  const char* message;
  bool owned;
};

struct hymt_cancel_token {
  std::shared_ptr<std::atomic<bool>> flag;
};

struct hymt_engine {
  std::unique_ptr<hymt::EngineImpl> impl;
};

namespace {

// Static fallback so status allocation never fails into a false-positive NULL (HYMT_OK).
hymt_status kOomStatus{HYMT_ERR_OUT_OF_MEMORY, "Out of memory", false};

hymt_status_t* MakeStatus(hymt_error_code_t code, std::string_view msg) {
  const size_t total = sizeof(hymt_status) + msg.size() + 1;
  auto* raw = static_cast<char*>(std::malloc(total));
  if (!raw) return &kOomStatus;
  auto* st = reinterpret_cast<hymt_status*>(raw);
  char* msg_buf = raw + sizeof(hymt_status);
  if (!msg.empty()) std::memcpy(msg_buf, msg.data(), msg.size());
  msg_buf[msg.size()] = '\0';
  st->code = code;
  st->message = msg_buf;
  st->owned = true;
  return st;
}

template <typename T>
hymt_status_t* ReadInputStruct(const T* src, T& dst, const char* name) {
  if (!src) return nullptr;
  const uint32_t sz = src->struct_size;
  if (sz < sizeof(uint32_t)) {
    return MakeStatus(HYMT_ERR_INVALID_ARG,
                      std::string(name) + ": struct_size must be initialized");
  }
  if (sz > sizeof(T)) {
    const auto* extra = reinterpret_cast<const uint8_t*>(src) + sizeof(T);
    for (size_t i = 0; i < sz - sizeof(T); ++i) {
      if (extra[i] != 0) {
        return MakeStatus(HYMT_ERR_UNSUPPORTED,
                          std::string(name) + ": unsupported non-zero trailing fields");
      }
    }
  }
  std::memcpy(&dst, src, std::min<size_t>(sz, sizeof(T)));
  dst.struct_size = static_cast<uint32_t>(sizeof(T));
  return nullptr;
}

template <typename T>
hymt_status_t* ValidateOutputStruct(const T* dst, const char* name) {
  if (!dst) return nullptr;
  if (dst->struct_size < sizeof(uint32_t)) {
    return MakeStatus(HYMT_ERR_INVALID_ARG,
                      std::string(name) + ": struct_size must be initialized");
  }
  return nullptr;
}

template <typename T>
void WriteOutputStruct(T* dst, const T& src) {
  if (!dst) return;
  const size_t copy_bytes = std::min<size_t>(dst->struct_size, sizeof(T));
  std::memcpy(dst, &src, copy_bytes);
  dst->struct_size = static_cast<uint32_t>(copy_bytes);
}

hymt_status_t* ResolveString(const char* data, size_t len, bool allow_null_as_empty,
                             const char* arg_name, std::string_view& out) {
  if (!data) {
    if (allow_null_as_empty && (len == 0 || len == HYMT_NTS)) {
      out = {};
      return nullptr;
    }
    if (len == 0) {
      out = {};
      return nullptr;
    }
    return MakeStatus(HYMT_ERR_INVALID_ARG, std::string(arg_name) + " must not be NULL");
  }
  out = std::string_view(data, len == HYMT_NTS ? std::strlen(data) : len);
  return nullptr;
}

hymt_status_t* AssignBuffer(hymt_buffer_t* out, std::string_view src) {
  if (!out) return nullptr;
  auto* buf = static_cast<char*>(std::malloc(src.size() + 1));
  if (!buf) return &kOomStatus;
  if (!src.empty()) std::memcpy(buf, src.data(), src.size());
  buf[src.size()] = '\0';
  out->data = buf;
  out->len = src.size();
  return nullptr;
}

hymt_status_t* AssignTokens(hymt_tokens_t* out, const std::vector<int32_t>& src) {
  if (!out) return nullptr;
  if (src.empty()) {
    out->data = nullptr;
    out->len = 0;
    return nullptr;
  }
  const size_t bytes = src.size() * sizeof(int32_t);
  auto* buf = static_cast<int32_t*>(std::malloc(bytes));
  if (!buf) return &kOomStatus;
  std::memcpy(buf, src.data(), bytes);
  out->data = buf;
  out->len = src.size();
  return nullptr;
}

hymt_finish_reason_t ToFinishReason(hymt::RequestFinishReason r) {
  switch (r) {
    case hymt::RequestFinishReason::Stop: return HYMT_FINISH_STOP;
    case hymt::RequestFinishReason::Length: return HYMT_FINISH_LENGTH;
    case hymt::RequestFinishReason::Cancelled: return HYMT_FINISH_CANCELLED;
    case hymt::RequestFinishReason::OutOfMemory: return HYMT_FINISH_OUT_OF_MEMORY;
    default: return HYMT_FINISH_NONE;
  }
}

hymt_generate_stats_t ToCStats(const hymt::RequestStats& st) {
  hymt_generate_stats_t out{};
  out.struct_size = static_cast<uint32_t>(sizeof(hymt_generate_stats_t));
  out.prompt_tokens = st.prompt_tokens;
  out.generated_tokens = st.generated_tokens;
  out.finish_reason = ToFinishReason(st.finish_reason);
  out.prefill_ms = st.prefill_ms;
  out.decode_ms = st.decode_ms;
  return out;
}

hymt_status_t* ParseGenerateOptions(const hymt_generate_options_t* raw,
                                    hymt::SamplingParams& out_params,
                                    std::shared_ptr<std::atomic<bool>>& out_cancel) {
  hymt_generate_options_t opts = hymt_generate_options_default();
  if (auto* st = ReadInputStruct(raw, opts, "gen_opts")) return st;

  if (opts.max_new_tokens < -1) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gen_opts.max_new_tokens must be >= -1");
  }
  if (std::isnan(opts.temperature) || opts.temperature < 0.0f) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gen_opts.temperature must be >= 0");
  }
  if (opts.top_k < 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gen_opts.top_k must be >= 0");
  }
  if (std::isnan(opts.top_p) || opts.top_p <= 0.0f || opts.top_p > 1.0f) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gen_opts.top_p must be in (0, 1]");
  }
  if (std::isnan(opts.repetition_penalty) || opts.repetition_penalty <= 0.0f) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gen_opts.repetition_penalty must be > 0");
  }

  out_params.max_new_tokens = opts.max_new_tokens;
  out_params.temperature = opts.temperature;
  out_params.top_k = opts.top_k;
  out_params.top_p = opts.top_p;
  out_params.repetition_penalty = opts.repetition_penalty;
  out_params.seed = opts.seed;
  out_cancel = opts.cancel_token ? opts.cancel_token->flag : nullptr;
  return nullptr;
}

hymt_status_t* OutcomeToStatus(hymt::RequestOutcome outcome) {
  switch (outcome) {
    case hymt::RequestOutcome::Ok: return nullptr;
    case hymt::RequestOutcome::InvalidArg:
      return MakeStatus(HYMT_ERR_INVALID_ARG, "Prompt must not be empty");
    case hymt::RequestOutcome::ContextFull:
      return MakeStatus(HYMT_ERR_CONTEXT_FULL, "Prompt exceeds available context budget");
    case hymt::RequestOutcome::Cancelled:
      return MakeStatus(HYMT_ERR_CANCELLED, "Generation cancelled");
    case hymt::RequestOutcome::OutOfMemory:
      return MakeStatus(HYMT_ERR_OUT_OF_MEMORY, "Failed to reserve KV cache memory");
  }
  return MakeStatus(HYMT_ERR_INTERNAL, "Unknown request outcome");
}

struct CStreamCtx {
  hymt_stream_cb cb;
  void* user_data;
};

bool CStreamThunk(std::string_view chunk, void* ud) {
  const auto* ctx = static_cast<const CStreamCtx*>(ud);
  return ctx->cb(chunk.data(), chunk.size(), ctx->user_data) != 0;
}

}  // namespace

extern "C" {

uint32_t hymt_abi_version(void) {
  return HYMT_ABI_VERSION;
}

hymt_error_code_t hymt_status_code(const hymt_status_t* status) {
  return status ? status->code : HYMT_OK;
}

const char* hymt_status_message(const hymt_status_t* status) {
  return (status && status->message) ? status->message : "";
}

void hymt_status_release(hymt_status_t* status) {
  if (!status || !status->owned) return;
  std::free(status);
}

const char* hymt_error_code_name(hymt_error_code_t code) {
  switch (code) {
    case HYMT_OK: return "HYMT_OK";
    case HYMT_ERR_INVALID_ARG: return "HYMT_ERR_INVALID_ARG";
    case HYMT_ERR_UNSUPPORTED: return "HYMT_ERR_UNSUPPORTED";
    case HYMT_ERR_IO: return "HYMT_ERR_IO";
    case HYMT_ERR_CORRUPT_MODEL: return "HYMT_ERR_CORRUPT_MODEL";
    case HYMT_ERR_OUT_OF_MEMORY: return "HYMT_ERR_OUT_OF_MEMORY";
    case HYMT_ERR_CONTEXT_FULL: return "HYMT_ERR_CONTEXT_FULL";
    case HYMT_ERR_CANCELLED: return "HYMT_ERR_CANCELLED";
    case HYMT_ERR_INTERNAL: return "HYMT_ERR_INTERNAL";
  }
  return "HYMT_ERR_UNKNOWN";
}

hymt_engine_options_t hymt_engine_options_default(void) {
  const hymt::EngineConfig def{};
  hymt_engine_options_t opts{};
  opts.struct_size = static_cast<uint32_t>(sizeof(hymt_engine_options_t));
  opts.num_threads = def.num_threads;
  opts.max_context = def.max_context;
  opts.max_batch = def.max_batch;
  return opts;
}

hymt_generate_options_t hymt_generate_options_default(void) {
  const hymt::SamplingParams def{};
  hymt_generate_options_t opts{};
  opts.struct_size = static_cast<uint32_t>(sizeof(hymt_generate_options_t));
  opts.max_new_tokens = def.max_new_tokens;
  opts.temperature = def.temperature;
  opts.top_k = def.top_k;
  opts.top_p = def.top_p;
  opts.repetition_penalty = def.repetition_penalty;
  opts.seed = def.seed;
  opts.cancel_token = nullptr;
  return opts;
}

hymt_status_t* hymt_cancel_token_create(hymt_cancel_token_t** out_token) {
  if (!out_token) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_token must not be NULL");
  }
  *out_token = nullptr;
  auto* tok = new (std::nothrow) hymt_cancel_token();
  if (!tok) return &kOomStatus;
  tok->flag = std::make_shared<std::atomic<bool>>(false);
  *out_token = tok;
  return nullptr;
}

void hymt_cancel_token_cancel(hymt_cancel_token_t* token) {
  if (token && token->flag) token->flag->store(true, std::memory_order_relaxed);
}

int hymt_cancel_token_is_cancelled(const hymt_cancel_token_t* token) {
  return (token && token->flag && token->flag->load(std::memory_order_relaxed)) ? 1 : 0;
}

void hymt_cancel_token_reset(hymt_cancel_token_t* token) {
  if (token && token->flag) token->flag->store(false, std::memory_order_relaxed);
}

void hymt_cancel_token_destroy(hymt_cancel_token_t* token) {
  delete token;
}

hymt_status_t* hymt_engine_load(const char* gguf_path,
                                const hymt_engine_options_t* opts,
                                hymt_engine_t** out_engine) {
  if (!out_engine) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_engine must not be NULL");
  }
  *out_engine = nullptr;
  if (!gguf_path || gguf_path[0] == '\0') {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "gguf_path must not be NULL or empty");
  }

  hymt_engine_options_t parsed = hymt_engine_options_default();
  if (auto* st = ReadInputStruct(opts, parsed, "opts")) return st;
  if (parsed.num_threads < 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "opts.num_threads must be >= 0");
  }
  if (parsed.max_context < 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "opts.max_context must be >= 0");
  }
  if (parsed.max_batch < 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "opts.max_batch must be >= 0");
  }

  hymt::EngineConfig cfg;
  cfg.num_threads = parsed.num_threads;
  cfg.max_context = parsed.max_context;
  cfg.max_batch = parsed.max_batch;

  hymt::LoadErrorKind kind = hymt::LoadErrorKind::None;
  std::string err;
  auto impl = hymt::EngineImpl::Load(gguf_path, cfg, &kind, &err);
  if (!impl) {
    const hymt_error_code_t code =
        (kind == hymt::LoadErrorKind::Io) ? HYMT_ERR_IO : HYMT_ERR_CORRUPT_MODEL;
    return MakeStatus(code, err.empty() ? "Failed to load GGUF model" : err);
  }

  auto* handle = new (std::nothrow) hymt_engine{std::move(impl)};
  if (!handle) return &kOomStatus;
  *out_engine = handle;
  return nullptr;
}

void hymt_engine_destroy(hymt_engine_t* engine) {
  delete engine;
}

hymt_status_t* hymt_translate(const hymt_engine_t* engine,
                              const char* text, size_t text_len,
                              const char* target_lang, size_t target_lang_len,
                              const hymt_generate_options_t* gen_opts,
                              hymt_stream_cb stream_cb, void* user_data,
                              hymt_buffer_t* out_text,
                              hymt_generate_stats_t* out_stats) {
  if (out_text) *out_text = hymt_buffer_t{nullptr, 0};
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (auto* st = ValidateOutputStruct(out_stats, "out_stats")) return st;

  std::string_view src_view;
  if (auto* st = ResolveString(text, text_len, false, "text", src_view)) return st;
  std::string_view lang_view;
  if (auto* st = ResolveString(target_lang, target_lang_len, false, "target_lang", lang_view)) {
    return st;
  }
  if (lang_view.empty()) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "target_lang must not be empty");
  }

  hymt::SamplingParams params;
  std::shared_ptr<std::atomic<bool>> cancel_flag;
  if (auto* st = ParseGenerateOptions(gen_opts, params, cancel_flag)) return st;

  CStreamCtx cb_ctx{stream_cb, user_data};
  std::string result;
  hymt::RequestStats stats;
  const hymt::RequestOutcome outcome = engine->impl->Translate(
      src_view, lang_view, params, std::move(cancel_flag),
      stream_cb ? &CStreamThunk : nullptr, stream_cb ? &cb_ctx : nullptr,
      out_text ? &result : nullptr, out_stats ? &stats : nullptr);

  if (out_stats) WriteOutputStruct(out_stats, ToCStats(stats));
  if (out_text && (outcome == hymt::RequestOutcome::Ok || !result.empty())) {
    if (auto* st = AssignBuffer(out_text, result)) return st;
  }
  return OutcomeToStatus(outcome);
}

hymt_status_t* hymt_chat(const hymt_engine_t* engine,
                         const char* user_prompt, size_t user_prompt_len,
                         const char* system_prompt, size_t system_prompt_len,
                         const hymt_generate_options_t* gen_opts,
                         hymt_stream_cb stream_cb, void* user_data,
                         hymt_buffer_t* out_text,
                         hymt_generate_stats_t* out_stats) {
  if (out_text) *out_text = hymt_buffer_t{nullptr, 0};
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (auto* st = ValidateOutputStruct(out_stats, "out_stats")) return st;

  std::string_view user_view;
  if (auto* st = ResolveString(user_prompt, user_prompt_len, false, "user_prompt", user_view)) {
    return st;
  }
  std::string_view sys_view;
  if (auto* st = ResolveString(system_prompt, system_prompt_len, true, "system_prompt", sys_view)) {
    return st;
  }

  hymt::SamplingParams params;
  std::shared_ptr<std::atomic<bool>> cancel_flag;
  if (auto* st = ParseGenerateOptions(gen_opts, params, cancel_flag)) return st;

  CStreamCtx cb_ctx{stream_cb, user_data};
  std::string result;
  hymt::RequestStats stats;
  const hymt::RequestOutcome outcome = engine->impl->Chat(
      user_view, sys_view, params, std::move(cancel_flag),
      stream_cb ? &CStreamThunk : nullptr, stream_cb ? &cb_ctx : nullptr,
      out_text ? &result : nullptr, out_stats ? &stats : nullptr);

  if (out_stats) WriteOutputStruct(out_stats, ToCStats(stats));
  if (out_text && (outcome == hymt::RequestOutcome::Ok || !result.empty())) {
    if (auto* st = AssignBuffer(out_text, result)) return st;
  }
  return OutcomeToStatus(outcome);
}

hymt_status_t* hymt_generate_tokens(const hymt_engine_t* engine,
                                    const int32_t* prompt_tokens, size_t prompt_len,
                                    const hymt_generate_options_t* gen_opts,
                                    hymt_stream_cb stream_cb, void* user_data,
                                    hymt_tokens_t* out_tokens,
                                    hymt_generate_stats_t* out_stats) {
  if (out_tokens) *out_tokens = hymt_tokens_t{nullptr, 0};
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (auto* st = ValidateOutputStruct(out_stats, "out_stats")) return st;
  if (!prompt_tokens && prompt_len > 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "prompt_tokens must not be NULL when prompt_len > 0");
  }

  hymt::SamplingParams params;
  std::shared_ptr<std::atomic<bool>> cancel_flag;
  if (auto* st = ParseGenerateOptions(gen_opts, params, cancel_flag)) return st;

  CStreamCtx cb_ctx{stream_cb, user_data};
  std::vector<int32_t> result;
  hymt::RequestStats stats;
  const hymt::RequestOutcome outcome = engine->impl->GenerateTokens(
      prompt_tokens, prompt_len, params, std::move(cancel_flag),
      stream_cb ? &CStreamThunk : nullptr, stream_cb ? &cb_ctx : nullptr,
      out_tokens ? &result : nullptr, out_stats ? &stats : nullptr);

  if (out_stats) WriteOutputStruct(out_stats, ToCStats(stats));
  if (out_tokens && (outcome == hymt::RequestOutcome::Ok || !result.empty())) {
    if (auto* st = AssignTokens(out_tokens, result)) return st;
  }
  return OutcomeToStatus(outcome);
}

hymt_status_t* hymt_engine_info(const hymt_engine_t* engine, hymt_model_info_t* out_info) {
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (!out_info) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_info must not be NULL");
  }
  if (auto* st = ValidateOutputStruct(out_info, "out_info")) return st;

  const hymt::ModelConfig& cfg = engine->impl->Config();
  hymt_model_info_t info{};
  info.struct_size = static_cast<uint32_t>(sizeof(hymt_model_info_t));
  info.architecture = cfg.architecture.c_str();
  info.name = cfg.name.c_str();
  info.simd_target = engine->impl->SimdTargetName();
  info.num_layers = cfg.num_layers;
  info.hidden_size = cfg.hidden_size;
  info.intermediate_size = cfg.intermediate_size;
  info.num_heads = cfg.num_heads;
  info.num_kv_heads = cfg.num_kv_heads;
  info.head_dim = cfg.head_dim;
  info.vocab_size = cfg.vocab_size;
  info.max_position_embeddings = cfg.max_position_embeddings;
  info.rope_freq_base = cfg.rope_freq_base;

  WriteOutputStruct(out_info, info);
  return nullptr;
}

const char* hymt_simd_target_name(const hymt_engine_t* engine) {
  return (engine && engine->impl) ? engine->impl->SimdTargetName()
                                  : hymt::EngineImpl::ActiveSimdTargetName();
}

hymt_status_t* hymt_encode(const hymt_engine_t* engine,
                           const char* text, size_t text_len,
                           int parse_special,
                           hymt_tokens_t* out_tokens) {
  if (out_tokens) *out_tokens = hymt_tokens_t{nullptr, 0};
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (!out_tokens) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_tokens must not be NULL");
  }
  std::string_view text_view;
  if (auto* st = ResolveString(text, text_len, false, "text", text_view)) return st;

  const std::vector<int32_t> ids = engine->impl->Encode(text_view, parse_special != 0);
  return AssignTokens(out_tokens, ids);
}

hymt_status_t* hymt_decode(const hymt_engine_t* engine,
                           const int32_t* tokens, size_t len,
                           hymt_buffer_t* out_text) {
  if (out_text) *out_text = hymt_buffer_t{nullptr, 0};
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (!out_text) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_text must not be NULL");
  }
  if (!tokens && len > 0) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "tokens must not be NULL when len > 0");
  }
  const std::string decoded = engine->impl->Decode(tokens, len);
  return AssignBuffer(out_text, decoded);
}

hymt_status_t* hymt_decode_token(const hymt_engine_t* engine,
                                 int32_t token_id,
                                 const char** out_data,
                                 size_t* out_len) {
  if (out_data) *out_data = "";
  if (out_len) *out_len = 0;
  if (!engine || !engine->impl) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "engine must not be NULL");
  }
  if (!out_data || !out_len) {
    return MakeStatus(HYMT_ERR_INVALID_ARG, "out_data and out_len must not be NULL");
  }
  const std::string_view piece = engine->impl->DecodeToken(token_id);
  *out_data = piece.data() ? piece.data() : "";
  *out_len = piece.size();
  return nullptr;
}

void hymt_buffer_free(hymt_buffer_t* buf) {
  if (!buf) return;
  std::free(buf->data);
  buf->data = nullptr;
  buf->len = 0;
}

void hymt_tokens_free(hymt_tokens_t* tokens) {
  if (!tokens) return;
  std::free(tokens->data);
  tokens->data = nullptr;
  tokens->len = 0;
}

}  // extern "C"
