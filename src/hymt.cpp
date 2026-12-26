#include "hymt.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>

#include "engine/engine.h"
#include "kernels/kernels.h"

struct hymt_status {
  hymt_error_code_t code;
  const char* message;
};

struct hymt_engine_options {
  hymt::EngineConfig config;
};
struct hymt_generate_options {
  hymt::GenerationConfig config;
};
struct hymt_run_options {
  const hymt_cancel_t* cancel = nullptr;
  hymt_stream_cb callback = nullptr;
  void* user_data = nullptr;
};
struct hymt_cancel {
  std::atomic<bool> flag{false};
};
struct hymt_result {
  hymt::Generation output;
  hymt_finish_reason_t finish_reason = HYMT_FINISH_UNKNOWN;
};

struct hymt_engine {
  hymt::EngineImpl impl;
};

namespace {

// Static fallback so status allocation never fails into a false-positive NULL (HYMT_OK).
hymt_status kOomStatus{HYMT_ERR_OUT_OF_MEMORY, "Out of memory"};

hymt_status_t* MakeStatus(hymt_error_code_t code, std::string_view msg) {
  const size_t total = sizeof(hymt_status) + msg.size() + 1;
  auto* raw = static_cast<char*>(std::malloc(total));
  if (!raw) return &kOomStatus;
  char* msg_buf = raw + sizeof(hymt_status);
  if (!msg.empty()) std::memcpy(msg_buf, msg.data(), msg.size());
  msg_buf[msg.size()] = '\0';
  return new (raw) hymt_status{code, msg_buf};
}

hymt_status_t* Invalid(const char* message) { return MakeStatus(HYMT_ERR_INVALID_ARG, message); }

template <class T>
hymt_status_t* Create(T** out) {
  if (!out) return Invalid("out is required");
  *out = new (std::nothrow) T{};
  return *out ? nullptr : &kOomStatus;
}

hymt_status_t* Validate(const hymt::GenerationConfig& p) {
  if (p.max_new_tokens < -1) return Invalid("max_new_tokens must be >= -1");
  if (!std::isfinite(p.temperature) || p.temperature < 0 ||
      (p.temperature > 0 && !std::isfinite(1.0f / p.temperature)))
    return Invalid("temperature must be 0 or a finite positive value");
  return nullptr;
}

struct Span {
  const char* data;
  size_t size;
  std::string_view view() const { return {data, size}; }
};

hymt_status_t* Infer(const hymt_engine_t* engine, Span input, std::optional<Span> target,
                     const hymt_generate_options_t* gen_options,
                     const hymt_run_options_t* run_options, hymt_result_t** out) {
  if (!out) return Invalid("out is required");
  *out = nullptr;
  if (!engine) return Invalid("engine is required");
  if (!input.data || !input.size)
    return Invalid(target ? "text is required" : "prompt is required");
  if (target && (!target->data || !target->size)) return Invalid("target_lang is required");

  const auto config = gen_options ? gen_options->config : hymt::GenerationConfig{};
  if (auto* error = Validate(config)) return error;
  std::unique_ptr<hymt_result_t> result(new (std::nothrow) hymt_result_t{});
  if (!result) return &kOomStatus;

  const auto run = run_options ? *run_options : hymt_run_options_t{};
  const auto language = target ? target->view() : std::string_view{};
  hymt::StreamCallback stream;
  if (run.callback) {
    stream = [run](std::string_view chunk) {
      return run.callback(chunk.data(), chunk.size(), run.user_data) != 0;
    };
  }
  const auto* cancel_flag = run.cancel ? &run.cancel->flag : nullptr;
  const auto reason = engine->impl.Infer(input.view(), language, config, cancel_flag, stream,
                                         result->output);
  switch (reason) {
    case hymt::Completion::InvalidPrompt:
      return Invalid("Prompt must not be empty");
    case hymt::Completion::ContextFull:
      return MakeStatus(HYMT_ERR_CONTEXT_FULL, "Prompt exceeds available context budget");
    case hymt::Completion::OutOfMemory:
      return &kOomStatus;
    case hymt::Completion::Stop:
      result->finish_reason = HYMT_FINISH_STOP;
      break;
    case hymt::Completion::Length:
      result->finish_reason = HYMT_FINISH_LENGTH;
      break;
    case hymt::Completion::Cancelled:
      result->finish_reason = HYMT_FINISH_CANCELLED;
      break;
  }
  *out = result.release();
  return nullptr;
}

}  // namespace

extern "C" {
const char* HYMT_CALL hymt_version(void) { return HYMT_VERSION; }

const char* HYMT_CALL hymt_simd_target(void) { return hymt::kernels::ActiveSimdTargetName(); }

hymt_error_code_t HYMT_CALL hymt_status_code(const hymt_status_t* status) {
  return status ? status->code : HYMT_OK;
}

const char* HYMT_CALL hymt_status_message(const hymt_status_t* status) {
  return status ? status->message : "";
}

void HYMT_CALL hymt_status_release(hymt_status_t* status) {
  if (status != &kOomStatus) std::free(status);
}

hymt_status_t* HYMT_CALL hymt_engine_options_create(hymt_engine_options_t** out) {
  return Create(out);
}

void HYMT_CALL hymt_engine_options_release(hymt_engine_options_t* object) { delete object; }

void HYMT_CALL hymt_engine_options_set_num_threads(hymt_engine_options_t* options, int32_t value) {
  if (options) options->config.num_threads = value;
}

void HYMT_CALL hymt_engine_options_set_max_context(hymt_engine_options_t* options, int32_t value) {
  if (options) options->config.max_context = value;
}

hymt_status_t* HYMT_CALL hymt_generate_options_create(hymt_generate_options_t** out) {
  return Create(out);
}

void HYMT_CALL hymt_generate_options_release(hymt_generate_options_t* object) { delete object; }

void HYMT_CALL hymt_generate_options_set_max_new_tokens(hymt_generate_options_t* options,
                                                        int32_t value) {
  if (options) options->config.max_new_tokens = value;
}

void HYMT_CALL hymt_generate_options_set_temperature(hymt_generate_options_t* options,
                                                     float value) {
  if (options) options->config.temperature = value;
}

hymt_status_t* HYMT_CALL hymt_run_options_create(hymt_run_options_t** out) { return Create(out); }

void HYMT_CALL hymt_run_options_release(hymt_run_options_t* object) { delete object; }

void HYMT_CALL hymt_run_options_set_cancel(hymt_run_options_t* options,
                                           const hymt_cancel_t* cancel) {
  if (options) options->cancel = cancel;
}

void HYMT_CALL hymt_run_options_set_stream(hymt_run_options_t* options, hymt_stream_cb callback,
                                           void* user_data) {
  if (!options) return;
  options->callback = callback;
  options->user_data = callback ? user_data : nullptr;
}

hymt_status_t* HYMT_CALL hymt_cancel_create(hymt_cancel_t** out) { return Create(out); }

void HYMT_CALL hymt_cancel_release(hymt_cancel_t* object) { delete object; }

void HYMT_CALL hymt_cancel_request(hymt_cancel_t* cancel) {
  if (cancel) cancel->flag.store(true, std::memory_order_relaxed);
}

hymt_status_t* HYMT_CALL hymt_engine_load(const char* path, const hymt_engine_options_t* options,
                                          hymt_engine_t** out) {
  if (!out) return Invalid("out is required");
  *out = nullptr;
  if (!path || !*path) return Invalid("path is required");
  auto cfg = options ? options->config : hymt::EngineConfig{};
  if (cfg.num_threads < 0 || cfg.num_threads > hymt::EngineConfig::kMaxThreads)
    return Invalid("num_threads must be in [0, 128]");
  if (cfg.max_context < 0) return Invalid("max_context must be nonnegative");
  std::unique_ptr<hymt_engine> engine(new (std::nothrow) hymt_engine{});
  if (!engine) return &kOomStatus;
  std::string message;
  switch (engine->impl.Load(path, cfg, message)) {
    case hymt::LoadError::OutOfMemory:
      return &kOomStatus;
    case hymt::LoadError::Io:
      return MakeStatus(HYMT_ERR_IO, message);
    case hymt::LoadError::Unsupported:
      return MakeStatus(HYMT_ERR_UNSUPPORTED, message);
    case hymt::LoadError::CorruptModel:
      return MakeStatus(HYMT_ERR_CORRUPT_MODEL, message);
    case hymt::LoadError::None:
      *out = engine.release();
      return nullptr;
  }
  return MakeStatus(HYMT_ERR_INTERNAL, "Unexpected model load error");
}

int32_t HYMT_CALL hymt_engine_max_context(const hymt_engine_t* engine) {
  return engine ? engine->impl.MaxContext() : 0;
}

void HYMT_CALL hymt_engine_release(hymt_engine_t* engine) { delete engine; }

hymt_status_t* HYMT_CALL hymt_translate(const hymt_engine_t* engine, const char* text,
                                        size_t text_len, const char* target_lang,
                                        size_t target_lang_len,
                                        const hymt_generate_options_t* gen_options,
                                        const hymt_run_options_t* run_options,
                                        hymt_result_t** out) {
  return Infer(engine, {text, text_len}, Span{target_lang, target_lang_len}, gen_options,
               run_options, out);
}

hymt_status_t* HYMT_CALL hymt_generate(const hymt_engine_t* engine, const char* prompt,
                                       size_t prompt_len,
                                       const hymt_generate_options_t* gen_options,
                                       const hymt_run_options_t* run_options,
                                       hymt_result_t** out) {
  return Infer(engine, {prompt, prompt_len}, std::nullopt, gen_options, run_options, out);
}

void HYMT_CALL hymt_result_release(hymt_result_t* result) { delete result; }

const char* HYMT_CALL hymt_result_text(const hymt_result_t* result, size_t* out_len) {
  if (!result) {
    if (out_len) *out_len = 0;
    return "";
  }
  const auto& text = result->output.text;
  if (out_len) *out_len = text.size();
  return text.c_str();
}

int32_t HYMT_CALL hymt_result_prompt_tokens(const hymt_result_t* result) {
  return result ? result->output.prompt_tokens : 0;
}

int32_t HYMT_CALL hymt_result_generated_tokens(const hymt_result_t* result) {
  return result ? result->output.generated_tokens : 0;
}

int32_t HYMT_CALL hymt_result_prefill_tokens(const hymt_result_t* result) {
  return result ? result->output.prefill_tokens : 0;
}

int32_t HYMT_CALL hymt_result_decode_steps(const hymt_result_t* result) {
  return result ? result->output.decode_steps : 0;
}

double HYMT_CALL hymt_result_prefill_ms(const hymt_result_t* result) {
  return result ? result->output.prefill_ms : 0.0;
}

double HYMT_CALL hymt_result_decode_ms(const hymt_result_t* result) {
  return result ? result->output.decode_ms : 0.0;
}

hymt_finish_reason_t HYMT_CALL hymt_result_finish_reason(const hymt_result_t* result) {
  return result ? result->finish_reason : HYMT_FINISH_UNKNOWN;
}

}  // extern "C"
