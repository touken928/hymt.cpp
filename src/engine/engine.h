#pragma once

#include "engine/request.h"
#include "model/config.h"
#include "model/sampler.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace hymt {

struct EngineConfig {
  int num_threads = 0;
  int max_context = 32768;
  int max_batch = 8;
};

enum class LoadErrorKind : uint8_t {
  None = 0,
  Io = 1,
  CorruptModel = 2,
};

enum class RequestOutcome : uint8_t {
  Ok = 0,
  InvalidArg = 1,
  ContextFull = 2,
  Cancelled = 3,
  OutOfMemory = 4,
};

// Pure internal C++ engine implementation decoupled from public C/C++ headers.
class EngineImpl {
 public:
  ~EngineImpl();
  EngineImpl(const EngineImpl&) = delete;
  EngineImpl& operator=(const EngineImpl&) = delete;

  static std::unique_ptr<EngineImpl> Load(std::string_view gguf_path,
                                          const EngineConfig& opts,
                                          LoadErrorKind* out_kind,
                                          std::string* out_error);

  RequestOutcome Translate(std::string_view text,
                           std::string_view target_lang,
                           const SamplingParams& params,
                           std::shared_ptr<std::atomic<bool>> cancel_flag,
                           Request::StreamFn stream_cb,
                           void* user_data,
                           std::string* out_text,
                           RequestStats* out_stats) const;

  RequestOutcome Chat(std::string_view user_prompt,
                      std::string_view system_prompt,
                      const SamplingParams& params,
                      std::shared_ptr<std::atomic<bool>> cancel_flag,
                      Request::StreamFn stream_cb,
                      void* user_data,
                      std::string* out_text,
                      RequestStats* out_stats) const;

  RequestOutcome GenerateTokens(const int32_t* prompt_tokens,
                                size_t prompt_len,
                                const SamplingParams& params,
                                std::shared_ptr<std::atomic<bool>> cancel_flag,
                                Request::StreamFn stream_cb,
                                void* user_data,
                                std::vector<int32_t>* out_tokens,
                                RequestStats* out_stats) const;

  const ModelConfig& Config() const;
  const char* SimdTargetName() const;
  static const char* ActiveSimdTargetName();

  std::vector<int32_t> Encode(std::string_view text, bool parse_special) const;
  std::string Decode(const int32_t* tokens, size_t len) const;
  std::string_view DecodeToken(int32_t token_id) const;

 private:
  struct State;
  std::unique_ptr<State> state_;
  explicit EngineImpl(std::unique_ptr<State> state);
};

}  // namespace hymt
