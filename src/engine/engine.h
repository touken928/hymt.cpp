#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "gguf/gguf_fwd.h"

namespace hymt {

class Scheduler;

struct EngineConfig {
  static constexpr int kMaxThreads = 128;

  int num_threads = 0;
  int max_context = 32768;
};

struct GenerationConfig {
  int max_new_tokens = -1;
  float temperature = 0;
};

using StreamCallback = std::function<bool(std::string_view)>;

enum class Completion { Stop, Length, Cancelled, InvalidPrompt, ContextFull, OutOfMemory };

struct Generation {
  std::string text;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int prefill_tokens = 0;
  int decode_steps = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

class EngineImpl {
 public:
  EngineImpl();
  ~EngineImpl();

  int MaxContext() const { return max_context_; }
  LoadError Load(const std::string& path, EngineConfig config, std::string& error);
  // An empty target selects raw generation. Translation requires a nonempty target.
  Completion Infer(std::string_view text, std::string_view target, GenerationConfig config,
                   const std::atomic<bool>* cancel, const StreamCallback& callback,
                   Generation& output) const;

 private:
  // Declaration order keeps mapped weights and token bytes alive until the worker joins.
  struct LoadedModel;
  std::unique_ptr<const LoadedModel> model_;
  int max_context_ = 0;
  std::unique_ptr<Scheduler> scheduler_;
};

}  // namespace hymt
