#include "engine/engine.h"

#include <algorithm>
#include <utility>

#include "engine/request.h"
#include "engine/scheduler.h"
#include "engine/translation.h"
#include "gguf/gguf_parser.h"
#include "model/weights.h"
#include "tokenizer/bpe_tokenizer.h"

namespace hymt {

struct EngineImpl::LoadedModel {
  GgufFile file;
  ModelWeights weights;
  BpeTokenizer tokenizer;
  std::vector<uint8_t> buckets;
};

EngineImpl::EngineImpl() = default;
EngineImpl::~EngineImpl() = default;

LoadError EngineImpl::Load(const std::string& path, EngineConfig config, std::string& error) {
  auto model = std::make_unique<LoadedModel>();
  auto status = model->file.Load(path, error);
  if (status != LoadError::None) return status;
  status = model->weights.LoadFromGguf(model->file, error);
  if (status != LoadError::None) return status;
  status = model->tokenizer.LoadFromGguf(model->file, error);
  if (status != LoadError::None) return status;

  const auto& dims = model->weights.config;
  model->buckets = ClassifyVocabBuckets(model->tokenizer, dims.vocab_size);
  const int context = config.max_context ? config.max_context : EngineConfig{}.max_context;
  max_context_ = std::clamp(context, 2, std::max(2, dims.max_position_embeddings));
  auto scheduler = std::make_unique<Scheduler>(model->weights, model->tokenizer, model->buckets,
                                               max_context_, config.num_threads);
  if (!scheduler->Start()) return LoadError::OutOfMemory;
  scheduler_ = std::move(scheduler);
  model_ = std::move(model);
  return LoadError::None;
}

Completion EngineImpl::Infer(std::string_view text, std::string_view target,
                             GenerationConfig config, const std::atomic<bool>* cancel,
                             const StreamCallback& callback, Generation& output) const {
  const auto& tokenizer = model_->tokenizer;
  auto tokens = target.empty() ? tokenizer.Encode(text)
                               : tokenizer.Encode(TranslationPrompt(tokenizer, text, target));
  if (tokens.empty()) return Completion::InvalidPrompt;
  if (tokens.size() > static_cast<size_t>(max_context_)) return Completion::ContextFull;
  output.prompt_tokens = static_cast<int>(tokens.size());
  if (cancel && cancel->load(std::memory_order_relaxed)) return Completion::Cancelled;
  if (config.max_new_tokens == 0) return Completion::Length;
  const int remaining = max_context_ - output.prompt_tokens;
  if (!remaining) return Completion::ContextFull;
  const int budget =
      config.max_new_tokens < 0 ? remaining : std::min(config.max_new_tokens, remaining);

  VocabFilter filter;
  if (!target.empty()) filter = TranslationFilter(tokenizer, model_->buckets, tokens, text, target);
  Request request(std::move(tokens), config.temperature, budget, std::move(filter), cancel);
  return scheduler_->Run(request, callback, output);
}

}  // namespace hymt
