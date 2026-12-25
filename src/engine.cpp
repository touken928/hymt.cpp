#include "hymt/engine.h"

#include "engine/kv_pool.h"
#include "engine/request.h"
#include "engine/translation.h"
#include "gguf/gguf_parser.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "kernels/kernels.h"
#include "model/forward.h"
#include "model/kv_cache.h"
#include "model/lm_head.h"
#include "model/sampler.h"
#include "model/scratchpad.h"
#include "model/weights.h"
#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace hymt {

namespace {

using Clock = std::chrono::steady_clock;

int DetectPhysicalCores() {
  size_t phys_cores = 0;
#ifdef _WIN32
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len > 0) {
    std::vector<uint8_t> buf(len);
    if (GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
      size_t off = 0;
      while (off < len) {
        const auto* info =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) ++phys_cores;
        off += info->Size;
      }
    }
  }
#endif
  if (phys_cores == 0) {
    hwy::Topology topo;
    for (const auto& pkg : topo.packages) {
      phys_cores += pkg.cores.size();
    }
    // Highway may report only performance cores. When it reports no SMT
    // and no affinity mask, try at most one extra worker per reported core.
    // Leave two logical CPUs free to limit contention with spinning workers.
    const size_t hw = std::thread::hardware_concurrency();
    hwy::LogicalProcessorSet allowed;
    if (phys_cores && phys_cores == topo.lps.size() && hw > phys_cores && hw > 2 &&
        !hwy::GetThreadAffinity(allowed)) {
      phys_cores = std::min(2 * phys_cores, hw - 2);
    }
  }
  if (phys_cores > 0) return static_cast<int>(phys_cores);
  unsigned hw = std::thread::hardware_concurrency();
  return hw >= 8 ? static_cast<int>(hw / 2) : (hw > 0 ? static_cast<int>(hw) : 4);
}

struct ActiveSlot {
  std::shared_ptr<Request> req;
  std::unique_ptr<KvCache> kv;

  int logit_slot = -1;
  Clock::time_point t_prefill_start{};
  Clock::time_point t_decode_start{};

  GenerateStats BuildStats(Clock::time_point now) const {
    const auto split = req->InPrefill() ? now : t_decode_start;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    return {req->prompt_len, static_cast<int>(req->history.size()) - req->prompt_len,
            Milliseconds(split - t_prefill_start).count(), Milliseconds(now - split).count()};
  }
};

}  // namespace

struct Engine::Impl {
  GgufFile gguf;
  ModelWeights weights;
  BpeTokenizer tokenizer;
  std::vector<uint8_t> vocab_buckets;
  int max_ctx = 0;
  int max_batch = 0;

  // Owned exclusively by `worker` thread once started.
  std::unique_ptr<hwy::ThreadPool> pool;
  Scratchpad sp;
  LmHead head;
  KvPool kv_pool;
  std::vector<ActiveSlot> active;
  std::vector<BatchToken> items;
  std::vector<LmHeadInput> outputs;
  bool spinning = false;

  // Request submission queue (protected by `mu`).
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Request>> pending;
  bool stop = false;
  std::thread worker;

  ~Impl() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_one();
    if (worker.joinable()) worker.join();
  }

  void CompleteSlot(size_t idx) {
    ActiveSlot& slot = active[idx];
    slot.req->Finish(slot.BuildStats(Clock::now()));
    kv_pool.Release(std::move(slot.kv), slot.req->history, slot.req->prompt_len);
    active.erase(active.begin() + static_cast<ptrdiff_t>(idx));
  }

  // Returns false when the engine is shutting down and all queued work is drained.
  bool WaitAndAdmit() {
    std::unique_lock<std::mutex> lk(mu);
    if (active.empty() && pending.empty()) {
      if (spinning) {
        pool->SetWaitMode(hwy::PoolWaitMode::kBlock);
        spinning = false;
      }
      if (kv_pool.TrimIdle()) sp.ShrinkAtt(kv_pool.initial_cap());
      cv.wait(lk, [&]() { return stop || !pending.empty(); });
      if (stop && pending.empty()) return false;
    }

    while (static_cast<int>(active.size()) < max_batch && !pending.empty()) {
      auto& slot = active.emplace_back();
      slot.req = std::move(pending.front());
      pending.pop_front();
      slot.kv = kv_pool.Acquire(slot.req->history);
      slot.t_prefill_start = Clock::now();
    }
    return true;
  }

  void BuildBatch() {
    items.clear();
    outputs.clear();
    int capacity = kv_pool.initial_cap();

    // Decode first, then fill the remaining budget with prompt chunks.
    // In either phase the KV cache covers the consumed prefix of history.
    int budget = Scratchpad::kPrefillBatch;
    for (bool prefill : {false, true}) {
      for (size_t i = 0; i < active.size() && budget > 0;) {
        auto& slot = active[i];
        if (!prefill) {
          slot.logit_slot = -1;
          if (slot.req->IsCancelled()) {
            CompleteSlot(i);
            continue;
          }
        }
        if (slot.req->InPrefill() != prefill) {
          ++i;
          continue;
        }
        const int begin = slot.kv->current_len();
        const auto& history = slot.req->history;
        const int size = static_cast<int>(history.size());
        const int end = std::min(size, begin + budget);
        if (!slot.kv->Reserve(end)) {
          CompleteSlot(i);
          continue;
        }
        capacity = std::max(capacity, slot.kv->capacity());
        for (int p = begin; p < end; ++p)
          items.push_back({history[p], p, slot.kv.get()});
        if (end == size) {
          slot.logit_slot = static_cast<int>(outputs.size());
          items.back().logit_slot = slot.logit_slot;
          outputs.push_back({slot.req->sampler, &slot.req->filter});
        }
        budget -= end - begin;
        ++i;
      }
    }
    if (!items.empty()) sp.EnsureAttCapacity(capacity);
  }

  void ProcessOutputs(const Sampler::Candidates* candidates) {
    const int vocab_size = weights.config.vocab_size;
    for (size_t i = 0; i < active.size();) {
      ActiveSlot& slot = active[i];
      if (slot.logit_slot < 0) {
        ++i;
        continue;
      }

      auto& req = *slot.req;
      if (req.InPrefill()) slot.t_decode_start = Clock::now();

      float* logits =
          sp.logits.get() + static_cast<size_t>(slot.logit_slot) * static_cast<size_t>(vocab_size);
      const int32_t next_id = req.sampler.Sample(
          logits, vocab_size, candidates ? candidates + slot.logit_slot : nullptr);

      bool done = tokenizer.IsStopToken(next_id);
      if (!done) {
        req.history.push_back(next_id);
        if (req.Streaming()) req.EmitBytes(tokenizer.DecodeToken(next_id));

        done = static_cast<int>(req.history.size()) >= req.max_tokens || req.IsCancelled();
      }

      if (done) CompleteSlot(i);
      else ++i;
    }
  }

  std::vector<int32_t> RunRequest(const std::vector<int32_t>& prompt_tokens,
                                  const GenerateOptions& gen_opts,
                                  std::function<bool(const std::string&)> stream_cb,
                                  GenerateStats* out_stats,
                                  VocabFilter filter = {}) {
    // The prefill pass already emits the first token. Resolve the exact output
    // budget before enqueueing so the final token also fits in the context.
    const int prompt_len = static_cast<int>(std::min<size_t>(prompt_tokens.size(), max_ctx));
    const int remaining = max_ctx - prompt_len;
    const int budget =
        gen_opts.max_new_tokens == -1 ? remaining : std::min(gen_opts.max_new_tokens, remaining);
    if (prompt_tokens.empty() || budget <= 0) {
      if (out_stats) {
        *out_stats = GenerateStats{};
        out_stats->prompt_tokens = prompt_len;
      }
      return {};
    }

    auto req = std::make_shared<Request>(prompt_tokens, gen_opts, budget,
                                         static_cast<bool>(stream_cb), std::move(filter));

    {
      std::lock_guard<std::mutex> lk(mu);
      pending.push_back(req);
    }
    cv.notify_one();

    return req->Wait(stream_cb, out_stats);
  }

  void WorkerLoop() {
    active.reserve(static_cast<size_t>(max_batch));
    items.reserve(static_cast<size_t>(Scratchpad::kPrefillBatch));
    outputs.reserve(max_batch);

    while (WaitAndAdmit()) {
      BuildBatch();
      if (items.empty()) continue;
      if (!spinning) {
        pool->SetWaitMode(hwy::PoolWaitMode::kSpin);
        spinning = true;
      }

      ForwardBatch(weights, sp, *pool, items.data(), static_cast<int>(items.size()));
      if (outputs.empty()) continue;
      const auto* candidates = head.Run(*pool, sp, outputs);
      ProcessOutputs(candidates);
    }
  }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::unique_ptr<Engine> Engine::Load(const std::string& gguf_path,
                                     const EngineOptions& opts,
                                     std::string* out_error) {
  auto impl = std::make_unique<Impl>();

  if (!impl->gguf.Load(gguf_path, out_error) ||
      !impl->weights.LoadFromGguf(impl->gguf, out_error) ||
      !impl->tokenizer.LoadFromGguf(impl->gguf, out_error)) {
    return nullptr;
  }

  const ModelConfig& cfg = impl->weights.config;
  impl->max_ctx = std::clamp(opts.max_context > 0 ? opts.max_context : EngineOptions{}.max_context,
                             2, std::max(2, cfg.max_position_embeddings));
  impl->max_batch = std::clamp(opts.max_batch > 0 ? opts.max_batch : EngineOptions{}.max_batch,
                               1, Scratchpad::kPrefillBatch);

  const int n_threads = opts.num_threads > 0 ? opts.num_threads : DetectPhysicalCores();
  const size_t workers = n_threads > 1 ? static_cast<size_t>(n_threads - 1) : 0;
  impl->pool = std::make_unique<hwy::ThreadPool>(workers);
  impl->vocab_buckets = ClassifyVocabBuckets(impl->tokenizer, cfg.vocab_size);
  impl->head.Init(impl->weights.output, *impl->pool, &impl->vocab_buckets);
  impl->kv_pool.Init(&cfg, impl->max_ctx);
  impl->sp.Init(cfg, impl->kv_pool.initial_cap(), impl->pool->NumWorkers(), impl->max_batch);

  impl->worker = std::thread(&Impl::WorkerLoop, impl.get());
  return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

std::vector<int32_t> Engine::GenerateTokens(
    const std::vector<int32_t>& prompt_tokens,
    const GenerateOptions& gen_opts,
    std::function<bool(const std::string&)> stream_cb,
    GenerateStats* out_stats) const {
  return impl_->RunRequest(prompt_tokens, gen_opts, std::move(stream_cb), out_stats);
}

std::string Engine::Chat(const std::string& user_prompt,
                         const std::string& system_prompt,
                         const GenerateOptions& gen_opts,
                         std::function<bool(const std::string&)> stream_cb,
                         GenerateStats* out_stats) const {
  const std::string formatted = impl_->tokenizer.FormatChatPrompt(user_prompt, system_prompt);
  const auto ids = impl_->tokenizer.Encode(formatted, true);
  const auto out_ids = GenerateTokens(ids, gen_opts, std::move(stream_cb), out_stats);
  return impl_->tokenizer.Decode(out_ids, true);
}

std::string Engine::Translate(const std::string& text,
                              const std::string& target_lang,
                              const GenerateOptions& gen_opts,
                              std::function<bool(const std::string&)> stream_cb,
                              GenerateStats* out_stats) const {
  const std::string formatted = impl_->tokenizer.FormatTranslatePrompt(text, target_lang);
  const auto ids = impl_->tokenizer.Encode(formatted, true);
  auto filter = TranslationFilter(impl_->tokenizer, impl_->vocab_buckets, ids, text, target_lang);
  const auto out_ids = impl_->RunRequest(ids, gen_opts, std::move(stream_cb), out_stats,
                                         std::move(filter));
  return impl_->tokenizer.Decode(out_ids, true);
}

const ModelInfo& Engine::Info() const {
  return impl_->weights.config;
}

std::string Engine::SimdTargetName() const {
  return kernels::ActiveSimdTargetName();
}

std::vector<int32_t> Engine::Encode(const std::string& text, bool parse_special) const {
  return impl_->tokenizer.Encode(text, parse_special);
}

std::string Engine::Decode(const std::vector<int32_t>& tokens) const {
  return impl_->tokenizer.Decode(tokens, true);
}

std::string Engine::DecodeToken(int32_t token_id) const {
  return std::string(impl_->tokenizer.DecodeToken(token_id));
}

}  // namespace hymt
