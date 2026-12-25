#include "engine/engine.h"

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
#include <cstdio>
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

bool FileIsReadable(const std::string& path) {
#ifdef _WIN32
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) return false;
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) return false;
  CloseHandle(fh);
  return true;
#else
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
#endif
}

struct ActiveSlot {
  std::shared_ptr<Request> req;
  std::unique_ptr<KvCache> kv;

  int logit_slot = -1;
  Clock::time_point t_prefill_start{};
  Clock::time_point t_decode_start{};

  RequestStats BuildStats(Clock::time_point now, RequestFinishReason reason) const {
    const auto split = req->InPrefill() ? now : t_decode_start;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    return {req->prompt_len, static_cast<int>(req->history.size()) - req->prompt_len,
            Milliseconds(split - t_prefill_start).count(), Milliseconds(now - split).count(),
            reason};
  }
};

}  // namespace

struct EngineImpl::State {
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

  ~State() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_one();
    if (worker.joinable()) worker.join();
  }

  void CompleteSlot(size_t idx, RequestFinishReason reason) {
    ActiveSlot& slot = active[idx];
    slot.req->Finish(slot.BuildStats(Clock::now(), reason));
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

    int budget = Scratchpad::kPrefillBatch;
    for (bool prefill : {false, true}) {
      for (size_t i = 0; i < active.size() && budget > 0;) {
        auto& slot = active[i];
        if (!prefill) {
          slot.logit_slot = -1;
          if (slot.req->IsCancelled()) {
            CompleteSlot(i, RequestFinishReason::Cancelled);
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
          CompleteSlot(i, RequestFinishReason::OutOfMemory);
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

      RequestFinishReason finish = RequestFinishReason::None;
      if (tokenizer.IsStopToken(next_id)) {
        finish = RequestFinishReason::Stop;
      } else {
        req.history.push_back(next_id);
        if (req.Streaming()) req.EmitBytes(tokenizer.DecodeToken(next_id));

        if (req.IsCancelled()) {
          finish = RequestFinishReason::Cancelled;
        } else if (static_cast<int>(req.history.size()) >= req.max_tokens) {
          finish = RequestFinishReason::Length;
        }
      }

      if (finish != RequestFinishReason::None) CompleteSlot(i, finish);
      else ++i;
    }
  }

  RequestOutcome RunRequest(std::vector<int32_t> prompt_tokens,
                            const SamplingParams& params,
                            std::shared_ptr<std::atomic<bool>> cancel_flag,
                            Request::StreamFn stream_cb,
                            void* user_data,
                            VocabFilter filter,
                            std::vector<int32_t>* out_tokens,
                            RequestStats* out_stats) {
    if (prompt_tokens.empty()) {
      if (out_stats) *out_stats = RequestStats{};
      return RequestOutcome::InvalidArg;
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      if (out_stats) {
        *out_stats = RequestStats{};
        out_stats->prompt_tokens = static_cast<int>(std::min<size_t>(prompt_tokens.size(), max_ctx));
        out_stats->finish_reason = RequestFinishReason::Cancelled;
      }
      return RequestOutcome::Cancelled;
    }

    const int prompt_len = static_cast<int>(std::min<size_t>(prompt_tokens.size(), max_ctx));
    if (params.max_new_tokens == 0) {
      if (out_stats) {
        *out_stats = RequestStats{};
        out_stats->prompt_tokens = prompt_len;
        out_stats->finish_reason = RequestFinishReason::Length;
      }
      return RequestOutcome::Ok;
    }
    const int remaining = max_ctx - prompt_len;
    const int budget = params.max_new_tokens == -1
                           ? remaining
                           : std::min(params.max_new_tokens, remaining);
    if (budget <= 0) {
      if (out_stats) {
        *out_stats = RequestStats{};
        out_stats->prompt_tokens = prompt_len;
        out_stats->finish_reason = RequestFinishReason::Length;
      }
      return RequestOutcome::ContextFull;
    }

    if (static_cast<int>(prompt_tokens.size()) > prompt_len) {
      prompt_tokens.resize(static_cast<size_t>(prompt_len));
    }

    auto req = std::make_shared<Request>(std::move(prompt_tokens), params, budget,
                                         stream_cb != nullptr, std::move(filter),
                                         std::move(cancel_flag));

    {
      std::lock_guard<std::mutex> lk(mu);
      pending.push_back(req);
    }
    cv.notify_one();

    RequestStats stats;
    std::vector<int32_t> generated = req->Wait(stream_cb, user_data, &stats);
    if (out_stats) *out_stats = stats;
    if (out_tokens) *out_tokens = std::move(generated);

    switch (stats.finish_reason) {
      case RequestFinishReason::Cancelled: return RequestOutcome::Cancelled;
      case RequestFinishReason::OutOfMemory: return RequestOutcome::OutOfMemory;
      default: return RequestOutcome::Ok;
    }
  }

  void WorkerLoop() {
    active.reserve(static_cast<size_t>(max_batch));
    items.reserve(static_cast<size_t>(Scratchpad::kPrefillBatch));
    outputs.reserve(static_cast<size_t>(max_batch));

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

EngineImpl::EngineImpl(std::unique_ptr<State> state) : state_(std::move(state)) {}
EngineImpl::~EngineImpl() = default;

std::unique_ptr<EngineImpl> EngineImpl::Load(std::string_view gguf_path,
                                             const EngineConfig& opts,
                                             LoadErrorKind* out_kind,
                                             std::string* out_error) {
  auto state = std::make_unique<State>();
  const std::string path_str(gguf_path);

  if (!state->gguf.Load(path_str, out_error)) {
    if (out_kind) {
      *out_kind = FileIsReadable(path_str) ? LoadErrorKind::CorruptModel : LoadErrorKind::Io;
    }
    return nullptr;
  }
  if (!state->weights.LoadFromGguf(state->gguf, out_error) ||
      !state->tokenizer.LoadFromGguf(state->gguf, out_error)) {
    if (out_kind) *out_kind = LoadErrorKind::CorruptModel;
    return nullptr;
  }

  const ModelConfig& cfg = state->weights.config;
  state->max_ctx = std::clamp(opts.max_context > 0 ? opts.max_context : EngineConfig{}.max_context,
                              2, std::max(2, cfg.max_position_embeddings));
  state->max_batch = std::clamp(opts.max_batch > 0 ? opts.max_batch : EngineConfig{}.max_batch,
                                1, Scratchpad::kPrefillBatch);

  const int n_threads = opts.num_threads > 0 ? opts.num_threads : DetectPhysicalCores();
  const size_t workers = n_threads > 1 ? static_cast<size_t>(n_threads - 1) : 0;
  state->pool = std::make_unique<hwy::ThreadPool>(workers);
  state->vocab_buckets = ClassifyVocabBuckets(state->tokenizer, cfg.vocab_size);
  state->head.Init(state->weights.output, *state->pool, &state->vocab_buckets);
  state->kv_pool.Init(&cfg, state->max_ctx);
  state->sp.Init(cfg, state->kv_pool.initial_cap(), state->pool->NumWorkers(), state->max_batch);

  state->worker = std::thread(&State::WorkerLoop, state.get());
  if (out_kind) *out_kind = LoadErrorKind::None;
  return std::unique_ptr<EngineImpl>(new EngineImpl(std::move(state)));
}

RequestOutcome EngineImpl::GenerateTokens(const int32_t* prompt_tokens,
                                          size_t prompt_len,
                                          const SamplingParams& params,
                                          std::shared_ptr<std::atomic<bool>> cancel_flag,
                                          Request::StreamFn stream_cb,
                                          void* user_data,
                                          std::vector<int32_t>* out_tokens,
                                          RequestStats* out_stats) const {
  if (!prompt_tokens && prompt_len > 0) return RequestOutcome::InvalidArg;
  std::vector<int32_t> prompt(prompt_tokens, prompt_tokens + prompt_len);
  return state_->RunRequest(std::move(prompt), params, std::move(cancel_flag), stream_cb,
                            user_data, {}, out_tokens, out_stats);
}

RequestOutcome EngineImpl::Chat(std::string_view user_prompt,
                                std::string_view system_prompt,
                                const SamplingParams& params,
                                std::shared_ptr<std::atomic<bool>> cancel_flag,
                                Request::StreamFn stream_cb,
                                void* user_data,
                                std::string* out_text,
                                RequestStats* out_stats) const {
  const std::string formatted = state_->tokenizer.FormatChatPrompt(
      std::string(user_prompt), std::string(system_prompt));
  auto ids = state_->tokenizer.Encode(formatted, true);
  std::vector<int32_t> out_ids;
  const RequestOutcome outcome = state_->RunRequest(
      std::move(ids), params, std::move(cancel_flag), stream_cb, user_data, {},
      out_text ? &out_ids : nullptr, out_stats);
  if (out_text && (outcome == RequestOutcome::Ok || !out_ids.empty())) {
    *out_text = state_->tokenizer.Decode(out_ids, true);
  }
  return outcome;
}

RequestOutcome EngineImpl::Translate(std::string_view text,
                                     std::string_view target_lang,
                                     const SamplingParams& params,
                                     std::shared_ptr<std::atomic<bool>> cancel_flag,
                                     Request::StreamFn stream_cb,
                                     void* user_data,
                                     std::string* out_text,
                                     RequestStats* out_stats) const {
  const std::string src(text);
  const std::string lang(target_lang);
  const std::string formatted = state_->tokenizer.FormatTranslatePrompt(src, lang);
  auto ids = state_->tokenizer.Encode(formatted, true);
  auto filter = TranslationFilter(state_->tokenizer, state_->vocab_buckets, ids, src, lang);
  std::vector<int32_t> out_ids;
  const RequestOutcome outcome = state_->RunRequest(
      std::move(ids), params, std::move(cancel_flag), stream_cb, user_data, std::move(filter),
      out_text ? &out_ids : nullptr, out_stats);
  if (out_text && (outcome == RequestOutcome::Ok || !out_ids.empty())) {
    *out_text = state_->tokenizer.Decode(out_ids, true);
  }
  return outcome;
}

const ModelConfig& EngineImpl::Config() const {
  return state_->weights.config;
}

const char* EngineImpl::SimdTargetName() const {
  return kernels::ActiveSimdTargetName();
}

const char* EngineImpl::ActiveSimdTargetName() {
  return kernels::ActiveSimdTargetName();
}

std::vector<int32_t> EngineImpl::Encode(std::string_view text, bool parse_special) const {
  return state_->tokenizer.Encode(std::string(text), parse_special);
}

std::string EngineImpl::Decode(const int32_t* tokens, size_t len) const {
  if (!tokens || len == 0) return {};
  return state_->tokenizer.Decode(std::vector<int32_t>(tokens, tokens + len), true);
}

std::string_view EngineImpl::DecodeToken(int32_t token_id) const {
  return state_->tokenizer.DecodeToken(token_id);
}

}  // namespace hymt
