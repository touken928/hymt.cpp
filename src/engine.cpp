#include "hymt/engine.h"

#include "gguf/gguf_parser.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "kernels/kernels.h"
#include "model/forward.h"
#include "model/kv_cache.h"
#include "model/sampler.h"
#include "model/scratchpad.h"
#include "model/weights.h"
#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <atomic>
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

// Returns the length of the longest prefix of `s` that does not end in an
// incomplete multi-byte UTF-8 sequence (O(1): inspects at most the last 3 bytes).
size_t Utf8CompletePrefixLen(const std::string& s) {
  const size_t n = s.size();
  size_t cont = 0;
  while (cont < n && cont < 3 && (static_cast<unsigned char>(s[n - 1 - cont]) & 0xC0) == 0x80) {
    ++cont;
  }
  if (cont == n) return n;

  const size_t lead_pos = n - 1 - cont;
  const unsigned char lead = static_cast<unsigned char>(s[lead_pos]);
  const size_t expected = (lead >= 0xC2 && lead <= 0xDF) ? 2
                        : (lead >= 0xE0 && lead <= 0xEF) ? 3
                        : (lead >= 0xF0 && lead <= 0xF4) ? 4
                                                         : 1;
  return (n - lead_pos < expected) ? lead_pos : n;
}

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

// Per-request channel between caller thread and batch worker.
// Stream callbacks always execute on the caller thread so slow I/O or Python GIL never
// stalls other concurrent requests in the batch.
struct Request {
  std::vector<int32_t> prompt_tokens;
  GenerateOptions gen_opts;
  bool want_stream = false;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> chunks;
  std::vector<int32_t> output_tokens;
  GenerateStats stats;
  std::atomic<bool> cancelled{false};
  bool done = false;

  bool IsCancelled() const { return cancelled.load(std::memory_order_relaxed); }

  void PushChunk(std::string chunk) {
    {
      std::lock_guard<std::mutex> lk(mu);
      chunks.push_back(std::move(chunk));
    }
    cv.notify_one();
  }

  void Finish(std::vector<int32_t> out, const GenerateStats& st) {
    {
      std::lock_guard<std::mutex> lk(mu);
      output_tokens = std::move(out);
      stats = st;
      done = true;
    }
    cv.notify_one();
  }
};

// Manages lazy Q8_0 KV cache allocation, hysteresis auto-shrink, and idle memory release.
// Owned exclusively by the batch worker thread.
class KvPool {
 public:
  void Init(const ModelConfig* cfg, int max_ctx, int max_batch) {
    cfg_ = cfg;
    max_ctx_ = max_ctx;
    max_batch_ = max_batch;
    initial_cap_ = std::min(KvCache::kInitialCapacity, max_ctx);
  }

  int initial_cap() const { return initial_cap_; }

  std::unique_ptr<KvCache> Acquire() {
    if (!free_.empty()) {
      auto kv = std::move(free_.back());
      free_.pop_back();
      kv->Reset();
      return kv;
    }
    auto kv = std::make_unique<KvCache>();
    kv->Init(*cfg_, max_ctx_);
    return kv;
  }

  void Release(std::unique_ptr<KvCache> kv, int peak_len) {
    if (!kv) return;
    if (kv->capacity() > initial_cap_) {
      if (peak_len <= initial_cap_) {
        if (++short_streak_ >= kShrinkAfterShortRuns) {
          kv->ShrinkToInitial();
          short_streak_ = 0;
        }
      } else {
        short_streak_ = 0;
      }
    }
    if (static_cast<int>(free_.size()) >= max_batch_) return;
    kv->Reset();
    free_.push_back(std::move(kv));
  }

  // When completely idle, keep at most 1 warm KV cache (preferring the smallest capacity)
  // and shrink the scratchpad attention buffer if no expanded cache remains.
  void TrimIdle(Scratchpad& sp) {
    if (free_.size() > 1) {
      auto smallest = std::min_element(
          free_.begin(), free_.end(),
          [](const auto& a, const auto& b) { return a->capacity() < b->capacity(); });
      std::iter_swap(free_.begin(), smallest);
      free_.resize(1);
    }
    if (free_.empty() || free_[0]->capacity() <= initial_cap_) {
      sp.ShrinkAtt(initial_cap_);
    }
  }

 private:
  static constexpr int kShrinkAfterShortRuns = 8;

  const ModelConfig* cfg_ = nullptr;
  int max_ctx_ = 0;
  int max_batch_ = 1;
  int initial_cap_ = 0;
  int short_streak_ = 0;
  std::vector<std::unique_ptr<KvCache>> free_;
};

struct ActiveSlot {
  enum class Phase { kPrefill, kDecode };

  std::shared_ptr<Request> req;
  std::unique_ptr<KvCache> kv;
  Sampler sampler;
  std::vector<int32_t> history;
  std::vector<int32_t> generated;
  std::string utf8_pending;

  Phase phase = Phase::kPrefill;
  int n_prompt = 0;
  int prefill_pos = 0;
  int pos = 0;
  int32_t next_input_token = 0;
  int logit_slot = -1;

  Clock::time_point t_prefill_start{};
  Clock::time_point t_prefill_end{};
  Clock::time_point t_decode_start{};

  void EmitToken(const BpeTokenizer& tokenizer, int32_t token_id) {
    if (!req->want_stream || req->IsCancelled()) return;
    utf8_pending += tokenizer.DecodeToken(token_id, true);
    const size_t emit_len = Utf8CompletePrefixLen(utf8_pending);
    if (emit_len == 0) return;
    if (emit_len == utf8_pending.size()) {
      req->PushChunk(std::move(utf8_pending));
      utf8_pending.clear();
    } else {
      req->PushChunk(utf8_pending.substr(0, emit_len));
      utf8_pending.erase(0, emit_len);
    }
  }

  void FlushStream() {
    if (req->want_stream && !req->IsCancelled() && !utf8_pending.empty()) {
      req->PushChunk(std::move(utf8_pending));
      utf8_pending.clear();
    }
  }

  GenerateStats BuildStats(Clock::time_point now) const {
    GenerateStats st;
    st.prompt_tokens = n_prompt;
    st.generated_tokens = static_cast<int>(generated.size());
    if (phase == Phase::kPrefill) {
      st.prefill_ms = std::chrono::duration<double, std::milli>(now - t_prefill_start).count();
    } else {
      st.prefill_ms =
          std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
      st.decode_ms = std::chrono::duration<double, std::milli>(now - t_decode_start).count();
    }
    return st;
  }
};

}  // namespace

struct Engine::Impl {
  GgufFile gguf;
  ModelWeights weights;
  BpeTokenizer tokenizer;
  ModelInfo info;
  int max_ctx = 32768;
  int max_batch = 8;

  // Owned exclusively by `worker` thread once started.
  std::unique_ptr<hwy::ThreadPool> pool;
  Scratchpad sp;
  KvPool kv_pool;

  // Request submission queue (protected by `mu`).
  mutable std::mutex mu;
  mutable std::condition_variable cv;
  mutable std::deque<std::shared_ptr<Request>> pending;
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

  void CompleteSlot(std::vector<ActiveSlot>& active, size_t idx) {
    ActiveSlot& slot = active[idx];
    slot.FlushStream();
    const GenerateStats st = slot.BuildStats(Clock::now());
    const int peak_len = slot.kv ? slot.kv->current_len() : 0;
    slot.req->Finish(std::move(slot.generated), st);
    kv_pool.Release(std::move(slot.kv), peak_len);
    active.erase(active.begin() + static_cast<ptrdiff_t>(idx));
  }

  // Returns false when the engine is shutting down and all queued work is drained.
  bool WaitAndAdmit(std::vector<ActiveSlot>& active, bool& spinning) {
    std::unique_lock<std::mutex> lk(mu);
    if (active.empty() && pending.empty()) {
      if (spinning) {
        pool->SetWaitMode(hwy::PoolWaitMode::kBlock);
        spinning = false;
      }
      kv_pool.TrimIdle(sp);
      cv.wait(lk, [&]() { return stop || !pending.empty(); });
      if (stop && pending.empty()) return false;
    }

    while (static_cast<int>(active.size()) < max_batch && !pending.empty()) {
      auto req = std::move(pending.front());
      pending.pop_front();
      const int n_prompt = static_cast<int>(req->prompt_tokens.size());
      if (req->IsCancelled()) {
        req->Finish({}, {});
        continue;
      }
      ActiveSlot slot;
      slot.req = std::move(req);
      slot.kv = kv_pool.Acquire();
      slot.sampler.Reset(slot.req->gen_opts.seed);
      slot.n_prompt = n_prompt;
      slot.history = slot.req->prompt_tokens;
      slot.t_prefill_start = Clock::now();
      active.push_back(std::move(slot));
    }
    return true;
  }

  void DropCancelled(std::vector<ActiveSlot>& active) {
    for (size_t i = 0; i < active.size();) {
      if (active[i].req->IsCancelled()) {
        CompleteSlot(active, i);
      } else {
        ++i;
      }
    }
  }

  void BuildBatch(std::vector<ActiveSlot>& active, std::vector<BatchToken>& items) {
    items.clear();
    int n_logits = 0;
    int max_att_needed = kv_pool.initial_cap();

    // Priority 1: all Decode slots (1 token each, keeps streaming latency smooth).
    for (size_t i = 0; i < active.size();) {
      ActiveSlot& slot = active[i];
      slot.logit_slot = -1;
      if (slot.phase != ActiveSlot::Phase::kDecode) {
        ++i;
        continue;
      }
      if (!slot.kv->Reserve(slot.pos + 1)) {
        CompleteSlot(active, i);
        continue;
      }
      max_att_needed = std::max(max_att_needed, slot.kv->capacity());
      slot.logit_slot = n_logits++;
      items.push_back(BatchToken{slot.next_input_token, slot.pos, slot.kv.get(), slot.logit_slot});
      ++i;
    }

    // Priority 2: Chunked Prefill fills remaining token budget (Scratchpad::kPrefillBatch = 128).
    int budget = Scratchpad::kPrefillBatch - static_cast<int>(items.size());
    for (size_t i = 0; i < active.size() && budget > 0;) {
      ActiveSlot& slot = active[i];
      if (slot.phase != ActiveSlot::Phase::kPrefill) {
        ++i;
        continue;
      }
      const int chunk = std::min(budget, slot.n_prompt - slot.prefill_pos);
      if (!slot.kv->Reserve(slot.prefill_pos + chunk)) {
        CompleteSlot(active, i);
        continue;
      }
      max_att_needed = std::max(max_att_needed, slot.kv->capacity());
      const bool is_last = (slot.prefill_pos + chunk == slot.n_prompt);
      for (int k = 0; k < chunk; ++k) {
        const int p = slot.prefill_pos + k;
        const int lslot = (is_last && k == chunk - 1) ? (slot.logit_slot = n_logits++) : -1;
        items.push_back(
            BatchToken{slot.req->prompt_tokens[static_cast<size_t>(p)], p, slot.kv.get(), lslot});
      }
      slot.prefill_pos += chunk;
      budget -= chunk;
      ++i;
    }

    if (!items.empty()) {
      sp.EnsureAttCapacity(max_att_needed);
    }
  }

  void ProcessOutputs(std::vector<ActiveSlot>& active) {
    const int vocab_size = weights.config.vocab_size;
    for (size_t i = 0; i < active.size();) {
      ActiveSlot& slot = active[i];
      if (slot.logit_slot < 0) {
        ++i;
        continue;
      }

      if (slot.phase == ActiveSlot::Phase::kPrefill) {
        slot.t_prefill_end = Clock::now();
        slot.t_decode_start = slot.t_prefill_end;
        slot.pos = slot.n_prompt;
      } else {
        ++slot.pos;
      }

      float* logits =
          sp.logits.get() + static_cast<size_t>(slot.logit_slot) * static_cast<size_t>(vocab_size);
      const int32_t next_id =
          slot.sampler.Sample(logits, vocab_size, slot.history, slot.req->gen_opts);

      bool done = tokenizer.IsStopToken(next_id);
      if (!done) {
        slot.generated.push_back(next_id);
        slot.history.push_back(next_id);
        slot.EmitToken(tokenizer, next_id);

        if (static_cast<int>(slot.generated.size()) >= slot.req->gen_opts.max_new_tokens ||
            slot.pos >= max_ctx || slot.req->IsCancelled()) {
          done = true;
        } else {
          slot.phase = ActiveSlot::Phase::kDecode;
          slot.next_input_token = next_id;
        }
      }

      if (done) {
        CompleteSlot(active, i);
      } else {
        ++i;
      }
    }
  }

  void WorkerLoop() {
    std::vector<ActiveSlot> active;
    active.reserve(static_cast<size_t>(max_batch));
    std::vector<BatchToken> items;
    items.reserve(static_cast<size_t>(Scratchpad::kPrefillBatch));
    bool spinning = false;

    while (WaitAndAdmit(active, spinning)) {
      if (active.empty()) continue;
      if (!spinning) {
        pool->SetWaitMode(hwy::PoolWaitMode::kSpin);
        spinning = true;
      }
      DropCancelled(active);
      if (active.empty()) continue;

      BuildBatch(active, items);
      if (items.empty()) continue;

      ForwardBatch(weights, sp, *pool, items.data(), static_cast<int>(items.size()));
      ProcessOutputs(active);
    }

    if (spinning) {
      pool->SetWaitMode(hwy::PoolWaitMode::kBlock);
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
  impl->info.architecture = cfg.architecture;
  impl->info.name = cfg.name;
  impl->info.num_layers = cfg.num_layers;
  impl->info.hidden_size = cfg.hidden_size;
  impl->info.intermediate_size = cfg.intermediate_size;
  impl->info.num_heads = cfg.num_heads;
  impl->info.num_kv_heads = cfg.num_kv_heads;
  impl->info.head_dim = cfg.head_dim;
  impl->info.vocab_size = cfg.vocab_size;
  impl->info.max_position_embeddings = cfg.max_position_embeddings;
  impl->info.rope_freq_base = cfg.rope_freq_base;

  impl->max_ctx = std::clamp(opts.max_context > 0 ? opts.max_context : EngineOptions{}.max_context,
                             2, std::max(2, cfg.max_position_embeddings));
  impl->max_batch = std::clamp(opts.max_batch > 0 ? opts.max_batch : 8,
                               1, Scratchpad::kPrefillBatch);

  const int n_threads = opts.num_threads > 0 ? opts.num_threads : DetectPhysicalCores();
  const size_t workers = n_threads > 1 ? static_cast<size_t>(n_threads - 1) : 0;
  impl->pool = std::make_unique<hwy::ThreadPool>(workers);
  impl->kv_pool.Init(&cfg, impl->max_ctx, impl->max_batch);
  impl->sp.Init(cfg, impl->kv_pool.initial_cap(), impl->pool->NumWorkers(), impl->max_batch);

  impl->worker = std::thread(&Impl::WorkerLoop, impl.get());
  return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

std::vector<int32_t> Engine::GenerateTokens(
    const std::vector<int32_t>& prompt_tokens,
    const GenerateOptions& gen_opts,
    std::function<bool(const std::string&)> stream_cb,
    GenerateStats* out_stats) const {
  // The prefill pass already emits the first token. Resolve the exact output
  // budget before enqueueing so the final token also fits in the context.
  const int prompt_len = static_cast<int>(std::min<size_t>(prompt_tokens.size(), impl_->max_ctx));
  const int remaining = impl_->max_ctx - prompt_len;
  const int budget = gen_opts.max_new_tokens == -1 ? remaining : std::min(gen_opts.max_new_tokens, remaining);
  if (prompt_tokens.empty() || budget <= 0) {
    if (out_stats) {
      *out_stats = GenerateStats{};
      out_stats->prompt_tokens = prompt_len;
    }
    return {};
  }

  auto req = std::make_shared<Request>();
  req->prompt_tokens = prompt_tokens;
  req->gen_opts = gen_opts;
  req->gen_opts.max_new_tokens = budget;
  req->want_stream = static_cast<bool>(stream_cb);

  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pending.push_back(req);
  }
  impl_->cv.notify_one();

  // Caller thread consumes stream chunks (so slow I/O or Python GIL never blocks the batch worker).
  std::unique_lock<std::mutex> lk(req->mu);
  while (true) {
    req->cv.wait(lk, [&]() { return req->done || !req->chunks.empty(); });
    while (!req->chunks.empty()) {
      std::string chunk = std::move(req->chunks.front());
      req->chunks.pop_front();
      if (stream_cb && !req->IsCancelled()) {
        lk.unlock();
        bool cont = false;
        try {
          cont = stream_cb(chunk);
        } catch (...) {
          req->cancelled.store(true, std::memory_order_relaxed);
          lk.lock();
          req->cv.wait(lk, [&]() { return req->done; });
          throw;
        }
        lk.lock();
        if (!cont) {
          req->cancelled.store(true, std::memory_order_relaxed);
        }
      }
    }
    if (req->done) break;
  }

  if (out_stats) *out_stats = req->stats;
  return std::move(req->output_tokens);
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
  const auto out_ids = GenerateTokens(ids, gen_opts, std::move(stream_cb), out_stats);
  return impl_->tokenizer.Decode(out_ids, true);
}

const ModelInfo& Engine::Info() const {
  return impl_->info;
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
  return impl_->tokenizer.DecodeToken(token_id, true);
}

}  // namespace hymt
