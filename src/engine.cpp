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
#include <chrono>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace hymt {

namespace {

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

}  // namespace

struct Engine::Impl {
  GgufFile gguf;
  ModelWeights weights;
  BpeTokenizer tokenizer;
  ModelInfo info;
  EngineOptions opts;
  std::unique_ptr<hwy::ThreadPool> pool;
};

struct Session::Impl {
  static constexpr int kShrinkAfterShortRuns = 8;

  const Engine::Impl* engine = nullptr;
  KvCache kv;
  Scratchpad sp;
  Sampler sampler;
  int short_run_streak = 0;

  bool EnsureCapacity(int required_len) {
    if (!kv.Reserve(required_len)) return false;
    sp.EnsureAttCapacity(kv.capacity());
    return true;
  }

  void ShrinkToInitial() {
    kv.ShrinkToInitial();
    sp.ShrinkAtt(kv.capacity());
    short_run_streak = 0;
  }
};

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

Session::Session(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Session::~Session() = default;
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

std::unique_ptr<Engine> Engine::Load(const std::string& gguf_path,
                                     const EngineOptions& opts,
                                     std::string* out_error) {
  auto impl = std::make_unique<Impl>();
  impl->opts = opts;

  if (!impl->gguf.Load(gguf_path, out_error)) {
    return nullptr;
  }
  if (!impl->weights.LoadFromGguf(impl->gguf, out_error)) {
    return nullptr;
  }
  if (!impl->tokenizer.LoadFromGguf(impl->gguf, out_error)) {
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

  int n_threads = opts.num_threads;
  if (n_threads <= 0) {
    // Detect exact physical core count (handles hybrid P+E CPUs like 4P+8E = 12 cores / 16 LPs)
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
    }
    if (phys_cores > 0) {
      n_threads = static_cast<int>(phys_cores);
    } else {
      unsigned hw = std::thread::hardware_concurrency();
      n_threads = hw >= 8 ? static_cast<int>(hw / 2) : (hw > 0 ? static_cast<int>(hw) : 4);
    }
  }
  // hwy::ThreadPool(num_worker_threads) spawns additional workers besides the main thread
  const size_t workers = n_threads > 1 ? static_cast<size_t>(n_threads - 1) : 0;
  impl->pool = std::make_unique<hwy::ThreadPool>(workers);

  return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

std::unique_ptr<Session> Engine::CreateSession(int max_context) const {
  auto s_impl = std::make_unique<Session::Impl>();
  s_impl->engine = impl_.get();
  int ctx = max_context > 0 ? max_context : impl_->opts.max_context;
  ctx = std::clamp(ctx, 2, std::max(2, impl_->weights.config.max_position_embeddings));
  s_impl->kv.Init(impl_->weights.config, ctx);
  s_impl->sp.Init(impl_->weights.config, s_impl->kv.capacity(), impl_->pool->NumWorkers());
  return std::unique_ptr<Session>(new Session(std::move(s_impl)));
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

void Session::Reset() {
  impl_->kv.Reset();
}

void Session::ShrinkToFit() {
  impl_->ShrinkToInitial();
}

std::vector<int32_t> Session::GenerateTokens(
    const std::vector<int32_t>& prompt_tokens,
    const GenerateOptions& gen_opts,
    std::function<bool(const std::string&)> stream_cb,
    GenerateStats* out_stats) {
  std::vector<int32_t> generated;
  if (prompt_tokens.empty()) return generated;

  const Engine::Impl& eng = *impl_->engine;
  impl_->kv.Reset();
  impl_->sampler.Reset(gen_opts.seed);

  const int max_ctx = impl_->kv.max_seq_len();
  const int n_prompt = std::min<int>(static_cast<int>(prompt_tokens.size()), max_ctx - 1);

  // Enable spin-wait mode during active generation to eliminate OS futex wakeup latency
  // across the ~160 ThreadPool barriers per token; restore kBlock on scope exit for 0% idle CPU.
  struct SpinGuard {
    hwy::ThreadPool& pool;
    explicit SpinGuard(hwy::ThreadPool& p) : pool(p) {
      pool.SetWaitMode(hwy::PoolWaitMode::kSpin);
    }
    ~SpinGuard() { pool.SetWaitMode(hwy::PoolWaitMode::kBlock); }
  } spin_guard(*eng.pool);

  using Clock = std::chrono::steady_clock;
  const auto t_prefill_start = Clock::now();

  // 1. Batched Prefill (up to 128-token L1-tiled 2D GEMM chunks, computing logits only on the final prompt token)
  if (n_prompt <= 0 || !impl_->EnsureCapacity(n_prompt)) {
    return generated;
  }
  ForwardPrefill(eng.weights, impl_->kv, impl_->sp, *eng.pool, prompt_tokens.data(), n_prompt);
  const auto t_prefill_end = Clock::now();

  // 2. Autoregressive Decode (zero heap allocations inside ForwardToken)
  std::vector<int32_t> history(prompt_tokens.begin(),
                               prompt_tokens.begin() + static_cast<ptrdiff_t>(n_prompt));
  const int vocab_size = eng.weights.config.vocab_size;
  const auto t_decode_start = Clock::now();

  int pos = n_prompt;
  std::string utf8_pending;
  bool stopped_by_cb = false;
  for (int step = 0; step < gen_opts.max_new_tokens && pos < max_ctx; ++step) {
    int32_t next_id = impl_->sampler.Sample(impl_->sp.logits.get(), vocab_size, history, gen_opts);
    if (eng.tokenizer.IsStopToken(next_id)) {
      break;
    }
    generated.push_back(next_id);
    history.push_back(next_id);

    if (stream_cb) {
      utf8_pending += eng.tokenizer.DecodeToken(next_id, true);
      const size_t emit_len = Utf8CompletePrefixLen(utf8_pending);
      if (emit_len > 0) {
        const bool full = (emit_len == utf8_pending.size());
        const bool cont = stream_cb(full ? utf8_pending : utf8_pending.substr(0, emit_len));
        if (full) {
          utf8_pending.clear();
        } else {
          utf8_pending.erase(0, emit_len);
        }
        if (!cont) {
          stopped_by_cb = true;
          break;
        }
      }
    }

    if (step + 1 >= gen_opts.max_new_tokens || pos + 1 >= max_ctx ||
        !impl_->EnsureCapacity(pos + 1)) {
      break;
    }
    ForwardToken(eng.weights, impl_->kv, impl_->sp, *eng.pool, next_id, pos, true);
    ++pos;
  }
  if (stream_cb && !stopped_by_cb && !utf8_pending.empty()) {
    stream_cb(utf8_pending);
  }
  const auto t_decode_end = Clock::now();

  if (out_stats) {
    out_stats->prompt_tokens = n_prompt;
    out_stats->generated_tokens = static_cast<int>(generated.size());
    out_stats->prefill_ms =
        std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    out_stats->decode_ms =
        std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
  }

  // Hysteresis auto-shrink: after kShrinkAfterShortRuns consecutive short requests,
  // release expanded KV/attention memory back to initial capacity (4096) to avoid
  // holding peak memory indefinitely while preventing thrashing on mixed traffic.
  const int initial_cap = std::min(KvCache::kInitialCapacity, max_ctx);
  if (impl_->kv.capacity() > initial_cap) {
    if (impl_->kv.current_len() <= initial_cap) {
      if (++impl_->short_run_streak >= Session::Impl::kShrinkAfterShortRuns) {
        impl_->ShrinkToInitial();
      }
    } else {
      impl_->short_run_streak = 0;
    }
  }
  return generated;
}

std::string Session::Chat(const std::string& user_prompt,
                          const std::string& system_prompt,
                          const GenerateOptions& gen_opts,
                          std::function<bool(const std::string&)> stream_cb,
                          GenerateStats* out_stats) {
  const std::string formatted = impl_->engine->tokenizer.FormatChatPrompt(user_prompt, system_prompt);
  const auto ids = impl_->engine->tokenizer.Encode(formatted, true);
  const auto out_ids = GenerateTokens(ids, gen_opts, std::move(stream_cb), out_stats);
  return impl_->engine->tokenizer.Decode(out_ids, true);
}

std::string Session::Translate(const std::string& text,
                               const std::string& target_lang,
                               const GenerateOptions& gen_opts,
                               std::function<bool(const std::string&)> stream_cb,
                               GenerateStats* out_stats) {
  const std::string formatted = impl_->engine->tokenizer.FormatTranslatePrompt(text, target_lang);
  const auto ids = impl_->engine->tokenizer.Encode(formatted, true);
  const auto out_ids = GenerateTokens(ids, gen_opts, std::move(stream_cb), out_stats);
  return impl_->engine->tokenizer.Decode(out_ids, true);
}

}  // namespace hymt
