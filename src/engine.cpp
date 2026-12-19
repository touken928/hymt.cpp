#include "hymt/engine.h"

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
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_set>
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

// Universal 4-bucket vocabulary layout where every target language forms ONE contiguous span:
//   0 CJK          : Hanzi/Kanji and CJK punctuation/fullwidth
//   1 Common       : special/stop, partial UTF-8 bytes, short/non-alpha ASCII, common punctuation
//   2 OtherScripts : all other non-ASCII scripts (Kana, Hangul, LatinExt, Cyrillic, Arabic, etc.)
//   3 AsciiWord    : multi-letter pure-ASCII words (len >= 3, >= 2 letters)
// Spans: ZH=[0..1], JA=[0..2], RU/KO/AR/TH=[1..2], EN/FR/DE/ES=[1..3], Chat=[0..3].
enum ScriptBucket : uint8_t {
  kBucketCjk = 0,
  kBucketCommon = 1,
  kBucketOtherScripts = 2,
  kBucketAsciiWord = 3,
};

bool NextUtf8Codepoint(const std::string& s, size_t& i, uint32_t& cp) {
  const uint8_t c = static_cast<uint8_t>(s[i]);
  if (c < 0x80) {
    cp = c;
    i += 1;
    return true;
  }
  const size_t len = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
  if (len == 0 || i + len > s.size()) return false;
  cp = c & (0xFFu >> (len + 1));
  for (size_t k = 1; k < len; ++k) {
    const uint8_t ck = static_cast<uint8_t>(s[i + k]);
    if ((ck & 0xC0) != 0x80) return false;
    cp = (cp << 6) | (ck & 0x3F);
  }
  static constexpr uint32_t kMinCp[5] = {0, 0, 0x80, 0x800, 0x10000};
  i += len;
  return cp >= kMinCp[len] && cp <= 0x10FFFF;
}

std::vector<uint8_t> ClassifyVocabBuckets(const BpeTokenizer& tokenizer, int vocab_size) {
  std::vector<uint8_t> buckets(static_cast<size_t>(vocab_size), kBucketCommon);
  for (int32_t id = 0; id < vocab_size; ++id) {
    if (tokenizer.IsSpecialToken(id) || tokenizer.IsStopToken(id)) continue;
    const std::string s = tokenizer.DecodeToken(id, false);
    if (s.empty()) continue;

    bool all_ascii = true, has_cjk = false, has_other = false, valid_utf8 = true;
    int ascii_letters = 0;
    for (size_t i = 0; i < s.size();) {
      uint32_t cp = 0;
      if (!NextUtf8Codepoint(s, i, cp)) {
        valid_utf8 = false;
        break;
      }
      if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) ++ascii_letters;
        continue;
      }
      all_ascii = false;
      if ((cp >= 0x00A0 && cp <= 0x00BF) || (cp >= 0x2000 && cp <= 0x20CF) ||
          (cp >= 0x2190 && cp <= 0x21FF)) {
        continue;
      }
      if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
          (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF00 && cp <= 0xFFEF) ||
          (cp >= 0x20000 && cp <= 0x2A6DF)) {
        has_cjk = true;
      } else {
        has_other = true;
      }
    }
    if (!valid_utf8) {
      buckets[id] = kBucketCommon;
    } else if (all_ascii) {
      buckets[id] = (ascii_letters >= 2 && s.size() >= 3) ? kBucketAsciiWord : kBucketCommon;
    } else if (has_other) {
      buckets[id] = kBucketOtherScripts;
    } else if (has_cjk) {
      buckets[id] = kBucketCjk;
    }
  }
  return buckets;
}

uint32_t TargetLangBucketMask(const std::string& target_lang) {
  std::string key;
  key.reserve(target_lang.size());
  for (unsigned char c : target_lang) {
    if (!std::isspace(c)) key.push_back(static_cast<char>(std::tolower(c)));
  }
  auto is_any = [&](std::initializer_list<std::string_view> list) {
    return std::find(list.begin(), list.end(), key) != list.end();
  };
  constexpr uint32_t kCommon = 1u << kBucketCommon;
  constexpr uint32_t kCjk = 1u << kBucketCjk;
  constexpr uint32_t kOther = 1u << kBucketOtherScripts;
  constexpr uint32_t kAscii = 1u << kBucketAsciiWord;

  if (is_any({"chinese", "zh", "zh-cn", "zh-tw", "zh-hk", "zh-hans", "zh-hant",
              "simplifiedchinese", "traditionalchinese", "cantonese", "中文", "简体中文",
              "繁体中文", "粤语"})) {
    return kCommon | kCjk;
  }
  if (is_any({"japanese", "ja", "jp", "日语", "日文"})) {
    return kCommon | kCjk | kOther;
  }
  if (is_any({"english", "en", "french", "fr", "german", "de", "spanish", "es", "portuguese",
              "pt", "italian", "it", "dutch", "nl", "polish", "pl", "czech", "cs", "turkish",
              "tr", "vietnamese", "vi", "indonesian", "id", "malay", "ms", "swedish", "sv",
              "norwegian", "no", "danish", "da", "finnish", "fi", "romanian", "ro", "hungarian",
              "hu", "filipino", "tagalog", "tl", "英语", "英文", "法语", "德语", "西班牙语",
              "葡萄牙语", "意大利语", "荷兰语", "波兰语", "捷克语", "土耳其语", "越南语",
              "印尼语", "印度尼西亚语", "马来语", "瑞典语", "菲律宾语"})) {
    return kCommon | kOther | kAscii;
  }
  if (is_any({"russian", "ru", "korean", "ko", "kr", "arabic", "ar", "thai", "th", "hindi", "hi",
              "ukrainian", "uk", "persian", "fa", "urdu", "ur", "greek", "el", "hebrew", "he",
              "bengali", "bn", "burmese", "my", "khmer", "km", "tibetan", "bo", "俄语", "俄文",
              "韩语", "韩文", "阿拉伯语", "泰语", "印地语", "乌克兰语", "波斯语", "希腊语",
              "希伯来语", "藏语"})) {
    return kCommon | kOther;
  }
  return ~0u;
}

std::vector<int32_t> CollectPromptExtraTokens(const BpeTokenizer& tokenizer,
                                              const std::vector<uint8_t>& vocab_buckets,
                                              uint32_t bucket_mask,
                                              const std::vector<int32_t>& prompt_ids,
                                              const std::string& source_text) {
  if (bucket_mask == ~0u || vocab_buckets.empty()) return {};

  std::vector<int32_t> extras;
  auto add_id = [&](int32_t id) {
    if (id >= 0 && static_cast<size_t>(id) < vocab_buckets.size() &&
        !(bucket_mask & (1u << vocab_buckets[id]))) {
      extras.push_back(id);
    }
  };
  for (int32_t id : prompt_ids) add_id(id);

  // When English word tokens are pruned, preserve both no-space and leading-space forms of
  // source ASCII identifiers so code/paths/names remain exact.
  if (!(bucket_mask & (1u << kBucketAsciiWord))) {
    std::unordered_set<std::string> seen;
    for (size_t i = 0; i < source_text.size() && seen.size() < 256;) {
      if (!std::isalnum(static_cast<unsigned char>(source_text[i]))) {
        ++i;
        continue;
      }
      const size_t start = i;
      int letters = 0;
      while (i < source_text.size() && std::isalnum(static_cast<unsigned char>(source_text[i]))) {
        if (std::isalpha(static_cast<unsigned char>(source_text[i]))) ++letters;
        ++i;
      }
      if (letters >= 2 && i - start >= 3) {
        std::string word = source_text.substr(start, i - start);
        if (seen.insert(word).second) {
          for (int32_t id : tokenizer.Encode(word, false)) add_id(id);
          for (int32_t id : tokenizer.Encode(" " + word, false)) add_id(id);
        }
      }
    }
  }
  std::sort(extras.begin(), extras.end());
  extras.erase(std::unique(extras.begin(), extras.end()), extras.end());
  return extras;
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
  Request(const std::vector<int32_t>& prompt, const GenerateOptions& opts, int budget, bool stream,
          uint32_t mask = ~0u, std::vector<int32_t> extras = {})
      : history(prompt), sampler(history, opts), prompt_len(static_cast<int>(prompt.size())),
        max_tokens(prompt_len + budget), want_stream(stream), bucket_mask(mask),
        extra_tokens(std::move(extras)) {}

  std::vector<int32_t> history;
  Sampler sampler;
  const int prompt_len;
  const int max_tokens;  // Prompt and generation together.
  const bool want_stream;
  const uint32_t bucket_mask;
  const std::vector<int32_t> extra_tokens;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> chunks;
  GenerateStats stats;
  std::atomic<bool> cancelled{false};
  bool done = false;

  bool InPrefill() const { return static_cast<int>(history.size()) == prompt_len; }
  bool IsCancelled() const { return cancelled.load(std::memory_order_relaxed); }

  void PushChunk(std::string chunk) {
    {
      std::lock_guard<std::mutex> lk(mu);
      chunks.push_back(std::move(chunk));
    }
    cv.notify_one();
  }

  void Finish(const GenerateStats& st) {
    {
      std::lock_guard<std::mutex> lk(mu);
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
  void Init(const ModelConfig* cfg, int max_ctx) {
    cfg_ = cfg;
    max_ctx_ = max_ctx;
    initial_cap_ = std::min(KvCache::kInitialCapacity, max_ctx);
  }

  int initial_cap() const { return initial_cap_; }

  std::unique_ptr<KvCache> Acquire(const std::vector<int32_t>& prompt) {
    if (!free_.empty()) {
      auto best = free_.end() - 1;
      size_t matched = 0;
      // Leave a suffix for logits and keep packed prefill for short prompts.
      const size_t limit = prompt.size() > 4 ? prompt.size() - 4 : 0;
      for (auto it = free_.begin(); it != free_.end(); ++it) {
        const auto& ids = it->prompt;
        const size_t n = std::min(limit, ids.size());
        if (n <= matched) continue;
        const auto end = std::mismatch(ids.begin(), ids.begin() + n, prompt.begin()).first;
        const size_t common = static_cast<size_t>(end - ids.begin());
        if (common > matched) {
          matched = common;
          best = it;
        }
      }
      auto kv = std::move(best->kv);
      free_.erase(best);
      kv->set_current_len(static_cast<int>(matched));
      return kv;
    }
    auto kv = std::make_unique<KvCache>();
    kv->Init(*cfg_, max_ctx_);
    return kv;
  }

  void Release(std::unique_ptr<KvCache> kv, const Request& req) {
    if (kv->capacity() > initial_cap_) {
      if (kv->current_len() <= initial_cap_) {
        if (++short_streak_ >= kShrinkAfterShortRuns) {
          kv->ShrinkToInitial();
          short_streak_ = 0;
        }
      } else {
        short_streak_ = 0;
      }
    }
    // Only index committed prompt positions, never generated or cancelled suffixes.
    auto& entry = free_.emplace_back();
    const int n = std::min(kv->current_len(), req.prompt_len);
    entry.prompt.assign(req.history.begin(), req.history.begin() + n);
    entry.kv = std::move(kv);
  }

  // When completely idle, keep at most 1 warm KV cache (preferring the smallest capacity)
  // and shrink the scratchpad attention buffer if no expanded cache remains.
  void TrimIdle(Scratchpad& sp) {
    if (free_.size() > 1) {
      auto smallest = std::min_element(
          free_.begin(), free_.end(),
          [](const auto& a, const auto& b) { return a.kv->capacity() < b.kv->capacity(); });
      std::iter_swap(free_.begin(), smallest);
      free_.resize(1);
    }
    if (free_.empty() || free_[0].kv->capacity() <= initial_cap_) {
      sp.ShrinkAtt(initial_cap_);
    }
  }

 private:
  static constexpr int kShrinkAfterShortRuns = 8;

  const ModelConfig* cfg_ = nullptr;
  int max_ctx_ = 0;
  int initial_cap_ = 0;
  int short_streak_ = 0;
  struct Entry {
    std::unique_ptr<KvCache> kv;
    std::vector<int32_t> prompt;
  };
  std::vector<Entry> free_;
};

struct ActiveSlot {
  std::shared_ptr<Request> req;
  std::unique_ptr<KvCache> kv;
  std::string utf8_pending;

  int logit_slot = -1;

  Clock::time_point t_prefill_start{};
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
  ModelInfo info;
  int max_ctx = 32768;
  int max_batch = 8;

  // Owned exclusively by `worker` thread once started.
  std::unique_ptr<hwy::ThreadPool> pool;
  Scratchpad sp;
  LmHead head;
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
    slot.req->Finish(slot.BuildStats(Clock::now()));
    kv_pool.Release(std::move(slot.kv), *slot.req);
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
      if (req->IsCancelled()) {
        req->Finish({});
        continue;
      }
      auto& slot = active.emplace_back();
      slot.req = std::move(req);
      slot.kv = kv_pool.Acquire(slot.req->history);
      slot.t_prefill_start = Clock::now();
    }
    return true;
  }

  void BuildBatch(std::vector<ActiveSlot>& active, std::vector<BatchToken>& items,
                  std::vector<const Sampler*>& outputs, std::vector<VocabFilter>& filters) {
    items.clear();
    outputs.clear();
    filters.clear();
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
            CompleteSlot(active, i);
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
          CompleteSlot(active, i);
          continue;
        }
        capacity = std::max(capacity, slot.kv->capacity());
        for (int p = begin; p < end; ++p)
          items.push_back({history[p], p, slot.kv.get()});
        if (end == size) {
          slot.logit_slot = static_cast<int>(outputs.size());
          items.back().logit_slot = slot.logit_slot;
          outputs.push_back(&slot.req->sampler);
          filters.push_back({slot.req->bucket_mask,
                             slot.req->extra_tokens.empty() ? nullptr : &slot.req->extra_tokens});
        }
        budget -= end - begin;
        ++i;
      }
    }
    if (!items.empty()) sp.EnsureAttCapacity(capacity);
  }

  void ProcessOutputs(std::vector<ActiveSlot>& active, const Sampler::Candidates* candidates) {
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
        slot.EmitToken(tokenizer, next_id);

        done = static_cast<int>(req.history.size()) >= req.max_tokens || req.IsCancelled();
      }

      if (done) CompleteSlot(active, i);
      else ++i;
    }
  }

  std::vector<int32_t> RunRequest(const std::vector<int32_t>& prompt_tokens,
                                  const GenerateOptions& gen_opts,
                                  std::function<bool(const std::string&)> stream_cb,
                                  GenerateStats* out_stats,
                                  uint32_t bucket_mask,
                                  std::vector<int32_t> extra_tokens) {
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
                                         static_cast<bool>(stream_cb), bucket_mask,
                                         std::move(extra_tokens));

    {
      std::lock_guard<std::mutex> lk(mu);
      pending.push_back(req);
    }
    cv.notify_one();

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
    return {req->history.begin() + prompt_len, req->history.end()};
  }

  void WorkerLoop() {
    std::vector<ActiveSlot> active;
    active.reserve(static_cast<size_t>(max_batch));
    std::vector<BatchToken> items;
    items.reserve(static_cast<size_t>(Scratchpad::kPrefillBatch));
    std::vector<const Sampler*> outputs;
    outputs.reserve(max_batch);
    std::vector<VocabFilter> filters;
    filters.reserve(max_batch);
    bool spinning = false;

    while (WaitAndAdmit(active, spinning)) {
      BuildBatch(active, items, outputs, filters);
      if (items.empty()) continue;
      if (!spinning) {
        pool->SetWaitMode(hwy::PoolWaitMode::kSpin);
        spinning = true;
      }

      ForwardBatch(weights, sp, *pool, items.data(), static_cast<int>(items.size()));
      if (outputs.empty()) continue;
      const auto* candidates = head.Run(*pool, sp, outputs, &filters);
      ProcessOutputs(active, candidates);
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
  return impl_->RunRequest(prompt_tokens, gen_opts, std::move(stream_cb), out_stats, ~0u, {});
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
  const uint32_t mask = TargetLangBucketMask(target_lang);
  auto extras =
      CollectPromptExtraTokens(impl_->tokenizer, impl_->vocab_buckets, mask, ids, text);
  const auto out_ids = impl_->RunRequest(ids, gen_opts, std::move(stream_cb), out_stats,
                                         mask, std::move(extras));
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
