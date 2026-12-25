#pragma once

#include "model/sampler.h"
#include "model/vocab_filter.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string_view>
#include <utility>

namespace hymt {

// Per-request channel between caller thread and batch worker.
// Stream callbacks always execute on the caller thread so slow I/O or Python GIL never
// stalls other concurrent requests in the batch.
struct Request {
  Request(const std::vector<int32_t>& prompt, const GenerateOptions& opts, int budget, bool stream,
          VocabFilter vocab)
      : history(prompt), sampler(history, opts), prompt_len(static_cast<int>(prompt.size())),
        max_tokens(prompt_len + budget), filter(std::move(vocab)), want_stream(stream) {}

  std::vector<int32_t> history;
  Sampler sampler;
  const int prompt_len;
  const int max_tokens;  // Prompt and generation together.
  const VocabFilter filter;

  bool InPrefill() const { return static_cast<int>(history.size()) == prompt_len; }
  bool IsCancelled() const { return cancelled.load(std::memory_order_relaxed); }

  bool Streaming() const { return want_stream && !IsCancelled(); }
  void EmitBytes(std::string_view bytes);
  void Finish(const GenerateStats& st);
  std::vector<int32_t> Wait(const std::function<bool(const std::string&)>& stream_cb,
                            GenerateStats* out_stats);

 private:
  const bool want_stream;
  std::string utf8_pending;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> chunks;
  GenerateStats stats;
  std::atomic<bool> cancelled{false};
  bool done = false;
};

}  // namespace hymt
