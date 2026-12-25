#pragma once

#include "model/sampler.h"
#include "model/vocab_filter.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hymt {

enum class RequestFinishReason : uint8_t {
  None = 0,
  Stop = 1,
  Length = 2,
  Cancelled = 3,
  OutOfMemory = 4,
};

struct RequestStats {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  RequestFinishReason finish_reason = RequestFinishReason::None;
};

// Per-request channel between caller thread and batch worker.
// Stream callbacks always execute on the caller thread so slow I/O or host runtimes
// never stall other concurrent requests in the batch.
struct Request {
  using StreamFn = bool (*)(std::string_view chunk, void* user_data);

  Request(std::vector<int32_t> prompt, const SamplingParams& opts, int budget, bool stream,
          VocabFilter vocab, std::shared_ptr<std::atomic<bool>> ext_cancel = nullptr)
      : history(std::move(prompt)),
        sampler(history, opts),
        prompt_len(static_cast<int>(history.size())),
        max_tokens(prompt_len + budget),
        filter(std::move(vocab)),
        want_stream(stream),
        external_cancel(std::move(ext_cancel)) {}

  std::vector<int32_t> history;
  Sampler sampler;
  const int prompt_len;
  const int max_tokens;  // Prompt and generation together.
  const VocabFilter filter;

  bool InPrefill() const { return static_cast<int>(history.size()) == prompt_len; }
  bool IsCancelled() const {
    return cancelled.load(std::memory_order_relaxed) ||
           (external_cancel && external_cancel->load(std::memory_order_relaxed));
  }

  bool Streaming() const { return want_stream && !IsCancelled(); }
  void EmitBytes(std::string_view bytes);
  void Finish(const RequestStats& st);
  std::vector<int32_t> Wait(StreamFn stream_cb, void* user_data, RequestStats* out_stats);

 private:
  const bool want_stream;
  std::shared_ptr<std::atomic<bool>> external_cancel;
  std::string utf8_pending;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::string> chunks;
  RequestStats stats;
  std::atomic<bool> cancelled{false};
  bool done = false;
};

}  // namespace hymt
