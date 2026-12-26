#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/engine.h"
#include "model/sampler.h"

namespace hymt {

// The synchronous caller owns the request. Only the worker touches the sampling
// state between submission and Finish. Token bytes borrow the engine's vocabulary.
class Request {
  // The sampler borrows this vector for the lifetime of the request.
  std::vector<int32_t> history_;
  const int max_tokens_;

 public:
  Request(std::vector<int32_t> prompt, float temperature, int budget, VocabFilter vocab,
          const std::atomic<bool>* cancel);

  const std::vector<int32_t>& History() const { return history_; }

  int prefill_tokens = 0;
  int decode_steps = 0;
  Sampler sampler;
  const int prompt_len;
  const VocabFilter filter;

  bool InPrefill() const { return static_cast<int>(history_.size()) == prompt_len; }
  bool IsCancelled() const;

  // A token can count toward the budget even when it has no visible bytes.
  std::optional<Completion> Append(int32_t token, std::string_view bytes);
  void Finish(Completion reason, double prefill_ms = 0.0, double decode_ms = 0.0);
  Completion Wait(const StreamCallback& callback, Generation& output);

 private:
  const std::atomic<bool>* external_cancel_;
  std::atomic<bool> cancelled_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string_view> pieces_;
  double prefill_ms_ = 0.0;
  double decode_ms_ = 0.0;
  std::optional<Completion> reason_;
};

}  // namespace hymt
