#include "engine/request.h"

#include <utility>

namespace hymt {
namespace {

// Replace malformed subsequences with U+FFFD. Unless final, leave an incomplete
// trailing scalar in the string and return the length ready for delivery.
size_t NormalizeUtf8(std::string& s, bool final) {
  size_t i = 0;
  std::string clean;
  size_t start = 0;
  while (i < s.size()) {
    const unsigned char lead = s[i];
    if (lead < 0x80) {
      ++i;
      continue;
    }
    const size_t width = lead < 0xC2 || lead > 0xF4 ? 0 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    size_t n = 1;
    while (n < width && i + n < s.size()) {
      const unsigned char b = s[i + n];
      if (b < 0x80 || b > 0xBF) break;
      // Exclude overlong sequences, surrogate code points and values above U+10FFFF.
      if (n == 1 && ((lead == 0xE0 && b < 0xA0) || (lead == 0xED && b >= 0xA0) ||
                     (lead == 0xF0 && b < 0x90) || (lead == 0xF4 && b >= 0x90)))
        break;
      ++n;
    }
    if (n == width) {
      i += n;
      continue;
    }
    if (!final && n < width && i + n == s.size()) break;
    clean.append(s, start, i - start).append("\xEF\xBF\xBD");
    i += n;
    start = i;
  }
  const size_t pending = s.size() - i;
  if (start) {
    clean.append(s, start);
    s.swap(clean);
  }
  return s.size() - pending;
}

}  // namespace

Request::Request(std::vector<int32_t> prompt, float temperature, int budget, VocabFilter vocab,
                 const std::atomic<bool>* cancel)
    : history_(std::move(prompt)),
      max_tokens_(static_cast<int>(history_.size()) + budget),
      sampler(history_, temperature),
      prompt_len(static_cast<int>(history_.size())),
      filter(std::move(vocab)),
      external_cancel_(cancel) {}

bool Request::IsCancelled() const {
  return cancelled_.load(std::memory_order_relaxed) ||
         (external_cancel_ && external_cancel_->load(std::memory_order_relaxed));
}

std::optional<Completion> Request::Append(int32_t token, std::string_view bytes) {
  history_.push_back(token);
  if (!bytes.empty()) {
    std::lock_guard lock(mu_);
    pieces_.push_back(bytes);
    if (pieces_.size() == 1) cv_.notify_one();
  }
  if (IsCancelled()) return Completion::Cancelled;
  if (static_cast<int>(history_.size()) >= max_tokens_) return Completion::Length;
  return std::nullopt;
}

void Request::Finish(Completion reason, double prefill_ms, double decode_ms) {
  std::lock_guard lock(mu_);
  prefill_ms_ = prefill_ms;
  decode_ms_ = decode_ms;
  reason_ = reason;
  // Notify under the lock. As soon as Wait sees completion it may destroy this request.
  cv_.notify_one();
}

Completion Request::Wait(const StreamCallback& callback, Generation& output) {
  std::string pending;
  auto deliver = [&](bool final) {
    const size_t len = NormalizeUtf8(pending, final);
    if (!len) return;
    const std::string_view chunk(pending.data(), len);
    output.text.append(chunk);
    if (callback && !IsCancelled() && !callback(chunk))
      cancelled_.store(true, std::memory_order_relaxed);
    pending.erase(0, len);
  };

  std::deque<std::string_view> ready;
  std::unique_lock lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return reason_ || (callback && !pieces_.empty()); });
    const bool done = reason_.has_value();
    ready.swap(pieces_);
    lock.unlock();
    for (auto bytes : ready) {
      pending.append(bytes);
      if (callback) deliver(false);
    }
    if (done) break;
    ready.clear();
    lock.lock();
  }
  deliver(true);
  output.generated_tokens = static_cast<int>(history_.size()) - prompt_len;
  output.prefill_ms = prefill_ms_;
  output.prefill_tokens = prefill_tokens;
  output.decode_steps = decode_steps;
  output.decode_ms = decode_steps ? decode_ms_ : 0.0;
  if (reason_ == Completion::OutOfMemory) return *reason_;
  return IsCancelled() ? Completion::Cancelled : *reason_;
}

}  // namespace hymt
