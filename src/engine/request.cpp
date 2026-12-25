#include "engine/request.h"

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

void Request::EmitBytes(std::string_view bytes) {
  utf8_pending += bytes;
  const size_t len = Utf8CompletePrefixLen(utf8_pending);
  if (!len) return;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (len == utf8_pending.size()) {
      chunks.push_back(std::move(utf8_pending));
      utf8_pending.clear();
    } else {
      chunks.emplace_back(utf8_pending, 0, len);
      utf8_pending.erase(0, len);
    }
  }
  cv.notify_one();
}

void Request::Finish(const RequestStats& st) {
  {
    std::lock_guard<std::mutex> lk(mu);
    if (!IsCancelled() && !utf8_pending.empty()) chunks.push_back(std::move(utf8_pending));
    stats = st;
    done = true;
  }
  cv.notify_one();
}

std::vector<int32_t> Request::Wait(StreamFn stream_cb, void* user_data, RequestStats* out_stats) {
  bool cancelled_by_cb = false;
  std::unique_lock<std::mutex> lk(mu);
  for (;;) {
    cv.wait(lk, [&] { return done || !chunks.empty(); });
    if (chunks.empty()) break;
    std::string chunk = std::move(chunks.front());
    chunks.pop_front();

    if (!stream_cb) continue;
    lk.unlock();
    const bool keep_going = stream_cb(chunk, user_data);
    if (!keep_going) {
      cancelled_by_cb = true;
      cancelled.store(true, std::memory_order_relaxed);
    }
    lk.lock();
    if (!keep_going) {
      cv.wait(lk, [&] { return done; });
      break;
    }
  }
  if (cancelled_by_cb) stats.finish_reason = RequestFinishReason::Cancelled;
  if (out_stats) *out_stats = stats;
  return {history.begin() + prompt_len, history.end()};
}

}  // namespace hymt
