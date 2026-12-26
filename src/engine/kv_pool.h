#pragma once

#include "model/kv_cache.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace hymt {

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

  void Release(std::unique_ptr<KvCache> kv, const std::vector<int32_t>& history, int prompt_len) {
    if (kv->capacity() > initial_cap_) {
      if (kv->current_len() <= initial_cap_) {
        if (++short_streak_ >= kShrinkAfterShortRuns) {
          kv->DropExpandedBuffers();
          short_streak_ = 0;
        }
      } else {
        short_streak_ = 0;
      }
    }
    // Only index committed prompt positions, never generated or cancelled suffixes.
    auto& entry = free_.emplace_back();
    const int n = std::min(kv->current_len(), prompt_len);
    entry.prompt.assign(history.begin(), history.begin() + n);
    entry.kv = std::move(kv);
  }

  // When completely idle, keep at most 1 warm KV cache (preferring the smallest capacity)
  // and report whether to shrink the scratchpad attention buffer if no expanded cache remains.
  bool TrimIdle() {
    if (free_.size() > 1) {
      auto smallest = std::min_element(
          free_.begin(), free_.end(),
          [](const auto& a, const auto& b) { return a.kv->capacity() < b.kv->capacity(); });
      std::iter_swap(free_.begin(), smallest);
      free_.resize(1);
    }
    return free_.empty() || free_[0].kv->capacity() <= initial_cap_;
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

}  // namespace hymt
