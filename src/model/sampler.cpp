#include "model/sampler.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace hymt {

float Sampler::NextFloat01() {
  uint64_t x = rng_state_;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  rng_state_ = x;
  return static_cast<float>((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

size_t Sampler::CollectPenalizedRows(int vocab_size, const int32_t* vocab_to_row,
                                     int32_t* out_rows) const {
  if (repetition_penalty_ <= 1.0f || history_.empty()) return 0;
  const size_t n = std::min<size_t>(128, history_.size());
  const int32_t* tail = history_.data() + history_.size() - n;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    const int32_t tok = tail[i];
    if (tok < 0 || tok >= vocab_size) continue;
    const int32_t idx = vocab_to_row ? vocab_to_row[tok] : tok;
    if (idx < 0 || idx >= vocab_size) continue;
    out_rows[count++] = idx;
  }
  std::sort(out_rows, out_rows + count);
  return static_cast<size_t>(std::unique(out_rows, out_rows + count) - out_rows);
}

void Sampler::Penalize(float* logits, int vocab_size, const int32_t* vocab_to_row) const {
  int32_t rows[128];
  const size_t count = CollectPenalizedRows(vocab_size, vocab_to_row, rows);
  for (size_t i = 0; i < count; ++i) {
    logits[rows[i]] = ApplyPenalty(logits[rows[i]]);
  }
}

int32_t Sampler::Sample(float* logits, int vocab_size, const Candidates* ids) {
  Penalize(logits, vocab_size);
  if (ids) {
    // Rank equal scores by token ID, including across disjoint worker ranges.
    auto better = [logits](int32_t a, int32_t b) {
      return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    return *std::min_element(ids->begin(), ids->end(), better);
  }
  if (IsGreedy()) return kernels::ArgMax(logits, vocab_size);

  // Top-K selection
  constexpr int kTopK = 20;
  const int k = std::min(kTopK, vocab_size);
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(static_cast<size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    cand.emplace_back(logits[i], i);
  }

  auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
  if (k < vocab_size) {
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(), cmp);
    cand.resize(static_cast<size_t>(k));
  }
  std::sort(cand.begin(), cand.end(), cmp);

  // Temperature-scaled softmax
  const float inv_temp = 1.0f / temperature_;
  const float max_logit = cand[0].first;
  float sum = 0.0f;
  for (auto& c : cand) {
    c.first = std::exp((c.first - max_logit) * inv_temp);
    sum += c.first;
  }
  const float inv_sum = 1.0f / sum;
  for (auto& c : cand) c.first *= inv_sum;

  // Top-P (nucleus) truncation
  constexpr float kTopP = 0.8f;
  float cum = 0.0f;
  size_t cutoff = 0;
  while (cutoff < cand.size() && cum < kTopP) cum += cand[cutoff++].first;

  // Sample from truncated distribution
  const float r = NextFloat01() * cum;
  float acc = 0.0f;
  for (size_t i = 0; i < cutoff; ++i) {
    acc += cand[i].first;
    if (r <= acc) return cand[i].second;
  }
  return cand[cutoff - 1].second;
}

}  // namespace hymt
