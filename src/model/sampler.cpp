#include "model/sampler.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace hymt {

Sampler::Sampler(const std::vector<int32_t>& history, const GenerateOptions& options)
    : history_(history), opts_(options), rng_state_(options.seed ? options.seed : 0x9E3779B97F4A7C15ULL) {}

float Sampler::NextFloat01() {
  uint64_t x = rng_state_;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  rng_state_ = x;
  return static_cast<float>((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

void Sampler::Penalize(float* logits, int vocab_size, const int32_t* vocab_to_row) const {
  const float pen = opts_.repetition_penalty;
  if (pen <= 1.0f || history_.empty()) return;
  int32_t seen[128];
  const size_t n = std::min<size_t>(128, history_.size());
  std::copy_n(history_.data() + history_.size() - n, n, seen);
  std::sort(seen, seen + n);
  const auto end = std::unique(seen, seen + n);
  for (auto it = seen; it != end; ++it) {
    if (*it < 0 || *it >= vocab_size) continue;
    const int32_t idx = vocab_to_row ? vocab_to_row[*it] : *it;
    if (idx < 0 || idx >= vocab_size) continue;
    float& value = logits[idx];
    value = value > 0.0f ? value / pen : value * pen;
  }
}

int32_t Sampler::Sample(float* logits, int vocab_size, const Candidates* ids) {
  Penalize(logits, vocab_size);
  if (ids) return *std::min_element(ids->begin(), ids->end(), BestFirst{logits});
  if (IsGreedy()) return kernels::ArgMax(logits, vocab_size);

  // Top-K selection
  const int k = (opts_.top_k > 0 && opts_.top_k < vocab_size) ? opts_.top_k : vocab_size;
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
  const float inv_temp = 1.0f / opts_.temperature;
  const float max_logit = cand[0].first;
  float sum = 0.0f;
  for (auto& c : cand) {
    c.first = std::exp((c.first - max_logit) * inv_temp);
    sum += c.first;
  }
  const float inv_sum = 1.0f / sum;
  for (auto& c : cand) c.first *= inv_sum;

  // Top-P (nucleus) truncation
  float cum = 0.0f;
  size_t cutoff = cand.size();
  if (opts_.top_p > 0.0f && opts_.top_p < 1.0f) {
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += cand[i].first;
      if (cum >= opts_.top_p) {
        cutoff = i + 1;
        break;
      }
    }
  } else {
    cum = 1.0f;
  }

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
