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

size_t Sampler::CollectPenalizedRows(int vocab_size, const int32_t* vocab_to_row,
                                     int32_t* out_rows) const {
  if (opts_.repetition_penalty <= 1.0f || history_.empty()) return 0;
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
  const float pen = opts_.repetition_penalty;
  for (size_t i = 0; i < count; ++i) {
    float& value = logits[rows[i]];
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
