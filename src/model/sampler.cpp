#include "model/sampler.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace hymt {

Sampler::Sampler(uint64_t seed) { Reset(seed); }

void Sampler::Reset(uint64_t seed) {
  rng_state_ = (seed == 0) ? 0x9E3779B97F4A7C15ULL : seed;
}

float Sampler::NextFloat01() {
  uint64_t x = rng_state_;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  rng_state_ = x;
  return static_cast<float>((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

int32_t Sampler::Sample(float* logits,
                        int vocab_size,
                        const std::vector<int32_t>& history,
                        const GenerateOptions& opts) {
  // 1. Apply repetition penalty to recently generated / prompt tokens
  if (opts.repetition_penalty > 1.0f && !history.empty()) {
    const float pen = opts.repetition_penalty;
    // Deduplicate window of last 128 tokens to avoid double-penalizing the same ID
    const size_t start = history.size() > 128 ? history.size() - 128 : 0;
    std::vector<int32_t> seen(history.begin() + static_cast<ptrdiff_t>(start), history.end());
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (int32_t id : seen) {
      if (id >= 0 && id < vocab_size) {
        if (logits[id] > 0.0f) {
          logits[id] /= pen;
        } else {
          logits[id] *= pen;
        }
      }
    }
  }

  // 2. Greedy decoding fast path
  if (opts.temperature <= 0.0f || opts.top_k == 1) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
      if (logits[i] > best_val) {
        best_val = logits[i];
        best_id = i;
      }
    }
    return best_id;
  }

  // 3. Top-K selection
  const int k = (opts.top_k > 0 && opts.top_k < vocab_size) ? opts.top_k : vocab_size;
  std::vector<std::pair<float, int32_t>> cand;
  cand.reserve(static_cast<size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    cand.emplace_back(logits[i], i);
  }

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first > b.first;
  };
  if (k < vocab_size) {
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(), cmp);
    cand.resize(static_cast<size_t>(k));
  }
  std::sort(cand.begin(), cand.end(), cmp);

  // 4. Temperature-scaled softmax
  const float inv_temp = 1.0f / opts.temperature;
  const float max_logit = cand[0].first;
  float sum = 0.0f;
  for (auto& c : cand) {
    c.first = std::exp((c.first - max_logit) * inv_temp);
    sum += c.first;
  }
  const float inv_sum = 1.0f / sum;
  for (auto& c : cand) c.first *= inv_sum;

  // 5. Top-P (nucleus) truncation
  float cum = 0.0f;
  size_t cutoff = cand.size();
  if (opts.top_p > 0.0f && opts.top_p < 1.0f) {
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += cand[i].first;
      if (cum >= opts.top_p) {
        cutoff = i + 1;
        break;
      }
    }
  } else {
    cum = 1.0f;
  }

  // 6. Sample from truncated distribution
  const float r = NextFloat01() * cum;
  float acc = 0.0f;
  for (size_t i = 0; i < cutoff; ++i) {
    acc += cand[i].first;
    if (r <= acc) return cand[i].second;
  }
  return cand[cutoff - 1].second;
}

}  // namespace hymt
