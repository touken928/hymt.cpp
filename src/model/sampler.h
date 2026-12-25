#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hymt {

struct SamplingParams {
  int max_new_tokens = -1;
  float temperature = 0.0f;
  int top_k = 20;
  float top_p = 0.8f;
  float repetition_penalty = 1.05f;
  uint64_t seed = 42;
};

// One sampler per request. The history must outlive the sampler.
class Sampler {
 public:
  Sampler(const std::vector<int32_t>& history, const SamplingParams& options);

  bool IsGreedy() const { return opts_.temperature <= 0.0f || opts_.top_k == 1; }
  float RepetitionPenalty() const { return opts_.repetition_penalty; }
  // Collects sorted unique penalized row indices into `out_rows` (capacity >= 128).
  size_t CollectPenalizedRows(int vocab_size, const int32_t* vocab_to_row,
                              int32_t* out_rows) const;
  void Penalize(float* logits, int vocab_size, const int32_t* vocab_to_row = nullptr) const;

  using Candidates = std::array<int32_t, 128>;
  // Rank equal scores by token ID, including across disjoint worker ranges.
  struct BestFirst {
    const float* scores;
    bool operator()(int a, int b) const {
      return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    }
  };
  int32_t Sample(float* logits, int vocab_size, const Candidates* ids = nullptr);

 private:
  float NextFloat01();
  const std::vector<int32_t>& history_;
  const SamplingParams opts_;
  uint64_t rng_state_;
};

}  // namespace hymt
