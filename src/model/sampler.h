#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hymt {

// 0 and ~0u enable all buckets. Extra IDs are scored even outside the active span.
struct VocabFilter {
  uint32_t bucket_mask = ~0u;
  std::vector<int32_t> extra_tokens;
};

// One sampler per request. The history must outlive the sampler.
class Sampler {
 public:
  explicit Sampler(const std::vector<int32_t>& history, float temperature = 0.f,
                   float repetition_penalty = 1.05f)
      : history_(history), temperature_(temperature), repetition_penalty_(repetition_penalty) {}

  bool IsGreedy() const { return temperature_ <= 0.0f; }
  float RepetitionPenalty() const { return repetition_penalty_; }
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
  const float temperature_;
  const float repetition_penalty_;
  uint64_t rng_state_ = 42;
};

}  // namespace hymt
