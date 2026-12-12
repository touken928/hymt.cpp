#pragma once

#include "hymt/engine.h"

#include <cstdint>
#include <vector>

namespace hymt {

// One sampler per request. The history must outlive the sampler.
class Sampler {
 public:
  Sampler(const std::vector<int32_t>& history, const GenerateOptions& options);

  bool IsGreedy() const { return opts_.temperature <= 0.0f || opts_.top_k == 1; }
  void Penalize(float* logits, int vocab_size) const;
  int32_t Sample(float* logits, int vocab_size);

 private:
  float NextFloat01();
  const std::vector<int32_t>& history_;
  const GenerateOptions opts_;
  uint64_t rng_state_;
};

}  // namespace hymt
