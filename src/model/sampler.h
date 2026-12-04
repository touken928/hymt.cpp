#pragma once

#include "hymt/engine.h"

#include <cstdint>
#include <vector>

namespace hymt {

class Sampler {
 public:
  explicit Sampler(uint64_t seed = 42);

  void Reset(uint64_t seed);

  // Sample next token ID from logits[0..vocab_size-1] (may mutate logits in-place).
  int32_t Sample(float* logits,
                 int vocab_size,
                 const std::vector<int32_t>& history,
                 const GenerateOptions& opts);

 private:
  float NextFloat01();
  uint64_t rng_state_ = 42;
};

}  // namespace hymt
