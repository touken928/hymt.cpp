#pragma once

#include <vector>

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "model/scratchpad.h"

namespace hymt {

class Sampler;

// Owned by the inference worker. The original tensor stays mapped and immutable.
class LmHead {
 public:
  void Init(const TensorView& output, hwy::ThreadPool& pool);
  void Run(hwy::ThreadPool& pool, Scratchpad& sp, const std::vector<const Sampler*>& samplers);

 private:
  static constexpr int kCandidates = 128;
  TensorView full_, coarse_;
  hwy::AlignedFreeUniquePtr<BlockQ2_0C[]> packed_;
  hwy::AlignedFreeUniquePtr<uint8_t[]> gathered_;
};

}  // namespace hymt
