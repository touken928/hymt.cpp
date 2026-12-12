#pragma once

#include <vector>

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "model/sampler.h"
#include "model/scratchpad.h"

namespace hymt {

// Owned by the inference worker. The original tensor stays mapped and immutable.
class LmHead {
 public:
  void Init(const TensorView& output, hwy::ThreadPool& pool);
  // A null result means full logits. Otherwise only the returned token IDs
  // have exact scores in sp.logits. The lists are valid until the next call.
  const Sampler::Candidates* Run(hwy::ThreadPool& pool, Scratchpad& sp,
                                 const std::vector<const Sampler*>& samplers);

 private:
  std::vector<int32_t> partial_;
  Sampler::Candidates candidates_[Scratchpad::kPrefillBatch];
  TensorView full_, coarse_;
  hwy::AlignedFreeUniquePtr<BlockQ2_0C[]> packed_;
  hwy::AlignedFreeUniquePtr<uint8_t[]> gathered_;
};

}  // namespace hymt
