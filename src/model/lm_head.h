#pragma once

#include <cstdint>
#include <vector>

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "model/sampler.h"
#include "model/scratchpad.h"

namespace hymt {

// Optional per-request coarse vocabulary filter.
// `bucket_mask` selects active row buckets (0 or ~0u = all); `extra_tokens` lists
// additional vocab IDs to score even when their bucket is masked out.
struct VocabFilter {
  uint32_t bucket_mask = ~0u;
  const std::vector<int32_t>* extra_tokens = nullptr;
};

// Owned by the inference worker. The original tensor stays mapped and immutable.
class LmHead {
 public:
  static constexpr int kMaxBuckets = 32;

  void Init(const TensorView& output, hwy::ThreadPool& pool,
            const std::vector<uint8_t>* row_buckets = nullptr);
  // A null result means full logits. Otherwise only the returned token IDs
  // have exact scores in sp.logits. The lists are valid until the next call.
  const Sampler::Candidates* Run(hwy::ThreadPool& pool, Scratchpad& sp,
                                 const std::vector<const Sampler*>& samplers,
                                 const std::vector<VocabFilter>* filters = nullptr);

 private:
  struct ScoredCand {
    float score;
    int32_t vocab;
  };
  struct alignas(64) WorkerHeap {
    ScoredCand heap[std::tuple_size<Sampler::Candidates>::value];
    int count = 0;
  };

  int num_buckets_ = 1;
  std::vector<int32_t> partial_;
  std::vector<WorkerHeap> worker_heaps_;
  std::vector<int32_t> row_to_vocab_;
  std::vector<int32_t> vocab_to_row_;
  std::vector<int32_t> extra_rows_;
  std::vector<ActQ2_0C> q_extra_;
  size_t bucket_begin_[kMaxBuckets + 1] = {};
  Sampler::Candidates candidates_[Scratchpad::kPrefillBatch];
  TensorView full_, coarse_;
  hwy::AlignedFreeUniquePtr<BlockQ2_0C[]> packed_;
  hwy::AlignedFreeUniquePtr<uint8_t[]> gathered_;
};

}  // namespace hymt
