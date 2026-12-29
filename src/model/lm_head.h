#pragma once

#include <cstdint>
#include <vector>

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "kernels/kernels.h"
#include "model/sampler.h"
#include "model/scratchpad.h"

namespace hymt {

// Borrowed for one batch. Each normalized output row has one sampling policy.
struct LmHeadInput {
  const Sampler& sampler;
  const VocabFilter* filter = nullptr;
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
                                 const std::vector<LmHeadInput>& inputs);

 private:
  struct Candidate {
    float score;
    int32_t vocab;
    bool operator<(const Candidate& b) const {
      return score != b.score ? score > b.score : vocab < b.vocab;
    }
  };
  struct alignas(64) TopK {
    void Push(Candidate cand);
    void Add(const float* scores, size_t begin, size_t end, const int32_t* r2v);
    Candidate heap[std::tuple_size<Sampler::Candidates>::value];
    int count = 0;
  };

  int num_buckets_ = 1;
  std::vector<TopK> heaps_;
  std::vector<int32_t> row_to_vocab_;
  std::vector<int32_t> vocab_to_row_;
  std::vector<int32_t> extra_rows_;
  size_t bucket_begin_[kMaxBuckets + 1] = {};
  Sampler::Candidates candidates_[Scratchpad::kDecodeSlots];
  TensorView full_;
  kernels::CoarseQ2 coarse_{};
  hwy::AlignedFreeUniquePtr<kernels::Q2Quad[]> packed_;
  hwy::AlignedFreeUniquePtr<uint8_t[]> gathered_;
};

}  // namespace hymt
