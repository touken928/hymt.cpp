#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "engine/engine.h"
#include "engine/kv_pool.h"
#include "model/forward.h"
#include "model/lm_head.h"

namespace hymt {

class BpeTokenizer;
class Request;

struct CpuBudget {
  size_t physical = 0;
  size_t logical = 0;
  size_t quota = 0;
};

// Selects default total inference threads for a CPU topology and quota.
int SelectDefaultThreads(const CpuBudget& cpu);

// One worker per engine. Model and tokenizer must outlive the worker.
class Scheduler {
 public:
  Scheduler(const ModelWeights& weights, const BpeTokenizer& tokenizer,
            const std::vector<uint8_t>& buckets, int max_context, int threads);
  ~Scheduler();
  bool Start();

  Completion Run(Request& request, const StreamCallback& callback, Generation& output);

 private:
  void WorkerLoop();
  bool WaitAndAdmit();
  void BuildBatch();
  void ProcessOutputs(const Sampler::Candidates* candidates);
  void CompleteSlot(size_t idx, Completion reason);

  // Only the worker accesses batch state after startup.
  using Clock = std::chrono::steady_clock;
  struct ActiveSlot {
    Request* req;
    std::unique_ptr<KvCache> kv;
    int logit_slot = -1;
    Clock::time_point t_prefill_start{};
    Clock::time_point t_decode_start{};
  };
  const ModelWeights& weights_;
  const BpeTokenizer& tokenizer_;
  hwy::ThreadPool pool_;
  Scratchpad sp_;
  LmHead head_;
  KvPool kv_pool_;
  std::vector<ActiveSlot> active_;
  std::vector<BatchToken> items_;
  std::vector<LmHeadInput> outputs_;
  bool spinning_ = false;

  // Callers and the worker share only the submission queue and shutdown flag.
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Request*> pending_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace hymt
