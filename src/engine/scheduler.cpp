#include "engine/scheduler.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "engine/request.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "tokenizer/bpe_tokenizer.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace hymt {
namespace {

int DetectPhysicalCores() {
  size_t phys_cores = 0;
#ifdef _WIN32
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len > 0) {
    std::vector<uint8_t> buf(len);
    if (GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
      size_t off = 0;
      while (off < len) {
        const auto* info =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) ++phys_cores;
        off += info->Size;
      }
    }
  }
#endif
  if (phys_cores == 0) {
    hwy::Topology topo;
    for (const auto& pkg : topo.packages) {
      phys_cores += pkg.cores.size();
    }
    const size_t hw = std::thread::hardware_concurrency();
    hwy::LogicalProcessorSet allowed;
    if (phys_cores && phys_cores == topo.lps.size() && hw > phys_cores && hw > 2 &&
        !hwy::GetThreadAffinity(allowed)) {
      phys_cores = std::min(2 * phys_cores, hw - 2);
    }
  }
  if (phys_cores > 0) return static_cast<int>(phys_cores);
  unsigned hw = std::thread::hardware_concurrency();
  return hw >= 8 ? static_cast<int>(hw / 2) : (hw > 0 ? static_cast<int>(hw) : 4);
}

size_t ResolveWorkerThreads(int threads) {
  const int total = std::max(1, threads ? threads : DetectPhysicalCores());
  return std::min(static_cast<size_t>(total - 1), hwy::ThreadPool::MaxThreads());
}

}  // namespace

Scheduler::Scheduler(const ModelWeights& weights, const BpeTokenizer& tokenizer,
                     const std::vector<uint8_t>& buckets, int max_context, int threads)
    : weights_(weights),
      tokenizer_(tokenizer),
      pool_(ResolveWorkerThreads(threads)) {
  head_.Init(weights.output, pool_, &buckets);
  kv_pool_.Init(&weights.config, max_context);
}

bool Scheduler::Start() {
  if (!sp_.Init(weights_.config, kv_pool_.initial_cap(), pool_.NumWorkers())) return false;
  thread_ = std::thread(&Scheduler::WorkerLoop, this);
  return true;
}

Scheduler::~Scheduler() {
  if (!thread_.joinable()) return;
  {
    std::lock_guard lock(mu_);
    stop_ = true;
  }
  cv_.notify_one();
  thread_.join();
}

Completion Scheduler::Run(Request& request, const StreamCallback& callback, Generation& output) {
  {
    std::lock_guard lock(mu_);
    pending_.push_back(&request);
  }
  cv_.notify_one();
  return request.Wait(callback, output);
}

void Scheduler::CompleteSlot(size_t idx, Completion reason) {
  auto& slot = active_[idx];
  Request* req = slot.req;
  const auto now = Clock::now();
  const auto split = req->InPrefill() ? now : slot.t_decode_start;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  const double prefill_ms = Milliseconds(split - slot.t_prefill_start).count();
  const double decode_ms = Milliseconds(now - split).count();
  kv_pool_.Release(std::move(slot.kv), req->History(), req->prompt_len);
  active_.erase(active_.begin() + static_cast<ptrdiff_t>(idx));
  req->Finish(reason, prefill_ms, decode_ms);  // Last access to the caller-owned request.
}

// Returns false when the engine is shutting down and all queued work is drained.
bool Scheduler::WaitAndAdmit() {
  std::unique_lock lk(mu_);
  if (active_.empty() && pending_.empty()) {
    if (spinning_) {
      pool_.SetWaitMode(hwy::PoolWaitMode::kBlock);
      spinning_ = false;
    }
    if (kv_pool_.TrimIdle() && sp_.att_capacity > kv_pool_.initial_cap())
      sp_.ResizeAtt(kv_pool_.initial_cap());  // Best effort; keep the larger buffer on failure.
    cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
    if (stop_ && pending_.empty()) return false;
  }

  while (active_.size() < Scratchpad::kDecodeSlots && !pending_.empty()) {
    auto& slot = active_.emplace_back();
    slot.req = pending_.front();
    pending_.pop_front();
    slot.kv = kv_pool_.Acquire(slot.req->History());
    slot.t_prefill_start = Clock::now();
  }
  return true;
}

void Scheduler::BuildBatch() {
  items_.clear();
  outputs_.clear();

  int budget = Scratchpad::kPrefillBatch;
  for (bool prefill : {false, true}) {
    for (size_t i = 0; i < active_.size() && budget > 0;) {
      auto& slot = active_[i];
      if (!prefill) {
        slot.logit_slot = -1;
        if (slot.req->IsCancelled()) {
          CompleteSlot(i, Completion::Cancelled);
          continue;
        }
      }
      if (slot.req->InPrefill() != prefill) {
        ++i;
        continue;
      }
      const int begin = slot.kv->current_len();
      const auto& history = slot.req->History();
      const int size = static_cast<int>(history.size());
      const int end = std::min(size, begin + budget);
      if (!slot.kv->Reserve(end) ||
          (slot.kv->capacity() > sp_.att_capacity && !sp_.ResizeAtt(slot.kv->capacity()))) {
        CompleteSlot(i, Completion::OutOfMemory);
        continue;
      }
      for (int p = begin; p < end; ++p) items_.push_back({history[p], p, slot.kv.get()});
      if (end == size) {
        slot.logit_slot = static_cast<int>(outputs_.size());
        items_.back().logit_slot = slot.logit_slot;
        outputs_.push_back({slot.req->sampler, &slot.req->filter});
      }
      if (prefill) slot.req->prefill_tokens += end - begin;
      else ++slot.req->decode_steps;
      budget -= end - begin;
      ++i;
    }
  }
}

void Scheduler::ProcessOutputs(const Sampler::Candidates* candidates) {
  const int vocab_size = weights_.config.vocab_size;
  for (size_t i = 0; i < active_.size();) {
    ActiveSlot& slot = active_[i];
    if (slot.logit_slot < 0) {
      ++i;
      continue;
    }

    auto& req = *slot.req;
    if (req.InPrefill()) slot.t_decode_start = Clock::now();

    float* logits =
        sp_.logits.get() + static_cast<size_t>(slot.logit_slot) * static_cast<size_t>(vocab_size);
    const int32_t next_id =
        req.sampler.Sample(logits, vocab_size, candidates ? candidates + slot.logit_slot : nullptr);

    if (tokenizer_.IsStopToken(next_id)) {
      CompleteSlot(i, Completion::Stop);
    } else if (auto reason = req.Append(next_id, tokenizer_.DecodeToken(next_id))) {
      CompleteSlot(i, *reason);
    } else {
      ++i;
    }
  }
}

void Scheduler::WorkerLoop() {
  active_.reserve(Scratchpad::kDecodeSlots);
  items_.reserve(static_cast<size_t>(Scratchpad::kPrefillBatch));
  outputs_.reserve(Scratchpad::kDecodeSlots);

  while (WaitAndAdmit()) {
    BuildBatch();
    if (items_.empty()) continue;
    if (!spinning_) {
      pool_.SetWaitMode(hwy::PoolWaitMode::kSpin);
      spinning_ = true;
    }

    ForwardBatch(weights_, sp_, pool_, items_.data(), static_cast<int>(items_.size()));
    if (outputs_.empty()) continue;
    const auto* candidates = head_.Run(pool_, sp_, outputs_);
    ProcessOutputs(candidates);
  }
}

}  // namespace hymt
