#include "engine/scheduler.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#ifdef __linux__
#include <charconv>
#include <fstream>
#include <string>
#endif

#include "engine/request.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "tokenizer/bpe_tokenizer.h"

namespace hymt {
namespace {

constexpr size_t kMaxAutoThreads = 32;

#ifdef __linux__
size_t ReadCgroupCpuQuota() {
  auto parse_v2 = [](const std::string& path) -> size_t {
    std::ifstream f(path);
    std::string quota_str;
    long long period = 0;
    if (!(f >> quota_str >> period) || quota_str == "max" || period <= 0) return 0;
    long long quota = 0;
    const auto* end = quota_str.data() + quota_str.size();
    if (std::from_chars(quota_str.data(), end, quota).ec != std::errc{} || quota <= 0) return 0;
    return static_cast<size_t>((quota + period - 1) / period);
  };

  size_t best = 0;
  auto apply = [&](size_t q) {
    if (q > 0) best = best ? std::min(best, q) : q;
  };

  std::string rel;
  if (std::ifstream cg("/proc/self/cgroup"); cg) {
    for (std::string line; std::getline(cg, line);) {
      if (line.rfind("0::", 0) == 0) {
        rel = line.substr(3);
        break;
      }
    }
  }
  for (;;) {
    apply(parse_v2("/sys/fs/cgroup" + rel + "/cpu.max"));
    if (rel.empty() || rel == "/") break;
    const size_t slash = rel.rfind('/');
    rel = (slash == std::string::npos) ? "" : rel.substr(0, slash);
  }
  if (best > 0) return best;

  long long quota = 0, period = 0;
  if ((std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota) &&
      (std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period) &&
      quota > 0 && period > 0) {
    return static_cast<size_t>((quota + period - 1) / period);
  }
  return 0;
}
#endif

CpuBudget ProbeCpuBudget() {
  const size_t hw = std::thread::hardware_concurrency();
  hwy::Topology topo;
  hwy::LogicalProcessorSet allowed;
  const bool has_affinity = hwy::GetThreadAffinity(allowed) && allowed.Count() > 0;
#ifdef _WIN32
  // Highway's Windows affinity mask covers only the first 64 logical processors.
  const bool affinity_capped = has_affinity && !(hw > 64 && allowed.Count() == 64);
#else
  const bool affinity_capped = has_affinity;
#endif

  CpuBudget cpu;
  if (!topo.packages.empty()) {
    // Pick the single package with the most usable LPs to avoid cross-socket spin traffic.
    for (const auto& pkg : topo.packages) {
      size_t cores = 0;
      size_t lps = 0;
      for (const auto& core : pkg.cores) {
        size_t usable = 0;
        core.lps.Foreach([&](size_t lp) {
          if (!affinity_capped || allowed.Get(lp)) ++usable;
        });
        if (usable > 0) {
          ++cores;
          lps += usable;
        }
      }
      if (lps > cpu.logical) {
        cpu.physical = cores;
        cpu.logical = lps;
      }
    }
    // Apple Silicon: Highway reports only P-cores with no affinity mask, while hw is all P+E cores.
    if (cpu.physical > 0 && cpu.physical == topo.lps.size() && hw > cpu.logical && !has_affinity) {
      cpu.physical = cpu.logical = hw;
    }
  } else {
    cpu.logical = affinity_capped ? allowed.Count() : hw;
    cpu.physical = cpu.logical;
  }

#ifdef __linux__
  cpu.quota = ReadCgroupCpuQuota();
#endif
  return cpu;
}

size_t ResolveWorkerThreads(int threads) {
  const int total = std::max(1, threads ? threads : SelectDefaultThreads(ProbeCpuBudget()));
  return std::min(static_cast<size_t>(total - 1), hwy::ThreadPool::MaxThreads());
}

}  // namespace

int SelectDefaultThreads(const CpuBudget& cpu) {
  size_t logical = cpu.logical ? cpu.logical : 4;
  size_t physical = cpu.physical ? std::min(cpu.physical, logical) : logical;
  if (cpu.quota > 0 && cpu.quota < logical) {
    logical = cpu.quota;
    physical = std::min(physical, logical);
  }

  // Use all physical cores plus half of SMT siblings, leaving headroom for kSpin barriers.
  const size_t target = physical + (logical - physical) / 2;
  const size_t headroom = logical >= 7 ? 2 : (logical >= 3 ? 1 : 0);
  return static_cast<int>(std::clamp(std::min(target, logical - headroom), size_t{1}, kMaxAutoThreads));
}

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
