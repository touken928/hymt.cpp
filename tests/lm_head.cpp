#include "model/lm_head.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>

#include "model/forward.h"
#include "model/sampler.h"

namespace {
using namespace hymt;

// Constant positive rows with increasing scales give a predictable winner
// for either sign of input, including when the last 128 IDs are penalized.
bool Check(GgmlType type, int cols, int batch) {
  constexpr int rows = 259;
  const size_t bytes = cols / BlockSize(type) * TypeSizeBytes(type);
  std::vector<uint8_t> weights(rows * bytes, 1);
  for (int r = 0; r < rows; ++r) {
    const float scale = (r + 1) / 512.f;
    const uint16_t d = Fp32ToFp16(scale);
    for (size_t j = 0; j < bytes; j += TypeSizeBytes(type)) {
      uint8_t* block = weights.data() + r * bytes + j;
      if (type == GgmlType::F32) {
        std::memcpy(block, &scale, sizeof(scale));
      } else if (type == GgmlType::Q6_K) {
        auto* b = reinterpret_cast<BlockQ6K*>(block);
        std::memset(b->qh, 0xaa, sizeof(b->qh));
        b->d = d;
      } else {
        if (type == GgmlType::Q2_0C) std::memset(block, 0xff, sizeof(BlockQ2_0C));
        if (type == GgmlType::Q4_K) std::memset(block + 2, 0, 2);
        std::memcpy(block, &d, sizeof(d));
      }
    }
  }
  const TensorView w{weights.data(), static_cast<size_t>(cols), rows, type, bytes};
  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(1);
  Scratchpad sp;
  sp.Init(cfg, 16, pool.NumWorkers(), batch);
  LmHead head;
  head.Init(w, pool);
  std::vector<int32_t> history(128);
  std::iota(history.begin(), history.end(), rows - 128);
  GenerateOptions opts;
  opts.repetition_penalty = 4.f;
  Sampler sampler(history, opts);
  std::vector<const Sampler*> req(batch, &sampler);
  for (int t = 0; t < batch; ++t) std::fill_n(sp.xb.get() + t * cols, cols, t % 2 ? -1.f : 1.f);

  ProjectLogits(w, sp.xb.get(), sp, pool, batch);
  std::vector<float> ref(sp.logits.get(), sp.logits.get() + batch * rows);
  const auto* candidates = head.Run(pool, sp, req);
  if ((candidates == nullptr) != (type == GgmlType::Q2_0C)) return false;
  for (int t = 0; t < batch; ++t) {
    float* scores = sp.logits.get() + t * rows;
    const auto* ids = candidates ? candidates + t : nullptr;
    if (ids) {
      for (int id : *ids)
        if (scores[id] != ref[t * rows + id]) return false;
    }
    if (sampler.Sample(scores, rows, ids) != (t % 2 ? 0 : rows - 129)) return false;
  }
  opts.temperature = 0.8f;
  Sampler stochastic(history, opts);
  req.back() = &stochastic;
  if (head.Run(pool, sp, req)) return false;
  return std::equal(ref.begin(), ref.end(), sp.logits.get());
}

// Equal scores across uneven worker ranges must favor the smallest unpenalized IDs.
bool CheckTies() {
  constexpr int cols = 32, rows = 16387;
  std::vector<float> weights(rows * cols, 1.f);
  TensorView w{reinterpret_cast<const uint8_t*>(weights.data()), cols, rows, GgmlType::F32,
               cols * sizeof(float)};
  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(3);
  Scratchpad sp;
  sp.Init(cfg, 16, pool.NumWorkers(), 2);
  LmHead head;
  head.Init(w, pool);
  std::vector<int32_t> history{0, 0, 1, 4095, 4096, 8193, rows - 1, -1, rows};
  Sampler sampler(history, {});
  std::fill_n(sp.xb.get(), 2 * cols, 1.f);
  for (int batch : {1, 2}) {
    auto* result = head.Run(pool, sp, std::vector<const Sampler*>(batch, &sampler));
    if (!result) return false;
    for (int t = 0; t < batch; ++t) {
      auto ids = result[t];
      std::sort(ids.begin(), ids.end());
      for (int i = 0; i < static_cast<int>(ids.size()); ++i)
        if (ids[i] != i + 2) return false;
      if (sampler.Sample(sp.logits.get() + t * rows, rows, &result[t]) != 2) return false;
    }
  }
  return true;
}

// Bucketed coarse projection must preserve exact winners, tie-breaking, repetition penalties,
// and prompt-specific extra tokens outside the active bucket mask.
bool CheckBuckets() {
  constexpr int cols = 512, rows = 600;
  std::vector<float> weights(rows * cols, 1.f);
  for (int r = 0; r < rows; ++r) {
    std::fill_n(weights.data() + r * cols, cols, (r + 1) / 512.f);
  }
  TensorView w{reinterpret_cast<const uint8_t*>(weights.data()), cols, rows, GgmlType::F32,
               cols * sizeof(float)};
  std::vector<uint8_t> buckets(rows, 2);
  for (int r = 0; r < 200; ++r) buckets[r] = 0;
  for (int r = 200; r < 400; ++r) buckets[r] = 1;

  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(2);
  Scratchpad sp;
  sp.Init(cfg, 16, pool.NumWorkers(), 2);
  LmHead head;
  head.Init(w, pool, &buckets);

  std::vector<int32_t> history{399};
  GenerateOptions opts;
  opts.repetition_penalty = 4.f;
  Sampler sampler(history, opts);
  std::fill_n(sp.xb.get(), cols, 1.f);

  // 1. Active = buckets 0|1 -> rows [0..399]; 399 is penalized so winner must be 398.
  std::vector<const Sampler*> req{&sampler};
  std::vector<VocabFilter> filters{{(1u << 0) | (1u << 1), nullptr}};
  const auto* cands = head.Run(pool, sp, req, &filters);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 398) return false;

  // 2. Same active buckets, plus extra_tokens = {599, 599} (duplicate outside active buckets).
  // Row 599 has the highest score and must win.
  std::vector<int32_t> extras{599, 599};
  filters[0].extra_tokens = &extras;
  cands = head.Run(pool, sp, req, &filters);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 599) return false;

  // 3. Disjoint buckets (0|2, skipping bucket 1) -> row 599 wins.
  filters[0] = {(1u << 0) | (1u << 2), nullptr};
  cands = head.Run(pool, sp, req, &filters);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 599) return false;

  return true;
}
}  // namespace

int main() {
  if (!CheckTies()) return 1;
  if (!CheckBuckets()) {
    std::fprintf(stderr, "LM head bucket test failed\n");
    return 1;
  }
  for (auto type :
       {GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Q2_0C}) {
    if (!Check(type, 512, 1) || !Check(type, type == GgmlType::Q2_0C ? 1024 : 768, 5)) {
      std::fprintf(stderr, "LM head failed for %s\n", GgmlTypeName(type));
      return 1;
    }
  }
}
