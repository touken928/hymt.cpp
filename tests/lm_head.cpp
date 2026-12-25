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
  std::vector<LmHeadInput> req(batch, {sampler});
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
  req.pop_back();
  req.push_back({stochastic});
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
    auto* result = head.Run(pool, sp, std::vector<LmHeadInput>(batch, {sampler}));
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
  VocabFilter filter{(1u << 0) | (1u << 1), {}};
  std::vector<LmHeadInput> req{{sampler, &filter}};
  const auto* cands = head.Run(pool, sp, req);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 398) return false;

  // 2. Same active buckets, plus extra_tokens = {599, 599} (duplicate outside active buckets).
  // Row 599 has the highest score and must win.
  filter.extra_tokens = {599, 599};
  cands = head.Run(pool, sp, req);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 599) return false;

  // 3. Disjoint buckets (0|2, skipping bucket 1) -> row 599 wins.
  filter = {(1u << 0) | (1u << 2), {}};
  cands = head.Run(pool, sp, req);
  if (!cands || sampler.Sample(sp.logits.get(), rows, cands) != 599) return false;

  // 4. Penalized extra_token outside active buckets: 599 is penalized (score / 4),
  // so unpenalized extra_token 598 must win.
  std::vector<int32_t> history_extra{399, 599};
  Sampler sampler_extra(history_extra, opts);
  filter = {(1u << 0) | (1u << 1), {599, 598}};
  cands = head.Run(pool, sp, {{sampler_extra, &filter}});
  if (!cands || sampler_extra.Sample(sp.logits.get(), rows, cands) != 598) return false;

  // Extra tokens and repetition penalties must stay paired with their own batch row.
  std::fill_n(sp.xb.get() + cols, cols, 1.f);
  const VocabFilter other{filter.bucket_mask, {597}};
  cands = head.Run(pool, sp, {{sampler_extra, &filter}, {sampler, &other}});
  if (!cands || sampler_extra.Sample(sp.logits.get(), rows, cands) != 598 ||
      sampler.Sample(sp.logits.get() + rows, rows, cands + 1) != 597) return false;

  // 5. Bucketed tie-breaking: smaller vocab_id must win even when placed in a later bucket.
  std::fill(weights.begin(), weights.end(), 1.f);
  std::vector<uint8_t> rev_buckets(rows);
  for (int r = 0; r < rows; ++r) rev_buckets[r] = (r < 300) ? 1 : 0;
  LmHead rev_head;
  rev_head.Init(w, pool, &rev_buckets);
  const std::vector<int32_t> empty;
  Sampler no_pen(empty, {});
  std::vector<LmHeadInput> req_tie{{no_pen}};
  cands = rev_head.Run(pool, sp, req_tie);
  if (!cands) return false;
  auto ids = cands[0];
  std::sort(ids.begin(), ids.end());
  for (int i = 0; i < static_cast<int>(ids.size()); ++i)
    if (ids[i] != i) return false;
  if (no_pen.Sample(sp.logits.get(), rows, cands) != 0) return false;

  return true;
}

// Verify fused online Top-K (count == 1) matches the multi-token path (count == 2)
// and full projection across a large vocab with mixed-sign scores and penalties.
bool CheckLargeOnlineTopK() {
  constexpr int cols = 512, rows = 20003;
  std::vector<float> weights(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const float val = ((r % 3 == 0) ? -1.f : 1.f) * ((r % 997) + 1) / 512.f;
    std::fill_n(weights.data() + static_cast<size_t>(r) * cols, cols, val);
  }
  TensorView w{reinterpret_cast<const uint8_t*>(weights.data()), cols, rows, GgmlType::F32,
               cols * sizeof(float)};
  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(4);
  Scratchpad sp;
  sp.Init(cfg, 16, pool.NumWorkers(), 2);
  LmHead head;
  head.Init(w, pool);

  std::vector<int32_t> history;
  for (int i = 0; i < 128; ++i) history.push_back((i * 157) % rows);
  GenerateOptions opts;
  opts.repetition_penalty = 2.5f;
  Sampler sampler(history, opts);

  for (int sign : {1, -1}) {
    std::fill_n(sp.xb.get(), 2 * cols, static_cast<float>(sign));
    const auto* c2 = head.Run(pool, sp, {{sampler}, {sampler}});
    if (!c2) return false;
    auto ids2 = c2[0];
    std::sort(ids2.begin(), ids2.end());
    const int32_t win2 = sampler.Sample(sp.logits.get(), rows, &c2[0]);

    const auto* c1 = head.Run(pool, sp, {{sampler}});
    if (!c1) return false;
    auto ids1 = c1[0];
    std::sort(ids1.begin(), ids1.end());
    const int32_t win1 = sampler.Sample(sp.logits.get(), rows, &c1[0]);

    if (ids1 != ids2 || win1 != win2) return false;
  }
  return true;
}
}  // namespace

int main() {
  if (!CheckTies()) return 1;
  if (!CheckBuckets()) {
    std::fprintf(stderr, "LM head bucket test failed\n");
    return 1;
  }
  if (!CheckLargeOnlineTopK()) {
    std::fprintf(stderr, "LM head large online Top-K test failed\n");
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
