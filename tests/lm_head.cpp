#include "doctest.h"

#include "model/forward.h"
#include "model/lm_head.h"
#include "model/sampler.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
using namespace hymt;

void CheckType(GgmlType type, int cols, int batch) {
  constexpr int rows = 259;
  const auto format = FormatOf(type);
  const size_t bytes = cols / format.elements * format.bytes;
  std::vector<uint8_t> weights(rows * bytes, 1);
  for (int r = 0; r < rows; ++r) {
    const float scale = (r + 1) / 512.f;
    const uint16_t d = Fp32ToFp16(scale);
    for (size_t j = 0; j < bytes; j += format.bytes) {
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
  REQUIRE(sp.Init(cfg, 16, pool.NumWorkers()));
  LmHead head;
  head.Init(w, pool);
  std::vector<int32_t> history(128);
  std::iota(history.begin(), history.end(), rows - 128);
  Sampler sampler(history, 0.f, 4.f);
  std::vector<LmHeadInput> req(batch, {sampler});
  for (int t = 0; t < batch; ++t) std::fill_n(sp.xb.get() + t * cols, cols, t % 2 ? -1.f : 1.f);

  const char* type_name = FormatOf(type).name;
  CAPTURE(type_name);
  CAPTURE(cols);
  CAPTURE(batch);

  ProjectLogits(w, sp.xb.get(), sp, pool, batch);
  std::vector<float> ref(sp.logits.get(), sp.logits.get() + batch * rows);
  const auto* candidates = head.Run(pool, sp, req);
  REQUIRE((candidates == nullptr) == (type == GgmlType::Q2_0C));
  for (int t = 0; t < batch; ++t) {
    float* scores = sp.logits.get() + t * rows;
    const auto* ids = candidates ? candidates + t : nullptr;
    if (ids) {
      for (int id : *ids) REQUIRE(scores[id] == ref[t * rows + id]);
    }
    REQUIRE(sampler.Sample(scores, rows, ids) == (t % 2 ? 0 : rows - 129));
  }
  Sampler stochastic(history, 0.8f, 4.f);
  req.pop_back();
  req.push_back({stochastic});
  REQUIRE(head.Run(pool, sp, req) == nullptr);
  REQUIRE(std::equal(ref.begin(), ref.end(), sp.logits.get()));
}

}  // namespace

TEST_CASE("LM head tie-breaking across worker ranges") {
  constexpr int cols = 32, rows = 16387;
  std::vector<float> weights(rows * cols, 1.f);
  TensorView w{reinterpret_cast<const uint8_t*>(weights.data()), cols, rows, GgmlType::F32,
               cols * sizeof(float)};
  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(3);
  Scratchpad sp;
  REQUIRE(sp.Init(cfg, 16, pool.NumWorkers()));
  LmHead head;
  head.Init(w, pool);
  std::vector<int32_t> history{0, 0, 1, 4095, 4096, 8193, rows - 1, -1, rows};
  Sampler sampler(history);
  std::fill_n(sp.xb.get(), 2 * cols, 1.f);

  for (int batch : {1, 2}) {
    auto* result = head.Run(pool, sp, std::vector<LmHeadInput>(batch, {sampler}));
    REQUIRE(result != nullptr);
    for (int t = 0; t < batch; ++t) {
      auto ids = result[t];
      std::sort(ids.begin(), ids.end());
      for (int i = 0; i < static_cast<int>(ids.size()); ++i) REQUIRE(ids[i] == i + 2);
      REQUIRE(sampler.Sample(sp.logits.get() + t * rows, rows, &result[t]) == 2);
    }
  }
}

TEST_CASE("LM head vocabulary buckets, extra tokens, and tie-breaking") {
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
  REQUIRE(sp.Init(cfg, 16, pool.NumWorkers()));
  LmHead head;
  head.Init(w, pool, &buckets);

  std::vector<int32_t> history{399};
  Sampler sampler(history, 0.f, 4.f);
  std::fill_n(sp.xb.get(), cols, 1.f);

  // 1. Active = buckets 0|1 -> rows [0..399]; 399 is penalized so winner must be 398.
  VocabFilter filter{(1u << 0) | (1u << 1), {}};
  std::vector<LmHeadInput> req{{sampler, &filter}};
  const auto* cands = head.Run(pool, sp, req);
  REQUIRE(cands != nullptr);
  CHECK(sampler.Sample(sp.logits.get(), rows, cands) == 398);

  // 2. Duplicate extra_tokens outside active buckets.
  filter.extra_tokens = {599, 599};
  cands = head.Run(pool, sp, req);
  REQUIRE(cands != nullptr);
  CHECK(sampler.Sample(sp.logits.get(), rows, cands) == 599);

  // 3. Disjoint buckets (0|2).
  filter = {(1u << 0) | (1u << 2), {}};
  cands = head.Run(pool, sp, req);
  REQUIRE(cands != nullptr);
  CHECK(sampler.Sample(sp.logits.get(), rows, cands) == 599);

  // 4. Penalized extra_token outside active buckets + batch isolation.
  std::vector<int32_t> history_extra{399, 599};
  Sampler sampler_extra(history_extra, 0.f, 4.f);
  filter = {(1u << 0) | (1u << 1), {599, 598}};
  cands = head.Run(pool, sp, {{sampler_extra, &filter}});
  REQUIRE(cands != nullptr);
  CHECK(sampler_extra.Sample(sp.logits.get(), rows, cands) == 598);

  std::fill_n(sp.xb.get() + cols, cols, 1.f);
  const VocabFilter other{filter.bucket_mask, {597}};
  cands = head.Run(pool, sp, {{sampler_extra, &filter}, {sampler, &other}});
  REQUIRE(cands != nullptr);
  CHECK(sampler_extra.Sample(sp.logits.get(), rows, cands) == 598);
  CHECK(sampler.Sample(sp.logits.get() + rows, rows, cands + 1) == 597);

  // Start inside a quad. Tiled and token-major projection must preserve each
  // request's extra tokens and penalties, even when the same ID occurs twice.
  buckets[200] = 0;
  head.Init(w, pool, &buckets);
  const VocabFilter middle{2, {}}, extras{2, {599, 599, 598}};
  const LmHeadInput cases[] = {{sampler, &middle}, {sampler, &extras}, {sampler_extra, &extras}};
  const int winners[] = {398, 599, 598};
  for (int batch : {1, 3, 4, 8}) {
    std::fill_n(sp.xb.get(), batch * cols, 1.f);
    std::vector<LmHeadInput> inputs;
    for (int t = 0; t < batch; ++t) inputs.push_back(cases[t % 3]);
    cands = head.Run(pool, sp, inputs);
    REQUIRE(cands != nullptr);
    for (int t = 0; t < batch; ++t) {
      auto& policy = t % 3 == 2 ? sampler_extra : sampler;
      CHECK(policy.Sample(sp.logits.get() + t * rows, rows, cands + t) == winners[t % 3]);
      auto ids = cands[t];
      std::sort(ids.begin(), ids.end());
      CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
    }
  }

  // 5. Bucketed tie-breaking: smaller vocab_id wins even in a later bucket.
  std::fill(weights.begin(), weights.end(), 1.f);
  std::vector<uint8_t> rev_buckets(rows);
  for (int r = 0; r < rows; ++r) rev_buckets[r] = (r < 300) ? 1 : 0;
  LmHead rev_head;
  rev_head.Init(w, pool, &rev_buckets);
  const std::vector<int32_t> empty;
  Sampler no_pen(empty);
  cands = rev_head.Run(pool, sp, {{no_pen}});
  REQUIRE(cands != nullptr);
  auto ids = cands[0];
  std::sort(ids.begin(), ids.end());
  for (int i = 0; i < static_cast<int>(ids.size()); ++i) REQUIRE(ids[i] == i);
  CHECK(no_pen.Sample(sp.logits.get(), rows, cands) == 0);
}

TEST_CASE("LM head fused online Top-K matches multi-token projection") {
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
  REQUIRE(sp.Init(cfg, 16, pool.NumWorkers()));
  LmHead head;
  head.Init(w, pool);

  std::vector<int32_t> history;
  for (int i = 0; i < 128; ++i) history.push_back((i * 157) % rows);
  Sampler sampler(history, 0.f, 2.5f);

  for (int sign : {1, -1}) {
    std::fill_n(sp.xb.get(), 2 * cols, static_cast<float>(sign));
    const auto* c2 = head.Run(pool, sp, {{sampler}, {sampler}});
    REQUIRE(c2 != nullptr);
    auto ids2 = c2[0];
    std::sort(ids2.begin(), ids2.end());
    const int32_t win2 = sampler.Sample(sp.logits.get(), rows, &c2[0]);

    const auto* c1 = head.Run(pool, sp, {{sampler}});
    REQUIRE(c1 != nullptr);
    auto ids1 = c1[0];
    std::sort(ids1.begin(), ids1.end());
    const int32_t win1 = sampler.Sample(sp.logits.get(), rows, &c1[0]);

    CHECK(ids1 == ids2);
    CHECK(win1 == win2);
  }
}

TEST_CASE("LM head matches reference projection across quantization types") {
  for (auto type : {GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q4_K,
                    GgmlType::Q2_0C}) {
    CheckType(type, 512, 1);
    CheckType(type, type == GgmlType::Q2_0C ? 1024 : 768, 5);
  }
}
