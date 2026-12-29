#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "doctest.h"
#include "engine/kv_pool.h"
#include "engine/request.h"
#include "engine/scheduler.h"
#include "engine/translation.h"
#include "kernels/kernels.h"
#include "tokenizer/bpe_tokenizer.h"

using namespace hymt;

TEST_CASE("Internal SIMD dispatch reports its active target") {
  const char* target = kernels::ActiveSimdTargetName();
  REQUIRE(target != nullptr);
  CHECK(*target != '\0');
  MESSAGE("Highway target: " << std::string(target));
}

TEST_CASE("Stream and final text share UTF-8 boundaries") {
  for (bool streaming : {false, true}) {
    Request req({1}, 0, 2, {}, nullptr);
    std::thread worker([&] {
      req.Append(2, "A\xe4");
      req.Append(3, "\xb8\xad");
      req.Finish(Completion::Length);
    });
    std::vector<std::string> chunks;
    Generation output;
    StreamCallback cb;
    if (streaming)
      cb = [&](std::string_view s) {
        chunks.emplace_back(s);
        return true;
      };
    const auto reason = req.Wait(cb, output);
    worker.join();
    if (streaming) CHECK(chunks == std::vector<std::string>{"A", "中"});
    CHECK(output.text == "A中");
    CHECK(output.generated_tokens == 2);
    CHECK(reason == Completion::Length);
  }
}

TEST_CASE("Callback cancellation retains tokens generated ahead of delivery") {
  Request req({1}, 0, 2, {}, nullptr);
  req.Append(2, "first");
  req.Append(3, "second");
  req.Finish(Completion::Length);

  int calls = 0;
  Generation output;
  auto reason = req.Wait(
      [&](std::string_view) {
        ++calls;
        return false;
      },
      output);
  CHECK(calls == 1);
  CHECK(req.IsCancelled());
  CHECK(reason == Completion::Cancelled);
  CHECK(output.text == "firstsecond");
  CHECK(output.generated_tokens == 2);
}

TEST_CASE("Request observes external atomic cancellation flag") {
  std::atomic<bool> flag{false};
  Request req({1}, 0, 2, {}, &flag);
  CHECK_FALSE(req.IsCancelled());
  flag.store(true, std::memory_order_relaxed);
  CHECK(req.IsCancelled());
}

TEST_CASE("KvPool reuses only committed prompt KV prefixes") {
  ModelConfig cfg;
  cfg.num_layers = cfg.num_kv_heads = 1;
  KvPool pool;
  pool.Init(&cfg, 32);
  const std::vector<int32_t> ids{1, 2, 3, 4, 5, 6, 7, 8, 9};

  for (int committed : {2, 8}) {
    auto kv = pool.Acquire(ids);
    REQUIRE(kv->Reserve(9));
    kv->set_current_len(committed);
    pool.Release(std::move(kv), ids, 4);
    kv = pool.Acquire(ids);
    CHECK(kv->current_len() == std::min(committed, 4));
    kv->set_current_len(9);
    pool.Release(std::move(kv), ids, 9);
    CHECK(pool.Acquire(ids)->current_len() == 5);
  }
}

TEST_CASE("TranslationFilter selects language buckets and prompt extra tokens") {
  BpeTokenizer tokenizer;
  auto filter = TranslationFilter(tokenizer, {0, 1, 2, 3}, {3, 1, 2, 3}, "", " ZH ");
  CHECK(filter.bucket_mask == 3);
  CHECK(filter.extra_tokens == std::vector<int32_t>{2, 3});
  CHECK(TranslationFilter(tokenizer, {0}, {0}, "", "unknown").bucket_mask == ~0u);
}

TEST_CASE("Stream replaces malformed and unfinished UTF-8 at scalar boundaries") {
  Request req({1}, 0, 2, {}, nullptr);
  req.Append(2, "\x80\xf0\x90");
  req.Append(3, "\x80\x80\xe4\xb8");
  req.Finish(Completion::Length);
  std::vector<std::string> chunks;
  Generation output;
  req.Wait(
      [&](std::string_view s) {
        chunks.emplace_back(s);
        return true;
      },
      output);
  CHECK(chunks == std::vector<std::string>{"\xef\xbf\xbd", "\xf0\x90\x80\x80", "\xef\xbf\xbd"});
}

TEST_CASE("KV storage grows lazily and preserves committed positions") {
  ModelConfig cfg;
  cfg.num_layers = cfg.num_kv_heads = 1;
  KvCache kv;
  const int limit = KvCache::kInitialCapacity + 1;
  kv.Init(cfg, limit);
  CHECK(kv.capacity() == 0);
  REQUIRE(kv.Reserve(1));
  std::vector<float> values(cfg.head_dim, 1.0f);
  kv.Store(0, 0, values.data(), values.data());
  kv.set_current_len(1);
  const auto key = *kv.KeyPtr(0, 0, 0);
  const auto scale = *kv.ValScale(0, 0, 0);
  REQUIRE(kv.Reserve(limit));
  CHECK_FALSE(kv.Reserve(limit + 1));
  CHECK(*kv.KeyPtr(0, 0, 0) == key);
  CHECK(*kv.ValScale(0, 0, 0) == scale);
  kv.DropExpandedBuffers();
  CHECK(kv.current_len() == 0);
  CHECK(kv.capacity() == 0);
  REQUIRE(kv.Reserve(1));
  CHECK(kv.capacity() == KvCache::kInitialCapacity);
}

TEST_CASE("External cancellation during delivery stops queued callbacks") {
  std::atomic<bool> cancel{false};
  Request req({1}, 0, 2, {}, &cancel);
  req.Append(2, "a");
  req.Append(3, "b");
  req.Finish(Completion::Length);
  Generation output;
  int calls = 0;
  auto reason = req.Wait([&](std::string_view) {
    ++calls;
    cancel.store(true);
    return true;
  }, output);
  CHECK(calls == 1);
  CHECK(reason == Completion::Cancelled);
  CHECK(output.text == "ab");
}

TEST_CASE("Tokens with no visible bytes still consume the generation budget") {
  Request req({1}, 0, 2, {}, nullptr);
  CHECK_FALSE(req.Append(2, "").has_value());
  auto reason = req.Append(3, "visible");
  REQUIRE(reason == Completion::Length);
  req.Finish(*reason);
  Generation output;
  CHECK(req.Wait({}, output) == Completion::Length);
  CHECK(output.text == "visible");
  CHECK(output.generated_tokens == 2);
}

TEST_CASE("Default thread selection balances SMT, hybrid cores, headroom, and quotas") {
  // Non-SMT multi-core (Apple Silicon P+E, ARM servers, VMs)
  CHECK(SelectDefaultThreads({10, 10, 0}) == 8);  // M4/M5 Air (4P+6E)
  CHECK(SelectDefaultThreads({8, 8, 0}) == 6);    // M1/M2/M3 Air (4P+4E) / 8C non-SMT
  CHECK(SelectDefaultThreads({14, 14, 0}) == 12); // M4 Pro (10P+4E)

  // Homogeneous SMT (AMD Zen / Intel)
  CHECK(SelectDefaultThreads({8, 16, 0}) == 12);  // Ryzen 7 8C/16T
  CHECK(SelectDefaultThreads({6, 12, 0}) == 9);   // 6C/12T
  CHECK(SelectDefaultThreads({4, 8, 0}) == 6);    // 4C/8T
  CHECK(SelectDefaultThreads({2, 4, 0}) == 3);    // 2C/4T

  // Hybrid P+E with SMT (e.g. Intel 13700K: 8P*2 + 8E = 16C/24T)
  CHECK(SelectDefaultThreads({16, 24, 0}) == 20);

  // Small CPUs and fallback
  CHECK(SelectDefaultThreads({2, 2, 0}) == 2);
  CHECK(SelectDefaultThreads({1, 1, 0}) == 1);
  CHECK(SelectDefaultThreads({0, 0, 0}) == 3);    // fallback 4 -> headroom 1

  // Container quota and many-core auto cap
  CHECK(SelectDefaultThreads({64, 64, 4}) == 3);
  CHECK(SelectDefaultThreads({64, 64, 1}) == 1);
  CHECK(SelectDefaultThreads({32, 64, 0}) == 32);
}
