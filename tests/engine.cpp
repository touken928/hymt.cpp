#include "doctest.h"

#include "engine/kv_pool.h"
#include "engine/request.h"
#include "engine/translation.h"
#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

using namespace hymt;

TEST_CASE("Request buffers partial UTF-8 bytes across chunks") {
  Request req({1}, {}, 2, true, {});
  std::thread worker([&] {
    req.history.push_back(2);
    req.EmitBytes("A\xe4");
    req.history.push_back(3);
    req.EmitBytes("\xb8\xad");
    req.Finish({1, 2, 0.0, 0.0, RequestFinishReason::Stop});
  });

  std::vector<std::string> chunks;
  RequestStats stats;
  auto cb = [](std::string_view s, void* ud) -> bool {
    static_cast<std::vector<std::string>*>(ud)->emplace_back(s);
    return true;
  };
  auto ids = req.Wait(cb, &chunks, &stats);
  worker.join();

  CHECK(chunks == std::vector<std::string>{"A", "中"});
  CHECK(ids == std::vector<int32_t>{2, 3});
  CHECK(stats.generated_tokens == 2);
  CHECK(stats.finish_reason == RequestFinishReason::Stop);
}

TEST_CASE("Request callback cancellation stops streaming and sets Cancelled reason") {
  Request req({1}, {}, 2, true, {});
  req.EmitBytes("first");
  req.EmitBytes("second");
  req.Finish({1, 2, 0.0, 0.0, RequestFinishReason::Stop});

  int calls = 0;
  RequestStats stats;
  auto cb = [](std::string_view, void* ud) -> bool {
    ++(*static_cast<int*>(ud));
    return false;
  };
  req.Wait(cb, &calls, &stats);

  CHECK(calls == 1);
  CHECK(req.IsCancelled());
  CHECK(stats.finish_reason == RequestFinishReason::Cancelled);
}

TEST_CASE("Request observes external atomic cancellation flag") {
  auto flag = std::make_shared<std::atomic<bool>>(false);
  Request req({1}, {}, 2, false, {}, flag);
  CHECK_FALSE(req.IsCancelled());
  flag->store(true, std::memory_order_relaxed);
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
