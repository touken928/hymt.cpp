#include "engine/kv_pool.h"
#include "engine/request.h"
#include "engine/translation.h"
#include "tokenizer/bpe_tokenizer.h"

#include <atomic>
#include <memory>
#include <thread>

namespace {
using namespace hymt;

bool CheckStream() {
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
  return chunks == std::vector<std::string>{"A", "中"} &&
         ids == std::vector<int32_t>{2, 3} && stats.generated_tokens == 2 &&
         stats.finish_reason == RequestFinishReason::Stop;
}

bool CheckCancel() {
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
  return calls == 1 && req.IsCancelled() && stats.finish_reason == RequestFinishReason::Cancelled;
}

bool CheckExternalCancel() {
  auto flag = std::make_shared<std::atomic<bool>>(false);
  Request req({1}, {}, 2, false, {}, flag);
  if (req.IsCancelled()) return false;
  flag->store(true, std::memory_order_relaxed);
  return req.IsCancelled();
}

bool CheckCache() {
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
    if (kv->current_len() != std::min(committed, 4)) return false;
    kv->set_current_len(9);
    pool.Release(std::move(kv), ids, 9);
    if (pool.Acquire(ids)->current_len() != 5) return false;
  }
  return true;
}

bool CheckFilter() {
  BpeTokenizer tokenizer;
  auto filter = TranslationFilter(tokenizer, {0, 1, 2, 3}, {3, 1, 2, 3}, "", " ZH ");
  return filter.bucket_mask == 3 && filter.extra_tokens == std::vector<int32_t>{2, 3} &&
         TranslationFilter(tokenizer, {0}, {0}, "", "unknown").bucket_mask == ~0u;
}
}  // namespace

int main() {
  if (!CheckStream()) return 1;
  if (!CheckCancel()) return 2;
  if (!CheckExternalCancel()) return 3;
  if (!CheckCache()) return 4;
  if (!CheckFilter()) return 5;
}
