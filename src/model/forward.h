#pragma once

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "model/kv_cache.h"
#include "model/scratchpad.h"
#include "model/weights.h"

#include <cstdint>

namespace hymt {

// Single token entry in a heterogeneous continuous-batching step (may mix decode tokens
// and chunked-prefill tokens from multiple concurrent requests).
struct BatchToken {
  int32_t token_id = 0;
  int pos = 0;           // Absolute sequence position inside `kv`
  KvCache* kv = nullptr; // Target request's KV cache
  int logit_slot = -1;   // Dense row of normalized states in sp.xb, or -1 to skip output.
};

// Execute a heterogeneous batch (1 <= batch <= Scratchpad::kPrefillBatch) of tokens across
// one or more concurrent requests, reading each layer weight matrix ONCE for the entire batch.
// When `batch == 1`, dispatches directly to the zero-overhead single-token fast path.
// Writes normalized rows to sp.xb in logit_slot order.
void ForwardBatch(const ModelWeights& model,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  const BatchToken* items,
                  int batch);

// Project the normalized rows into sp.logits (optionally restricted to [row_begin, row_end)).
void ProjectLogits(const TensorView& w, const float* input, Scratchpad& sp,
                   hwy::ThreadPool& pool, int count,
                   size_t row_begin = 0, size_t row_end = 0);

}  // namespace hymt
