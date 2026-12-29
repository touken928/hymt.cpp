#pragma once

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "kernels/kernels.h"
#include "model/kv_cache.h"
#include "model/scratchpad.h"
#include "model/weights.h"

#include <cstdint>

namespace hymt {

// Small projections use one contiguous activation per token. The tiled
// kernels read one block across all tokens instead.
constexpr int kSmallBatchMax = 3;

inline void QuantizeTokenForBatch(GgmlType wtype, const float* x, int cols,
                                  uint8_t* q_buf, size_t q_stride, int t, int batch) {
  if (batch <= kSmallBatchMax) {
    kernels::QuantizeInputFor(wtype, x, cols, q_buf + static_cast<size_t>(t) * q_stride);
  } else {
    kernels::QuantizeInputPacked(wtype, x, cols, q_buf, q_stride, t, batch);
  }
}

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
// Single-token decode enables split attention and fused FFN kernels when applicable.
// Writes normalized rows to sp.xb in logit_slot order.
void ForwardBatch(const ModelWeights& model,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  const BatchToken* items,
                  int batch);

// Project the normalized rows into sp.logits.
void ProjectLogits(const TensorView& w, const float* input, Scratchpad& sp,
                   hwy::ThreadPool& pool, int count);

}  // namespace hymt
