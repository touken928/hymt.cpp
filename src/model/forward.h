#pragma once

#include "hwy/contrib/thread_pool/thread_pool.h"
#include "model/kv_cache.h"
#include "model/scratchpad.h"
#include "model/weights.h"

#include <cstdint>

namespace hymt {

// Execute a single-token hunyuan-dense forward pass at sequence position `pos`.
// If `compute_logits` is true, populates `sp.logits[0..vocab_size-1]`.
// Zero heap allocations are performed during this call.
void ForwardToken(const ModelWeights& model,
                  KvCache& kv,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  int32_t token_id,
                  int pos,
                  bool compute_logits);

// Execute batched prompt prefill (4-token GEMM chunks) and compute logits for the final token.
void ForwardPrefill(const ModelWeights& model,
                    KvCache& kv,
                    Scratchpad& sp,
                    hwy::ThreadPool& pool,
                    const int32_t* tokens,
                    int n_tokens);

}  // namespace hymt
