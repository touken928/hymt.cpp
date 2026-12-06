#include "model/forward.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace hymt {

namespace {

inline bool SameInputQuant(GgmlType a, GgmlType b) {
  if (a == b) return true;
  const bool a_q8k = (a == GgmlType::Q4_K || a == GgmlType::Q6_K);
  const bool b_q8k = (b == GgmlType::Q4_K || b == GgmlType::Q6_K);
  return a_q8k && b_q8k;
}

// Hybrid-aware coarse dynamic partitioning:
// Uses 4x tasks per worker (aligned to 16 rows = 64B cache line) so fast P-cores
// automatically take more chunks than slower E-cores while keeping each chunk large
// enough (~64KB-4MB) for unbroken L2 hardware stream prefetching.
void MatMulPreQuantized(hwy::ThreadPool& pool,
                        const TensorView& W,
                        const void* q_scratch,
                        float* y) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t blocks16 = (W.rows + 15) / 16;
  const uint64_t target_tasks = (W.rows >= 16384) ? (n_workers * 8) : (n_workers * 4);
  const uint64_t tasks = std::min(target_tasks, blocks16);
  const int cols = static_cast<int>(W.cols);
  const GgmlType wtype = W.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t b0 = (blocks16 * tid) / tasks;
    const uint64_t b1 = (blocks16 * (tid + 1)) / tasks;
    const uint64_t r0 = b0 * 16;
    const uint64_t r1 = std::min(b1 * 16, W.rows);
    if (r0 < r1) {
      kernels::DispatchMatVecRows(wtype, W.RowPtr(r0), W.row_bytes,
                                  static_cast<size_t>(r1 - r0), q_scratch, cols, y + r0);
    }
  });
}

void MatMulParallel(hwy::ThreadPool& pool,
                    const TensorView& W,
                    const float* x,
                    float* y,
                    void* q_scratch) {
  kernels::QuantizeInputFor(W.type, x, static_cast<int>(W.cols), q_scratch);
  MatMulPreQuantized(pool, W, q_scratch, y);
}

// Fused 2-matrix parallel MatVec (1 barrier, 4x tasks/worker for P+E load balancing)
void MatMul2Fused(hwy::ThreadPool& pool,
                  const TensorView& W0, float* y0,
                  const TensorView& W1, float* y1,
                  const void* q_scratch) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t b0_cnt = (W0.rows + 15) / 16;
  const uint64_t b1_cnt = (W1.rows + 15) / 16;
  const uint64_t total_b = b0_cnt + b1_cnt;
  const uint64_t tasks = std::min(n_workers * 4, total_b);
  const int cols = static_cast<int>(W0.cols);
  const GgmlType wtype = W0.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t lo = (total_b * tid) / tasks;
    const uint64_t hi = (total_b * (tid + 1)) / tasks;
    if (lo < b0_cnt) {
      const uint64_t r0 = lo * 16;
      const uint64_t r1 = std::min(std::min(hi, b0_cnt) * 16, W0.rows);
      if (r0 < r1) {
        kernels::DispatchMatVecRows(wtype, W0.RowPtr(r0), W0.row_bytes,
                                    static_cast<size_t>(r1 - r0), q_scratch, cols, y0 + r0);
      }
    }
    if (hi > b0_cnt) {
      const uint64_t r0 = (std::max(lo, b0_cnt) - b0_cnt) * 16;
      const uint64_t r1 = std::min((hi - b0_cnt) * 16, W1.rows);
      if (r0 < r1) {
        kernels::DispatchMatVecRows(wtype, W1.RowPtr(r0), W1.row_bytes,
                                    static_cast<size_t>(r1 - r0), q_scratch, cols, y1 + r0);
      }
    }
  });
}

// Fused 3-matrix parallel MatVec (1 barrier, 4x tasks/worker for P+E load balancing)
void MatMul3Fused(hwy::ThreadPool& pool,
                  const TensorView& W0, float* y0,
                  const TensorView& W1, float* y1,
                  const TensorView& W2, float* y2,
                  const void* q_scratch) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t b0_cnt = (W0.rows + 15) / 16;
  const uint64_t b1_cnt = (W1.rows + 15) / 16;
  const uint64_t b2_cnt = (W2.rows + 15) / 16;
  const uint64_t b01 = b0_cnt + b1_cnt;
  const uint64_t total_b = b01 + b2_cnt;
  const uint64_t tasks = std::min(n_workers * 4, total_b);
  const int cols = static_cast<int>(W0.cols);
  const GgmlType wtype = W0.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t lo = (total_b * tid) / tasks;
    const uint64_t hi = (total_b * (tid + 1)) / tasks;
    if (lo < b0_cnt) {
      const uint64_t r0 = lo * 16;
      const uint64_t r1 = std::min(std::min(hi, b0_cnt) * 16, W0.rows);
      if (r0 < r1) {
        kernels::DispatchMatVecRows(wtype, W0.RowPtr(r0), W0.row_bytes,
                                    static_cast<size_t>(r1 - r0), q_scratch, cols, y0 + r0);
      }
    }
    if (lo < b01 && hi > b0_cnt) {
      const uint64_t r0 = (std::max(lo, b0_cnt) - b0_cnt) * 16;
      const uint64_t r1 = std::min((std::min(hi, b01) - b0_cnt) * 16, W1.rows);
      if (r0 < r1) {
        kernels::DispatchMatVecRows(wtype, W1.RowPtr(r0), W1.row_bytes,
                                    static_cast<size_t>(r1 - r0), q_scratch, cols, y1 + r0);
      }
    }
    if (hi > b01) {
      const uint64_t r0 = (std::max(lo, b01) - b01) * 16;
      const uint64_t r1 = std::min((hi - b01) * 16, W2.rows);
      if (r0 < r1) {
        kernels::DispatchMatVecRows(wtype, W2.RowPtr(r0), W2.row_bytes,
                                    static_cast<size_t>(r1 - r0), q_scratch, cols, y2 + r0);
      }
    }
  });
}

}  // namespace

void ForwardToken(const ModelWeights& model,
                  KvCache& kv,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  int32_t token_id,
                  int pos,
                  bool compute_logits) {
  const ModelConfig& cfg = model.config;
  const int hidden = cfg.hidden_size;
  const int head_dim = cfg.head_dim;
  const int num_heads = cfg.num_heads;
  const int num_kv_heads = cfg.num_kv_heads;
  const int kv_group = cfg.kv_group_size();
  const int inter = cfg.intermediate_size;
  const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int seq_len = pos + 1;

  float* x = sp.x.get();
  float* xb = sp.xb.get();
  float* xb2 = sp.xb2.get();
  float* q = sp.q.get();
  float* k = sp.k.get();
  float* v = sp.v.get();
  float* hb = sp.hb.get();
  float* hb2 = sp.hb2.get();
  float* att_all = sp.att.get();
  float* rope_cos = sp.rope_cos.get();
  float* rope_sin = sp.rope_sin.get();
  void* q_buf = sp.q_buf.get();

  // Precompute RoPE cos/sin ONCE for this token position (reused across all 32 layers x 20 heads)
  kernels::ComputeRopeCosSin(rope_cos, rope_sin, head_dim, pos, cfg.rope_freq_base);

  // 1. Token embedding lookup
  const uint64_t safe_tok = (token_id >= 0 && token_id < cfg.vocab_size)
                                ? static_cast<uint64_t>(token_id)
                                : 0;
  kernels::DequantizeRow(model.token_embd.type,
                         model.token_embd.RowPtr(safe_tok),
                         x, hidden);

  // 2. Transformer layers (hunyuan-dense)
  for (int l = 0; l < cfg.num_layers; ++l) {
    const LayerWeights& lw = model.layers[static_cast<size_t>(l)];

    // 2a. Pre-attention RMSNorm
    kernels::RmsNorm(xb, x, lw.attn_norm.AsF32(), hidden, cfg.rms_norm_eps);

    // 2b. Fused Q, K, V projections (minimizes ThreadPool barriers & input quantizations)
    kernels::QuantizeInputFor(lw.attn_q.type, xb, hidden, q_buf);
    if (lw.attn_q.type == lw.attn_k.type && lw.attn_q.type == lw.attn_v.type) {
      MatMul3Fused(pool, lw.attn_q, q, lw.attn_k, k, lw.attn_v, v, q_buf);
    } else if (lw.attn_q.type == lw.attn_k.type) {
      MatMul2Fused(pool, lw.attn_q, q, lw.attn_k, k, q_buf);
      if (SameInputQuant(lw.attn_q.type, lw.attn_v.type)) {
        MatMulPreQuantized(pool, lw.attn_v, q_buf, v);
      } else {
        MatMulParallel(pool, lw.attn_v, xb, v, q_buf);
      }
    } else {
      MatMulPreQuantized(pool, lw.attn_q, q_buf, q);
      if (SameInputQuant(lw.attn_q.type, lw.attn_k.type)) {
        MatMulPreQuantized(pool, lw.attn_k, q_buf, k);
      } else {
        MatMulParallel(pool, lw.attn_k, xb, k, q_buf);
      }
      if (SameInputQuant(lw.attn_k.type, lw.attn_v.type)) {
        MatMulPreQuantized(pool, lw.attn_v, q_buf, v);
      } else {
        MatMulParallel(pool, lw.attn_v, xb, v, q_buf);
      }
    }

    // 2c. Per-head RoPE (precomputed cos/sin) + per-head QK-Norm (hunyuan-dense order)
    for (int h = 0; h < num_heads; ++h) {
      float* qh = q + static_cast<size_t>(h) * head_dim;
      kernels::ApplyRopeNeoxPrecomputed(qh, rope_cos, rope_sin, head_dim);
      if (lw.attn_q_norm.Valid()) {
        kernels::RmsNorm(qh, qh, lw.attn_q_norm.AsF32(), head_dim, cfg.rms_norm_eps);
      }
    }
    for (int h = 0; h < num_kv_heads; ++h) {
      float* kh = k + static_cast<size_t>(h) * head_dim;
      kernels::ApplyRopeNeoxPrecomputed(kh, rope_cos, rope_sin, head_dim);
      if (lw.attn_k_norm.Valid()) {
        kernels::RmsNorm(kh, kh, lw.attn_k_norm.AsF32(), head_dim, cfg.rms_norm_eps);
      }
    }

    // 2d. Write K, V to cache
    kv.Store(l, pos, k, v);

    // 2e. Multi-head Grouped-Query Attention (single-dispatch Q8_0 kernel)
    // For longer contexts with 4x GQA, fuse 4 query heads per KV head (4x fewer K/V cache loads).
    const int att_stride = sp.att_capacity;
    if (kv_group == 4 && seq_len >= 256) {
      pool.Run(0, static_cast<uint64_t>(num_kv_heads), [&](uint64_t kvh_u64, size_t tid) {
        const int kvh = static_cast<int>(kvh_u64);
        const int h0 = kvh * 4;
        const float* q4 = q + static_cast<size_t>(h0) * head_dim;
        float* att4 = att_all + tid * static_cast<size_t>(4) * att_stride;
        float* out4 = xb + static_cast<size_t>(h0) * head_dim;

        kernels::AttentionGqa4Q8(q4, kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 seq_len, head_dim, inv_sqrt_hd, att4, out4);
      });
    } else {
      pool.Run(0, static_cast<uint64_t>(num_heads), [&](uint64_t h_u64, size_t tid) {
        const int h = static_cast<int>(h_u64);
        const int kvh = h / kv_group;
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        float* att = att_all + tid * static_cast<size_t>(att_stride);
        float* out_h = xb + static_cast<size_t>(h) * head_dim;

        kernels::AttentionHeadQ8(qh, kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 seq_len, head_dim, inv_sqrt_hd, att, out_h);
      });
    }

    // 2f. Attention output projection + residual
    MatMulParallel(pool, lw.attn_output, xb, xb2, q_buf);
    kernels::VecAdd(x, xb2, hidden);

    // 2g. Pre-FFN RMSNorm
    kernels::RmsNorm(xb, x, lw.ffn_norm.AsF32(), hidden, cfg.rms_norm_eps);

    // 2h. Fused FFN Gate + Up projections (1 ThreadPool barrier instead of 2)
    kernels::QuantizeInputFor(lw.ffn_gate.type, xb, hidden, q_buf);
    if (lw.ffn_gate.type == lw.ffn_up.type) {
      MatMul2Fused(pool, lw.ffn_gate, hb, lw.ffn_up, hb2, q_buf);
    } else {
      MatMulPreQuantized(pool, lw.ffn_gate, q_buf, hb);
      MatMulParallel(pool, lw.ffn_up, xb, hb2, q_buf);
    }

    // 2i. SwiGLU + Down projection + residual
    kernels::SwiGLU(hb, hb, hb2, inter);
    MatMulParallel(pool, lw.ffn_down, hb, xb, q_buf);
    kernels::VecAdd(x, xb, hidden);
  }

  kv.set_current_len(seq_len);

  // 3. Final RMSNorm + LM Head projection (skipped for non-final prefill tokens)
  if (compute_logits) {
    kernels::RmsNorm(x, x, model.output_norm.AsF32(), hidden, cfg.rms_norm_eps);
    MatMulParallel(pool, model.output, x, sp.logits.get(), q_buf);
  }
}

namespace {

template <class Fn>
void ParallelTokens(hwy::ThreadPool& pool, int batch, const Fn& fn) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  if (batch <= 4 || n_workers <= 1) {
    for (int t = 0; t < batch; ++t) fn(t);
    return;
  }
  const uint64_t tasks = std::min<uint64_t>(n_workers, static_cast<uint64_t>(batch));
  pool.Run(0, tasks, [&](uint64_t tid, size_t /*worker*/) {
    const int t0 = static_cast<int>((static_cast<uint64_t>(batch) * tid) / tasks);
    const int t1 = static_cast<int>((static_cast<uint64_t>(batch) * (tid + 1)) / tasks);
    for (int t = t0; t < t1; ++t) fn(t);
  });
}

void QuantizeBatchPacked(hwy::ThreadPool& pool, GgmlType wtype, const float* x_batch,
                         int batch, int cols, uint8_t* q_buf, size_t q_stride) {
  ParallelTokens(pool, batch, [&](int t) {
    kernels::QuantizeInputPacked(wtype, x_batch + static_cast<size_t>(t) * cols, cols,
                                 q_buf, q_stride, t, batch);
  });
}

void MatMulBatchPreQuantized(hwy::ThreadPool& pool,
                             const TensorView& W,
                             const uint8_t* q_buf,
                             size_t q_stride,
                             int batch,
                             float* y_out,
                             size_t y_stride) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t blocks16 = (W.rows + 15) / 16;
  const uint64_t tasks = std::min(n_workers * 4, blocks16);
  const int cols = static_cast<int>(W.cols);
  const GgmlType wtype = W.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t r0 = ((blocks16 * tid) / tasks) * 16;
    const uint64_t r1 = std::min(((blocks16 * (tid + 1)) / tasks) * 16, W.rows);
    if (r0 < r1) {
      kernels::DispatchMatMulBatch(wtype, W.RowPtr(r0), W.row_bytes, static_cast<size_t>(r1 - r0),
                                   q_buf, q_stride, batch, cols, y_out + r0, y_stride);
    }
  });
}

void MatMulBatch2Fused(hwy::ThreadPool& pool,
                       const TensorView& W0, float* y0, size_t s0,
                       const TensorView& W1, float* y1, size_t s1,
                       const uint8_t* q_buf, size_t q_stride, int batch) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t b0_cnt = (W0.rows + 15) / 16;
  const uint64_t b1_cnt = (W1.rows + 15) / 16;
  const uint64_t total_b = b0_cnt + b1_cnt;
  const uint64_t tasks = std::min(n_workers * 4, total_b);
  const int cols = static_cast<int>(W0.cols);
  const GgmlType wtype = W0.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t lo = (total_b * tid) / tasks;
    const uint64_t hi = (total_b * (tid + 1)) / tasks;
    if (lo < b0_cnt) {
      const uint64_t r0 = lo * 16;
      const uint64_t r1 = std::min(std::min(hi, b0_cnt) * 16, W0.rows);
      if (r0 < r1) {
        kernels::DispatchMatMulBatch(wtype, W0.RowPtr(r0), W0.row_bytes, static_cast<size_t>(r1 - r0),
                                     q_buf, q_stride, batch, cols, y0 + r0, s0);
      }
    }
    if (hi > b0_cnt) {
      const uint64_t r0 = (std::max(lo, b0_cnt) - b0_cnt) * 16;
      const uint64_t r1 = std::min((hi - b0_cnt) * 16, W1.rows);
      if (r0 < r1) {
        kernels::DispatchMatMulBatch(wtype, W1.RowPtr(r0), W1.row_bytes, static_cast<size_t>(r1 - r0),
                                     q_buf, q_stride, batch, cols, y1 + r0, s1);
      }
    }
  });
}

void MatMulBatch3Fused(hwy::ThreadPool& pool,
                       const TensorView& W0, float* y0, size_t s0,
                       const TensorView& W1, float* y1, size_t s1,
                       const TensorView& W2, float* y2, size_t s2,
                       const uint8_t* q_buf, size_t q_stride, int batch) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  const uint64_t b0_cnt = (W0.rows + 15) / 16;
  const uint64_t b1_cnt = (W1.rows + 15) / 16;
  const uint64_t b2_cnt = (W2.rows + 15) / 16;
  const uint64_t b01 = b0_cnt + b1_cnt;
  const uint64_t total_b = b01 + b2_cnt;
  const uint64_t tasks = std::min(n_workers * 4, total_b);
  const int cols = static_cast<int>(W0.cols);
  const GgmlType wtype = W0.type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*thread_id*/) {
    const uint64_t lo = (total_b * tid) / tasks;
    const uint64_t hi = (total_b * (tid + 1)) / tasks;
    if (lo < b0_cnt) {
      const uint64_t r0 = lo * 16;
      const uint64_t r1 = std::min(std::min(hi, b0_cnt) * 16, W0.rows);
      if (r0 < r1) {
        kernels::DispatchMatMulBatch(wtype, W0.RowPtr(r0), W0.row_bytes, static_cast<size_t>(r1 - r0),
                                     q_buf, q_stride, batch, cols, y0 + r0, s0);
      }
    }
    if (lo < b01 && hi > b0_cnt) {
      const uint64_t r0 = (std::max(lo, b0_cnt) - b0_cnt) * 16;
      const uint64_t r1 = std::min((std::min(hi, b01) - b0_cnt) * 16, W1.rows);
      if (r0 < r1) {
        kernels::DispatchMatMulBatch(wtype, W1.RowPtr(r0), W1.row_bytes, static_cast<size_t>(r1 - r0),
                                     q_buf, q_stride, batch, cols, y1 + r0, s1);
      }
    }
    if (hi > b01) {
      const uint64_t r0 = (std::max(lo, b01) - b01) * 16;
      const uint64_t r1 = std::min((hi - b01) * 16, W2.rows);
      if (r0 < r1) {
        kernels::DispatchMatMulBatch(wtype, W2.RowPtr(r0), W2.row_bytes, static_cast<size_t>(r1 - r0),
                                     q_buf, q_stride, batch, cols, y2 + r0, s2);
      }
    }
  });
}

void ForwardBatchChunk(const ModelWeights& model,
                       KvCache& kv,
                       Scratchpad& sp,
                       hwy::ThreadPool& pool,
                       const int32_t* tokens,
                       int pos0,
                       int batch,
                       bool compute_last_logits) {
  const ModelConfig& cfg = model.config;
  const int hidden = cfg.hidden_size;
  const int q_dim = cfg.q_dim();
  const int kv_dim = cfg.kv_dim();
  const int head_dim = cfg.head_dim;
  const int num_heads = cfg.num_heads;
  const int num_kv_heads = cfg.num_kv_heads;
  const int kv_group = cfg.kv_group_size();
  const int inter = cfg.intermediate_size;
  const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const size_t q_stride = sp.q_stride;

  float* x = sp.x.get();
  float* xb = sp.xb.get();
  float* xb2 = sp.xb2.get();
  float* q = sp.q.get();
  float* k = sp.k.get();
  float* v = sp.v.get();
  float* hb = sp.hb.get();
  float* hb2 = sp.hb2.get();
  float* att_all = sp.att.get();
  float* rope_cos = sp.rope_cos.get();
  float* rope_sin = sp.rope_sin.get();
  uint8_t* q_buf = sp.q_buf.get();

  // 1. Token embeddings + RoPE cos/sin tables computed ONCE for the whole chunk (reused across all 32 layers)
  const int half_hd = head_dim / 2;
  ParallelTokens(pool, batch, [&](int t) {
    const int32_t tok = tokens[t];
    const uint64_t safe_tok = (tok >= 0 && tok < cfg.vocab_size) ? static_cast<uint64_t>(tok) : 0;
    kernels::DequantizeRow(model.token_embd.type, model.token_embd.RowPtr(safe_tok),
                           x + static_cast<size_t>(t) * hidden, hidden);
    kernels::ComputeRopeCosSin(rope_cos + static_cast<size_t>(t) * half_hd,
                               rope_sin + static_cast<size_t>(t) * half_hd,
                               head_dim, pos0 + t, cfg.rope_freq_base);
  });

  // 2. Transformer layers (reading each weight matrix ONCE for all `batch` tokens!)
  for (int l = 0; l < cfg.num_layers; ++l) {
    const LayerWeights& lw = model.layers[static_cast<size_t>(l)];

    // 2a. Fused [prev layer FFN residual add +] Pre-attention RMSNorm + Packed Activation Quantization
    const float* attn_norm_w = lw.attn_norm.AsF32();
    const GgmlType q_type = lw.attn_q.type;
    if (l == 0) {
      ParallelTokens(pool, batch, [&](int t) {
        float* xbt = xb + static_cast<size_t>(t) * hidden;
        kernels::RmsNorm(xbt, x + static_cast<size_t>(t) * hidden,
                         attn_norm_w, hidden, cfg.rms_norm_eps);
        kernels::QuantizeInputPacked(q_type, xbt, hidden, q_buf, q_stride, t, batch);
      });
    } else {
      ParallelTokens(pool, batch, [&](int t) {
        float* xt = x + static_cast<size_t>(t) * hidden;
        float* xbt = xb + static_cast<size_t>(t) * hidden;
        kernels::VecAdd(xt, xb2 + static_cast<size_t>(t) * hidden, hidden);
        kernels::RmsNorm(xbt, xt, attn_norm_w, hidden, cfg.rms_norm_eps);
        kernels::QuantizeInputPacked(q_type, xbt, hidden, q_buf, q_stride, t, batch);
      });
    }

    // 2b. Batched Q, K, V projections
    if (lw.attn_q.type == lw.attn_k.type && lw.attn_q.type == lw.attn_v.type) {
      MatMulBatch3Fused(pool, lw.attn_q, q, q_dim, lw.attn_k, k, kv_dim, lw.attn_v, v, kv_dim,
                        q_buf, q_stride, batch);
    } else if (lw.attn_q.type == lw.attn_k.type) {
      MatMulBatch2Fused(pool, lw.attn_q, q, q_dim, lw.attn_k, k, kv_dim, q_buf, q_stride, batch);
      if (!SameInputQuant(lw.attn_q.type, lw.attn_v.type)) {
        QuantizeBatchPacked(pool, lw.attn_v.type, xb, batch, hidden, q_buf, q_stride);
      }
      MatMulBatchPreQuantized(pool, lw.attn_v, q_buf, q_stride, batch, v, kv_dim);
    } else {
      MatMulBatchPreQuantized(pool, lw.attn_q, q_buf, q_stride, batch, q, q_dim);
      if (!SameInputQuant(lw.attn_q.type, lw.attn_k.type)) {
        QuantizeBatchPacked(pool, lw.attn_k.type, xb, batch, hidden, q_buf, q_stride);
      }
      MatMulBatchPreQuantized(pool, lw.attn_k, q_buf, q_stride, batch, k, kv_dim);
      if (!SameInputQuant(lw.attn_k.type, lw.attn_v.type)) {
        QuantizeBatchPacked(pool, lw.attn_v.type, xb, batch, hidden, q_buf, q_stride);
      }
      MatMulBatchPreQuantized(pool, lw.attn_v, q_buf, q_stride, batch, v, kv_dim);
    }

    // 2c & 2d. Parallel RoPE (precomputed) + QK-Norm + KV store
    const bool has_q_norm = lw.attn_q_norm.Valid();
    const bool has_k_norm = lw.attn_k_norm.Valid();
    const float* q_norm_w = has_q_norm ? lw.attn_q_norm.AsF32() : nullptr;
    const float* k_norm_w = has_k_norm ? lw.attn_k_norm.AsF32() : nullptr;
    ParallelTokens(pool, batch, [&](int t) {
      const float* ct = rope_cos + static_cast<size_t>(t) * half_hd;
      const float* st = rope_sin + static_cast<size_t>(t) * half_hd;
      float* qt = q + static_cast<size_t>(t) * q_dim;
      float* kt = k + static_cast<size_t>(t) * kv_dim;
      float* vt = v + static_cast<size_t>(t) * kv_dim;
      for (int h = 0; h < num_heads; ++h) {
        float* qh = qt + static_cast<size_t>(h) * head_dim;
        kernels::ApplyRopeNeoxPrecomputed(qh, ct, st, head_dim);
        if (has_q_norm) {
          kernels::RmsNorm(qh, qh, q_norm_w, head_dim, cfg.rms_norm_eps);
        }
      }
      for (int h = 0; h < num_kv_heads; ++h) {
        float* kh = kt + static_cast<size_t>(h) * head_dim;
        kernels::ApplyRopeNeoxPrecomputed(kh, ct, st, head_dim);
        if (has_k_norm) {
          kernels::RmsNorm(kh, kh, k_norm_w, head_dim, cfg.rms_norm_eps);
        }
      }
      kv.Store(l, pos0 + t, kt, vt);
    });

    // 2e. Causal GQA Attention: fuse 4 query heads per KV head when kv_group == 4
    const int att_stride = sp.att_capacity;
    if (kv_group == 4 && batch >= 4) {
      pool.Run(0, static_cast<uint64_t>(batch * num_kv_heads), [&](uint64_t idx, size_t tid) {
        const int t = static_cast<int>(idx) / num_kv_heads;
        const int kvh = static_cast<int>(idx) % num_kv_heads;
        const int h0 = kvh * 4;
        const int seq_len = pos0 + t + 1;
        const float* q4 = q + (static_cast<size_t>(t) * num_heads + h0) * head_dim;
        float* att4 = att_all + tid * static_cast<size_t>(4) * att_stride;
        float* out4 = xb + (static_cast<size_t>(t) * num_heads + h0) * head_dim;

        kernels::AttentionGqa4Q8(q4, kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 seq_len, head_dim, inv_sqrt_hd, att4, out4);
      });
    } else {
      pool.Run(0, static_cast<uint64_t>(batch * num_heads), [&](uint64_t idx, size_t tid) {
        const int t = static_cast<int>(idx) / num_heads;
        const int h = static_cast<int>(idx) % num_heads;
        const int kvh = h / kv_group;
        const int seq_len = pos0 + t + 1;
        const float* qh = q + (static_cast<size_t>(t) * num_heads + h) * head_dim;
        float* att = att_all + tid * static_cast<size_t>(4) * att_stride;
        float* out_h = xb + (static_cast<size_t>(t) * num_heads + h) * head_dim;

        kernels::AttentionHeadQ8(qh, kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 seq_len, head_dim, inv_sqrt_hd, att, out_h);
      });
    }

    // 2f. Batched attention output projection
    QuantizeBatchPacked(pool, lw.attn_output.type, xb, batch, hidden, q_buf, q_stride);
    MatMulBatchPreQuantized(pool, lw.attn_output, q_buf, q_stride, batch, xb2, hidden);

    // 2g. Fused Attention Residual Add + Pre-FFN RMSNorm + Packed Activation Quantization
    const float* ffn_norm_w = lw.ffn_norm.AsF32();
    const GgmlType gate_type = lw.ffn_gate.type;
    ParallelTokens(pool, batch, [&](int t) {
      float* xt = x + static_cast<size_t>(t) * hidden;
      float* xbt = xb + static_cast<size_t>(t) * hidden;
      kernels::VecAdd(xt, xb2 + static_cast<size_t>(t) * hidden, hidden);
      kernels::RmsNorm(xbt, xt, ffn_norm_w, hidden, cfg.rms_norm_eps);
      kernels::QuantizeInputPacked(gate_type, xbt, hidden, q_buf, q_stride, t, batch);
    });

    // 2h. Batched Fused FFN Gate + Up projections
    if (lw.ffn_gate.type == lw.ffn_up.type) {
      MatMulBatch2Fused(pool, lw.ffn_gate, hb, inter, lw.ffn_up, hb2, inter, q_buf, q_stride, batch);
    } else {
      MatMulBatchPreQuantized(pool, lw.ffn_gate, q_buf, q_stride, batch, hb, inter);
      if (!SameInputQuant(lw.ffn_gate.type, lw.ffn_up.type)) {
        QuantizeBatchPacked(pool, lw.ffn_up.type, xb, batch, hidden, q_buf, q_stride);
      }
      MatMulBatchPreQuantized(pool, lw.ffn_up, q_buf, q_stride, batch, hb2, inter);
    }

    // 2i. Fused SwiGLU + Packed Activation Quantization -> Batched Down projection (into xb2, fused into next layer!)
    const GgmlType down_type = lw.ffn_down.type;
    ParallelTokens(pool, batch, [&](int t) {
      float* hbt = hb + static_cast<size_t>(t) * inter;
      const float* hb2t = hb2 + static_cast<size_t>(t) * inter;
      kernels::SwiGLU(hbt, hbt, hb2t, inter);
      kernels::QuantizeInputPacked(down_type, hbt, inter, q_buf, q_stride, t, batch);
    });
    MatMulBatchPreQuantized(pool, lw.ffn_down, q_buf, q_stride, batch, xb2, hidden);
  }

  kv.set_current_len(pos0 + batch);

  // 3. Final FFN residual + Final RMSNorm + LM Head on the LAST token only
  if (compute_last_logits) {
    float* x_last = x + static_cast<size_t>(batch - 1) * hidden;
    const float* xb2_last = xb2 + static_cast<size_t>(batch - 1) * hidden;
    kernels::VecAdd(x_last, xb2_last, hidden);
    kernels::RmsNorm(x_last, x_last, model.output_norm.AsF32(), hidden, cfg.rms_norm_eps);
    MatMulParallel(pool, model.output, x_last, sp.logits.get(), q_buf);
  }
}

}  // namespace

void ForwardPrefill(const ModelWeights& model,
                    KvCache& kv,
                    Scratchpad& sp,
                    hwy::ThreadPool& pool,
                    const int32_t* tokens,
                    int n_tokens) {
  int pos = 0;
  while (pos < n_tokens) {
    const int chunk = std::min(Scratchpad::kPrefillBatch, n_tokens - pos);
    const bool is_last = (pos + chunk == n_tokens);
    if (chunk == 1) {
      ForwardToken(model, kv, sp, pool, tokens[pos], pos, is_last);
    } else {
      ForwardBatchChunk(model, kv, sp, pool, tokens + pos, pos, chunk, is_last);
    }
    pos += chunk;
  }
}

}  // namespace hymt
