#include "model/forward.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>

namespace hymt {

namespace {

constexpr int kSmallBatchMax = 3;

struct ProjTarget {
  const TensorView* w;
  float* y;
  size_t y_stride;
};

inline bool SameInputQuant(GgmlType a, GgmlType b) {
  if (a == b) return true;
  const bool a_q8k = (a == GgmlType::Q4_K || a == GgmlType::Q6_K);
  const bool b_q8k = (b == GgmlType::Q4_K || b == GgmlType::Q6_K);
  return a_q8k && b_q8k;
}

template <class Fn>
void ParallelTokens(hwy::ThreadPool& pool, int batch, const Fn& fn) {
  const uint64_t n_workers = std::max<uint64_t>(1, static_cast<uint64_t>(pool.NumWorkers()));
  if (batch <= 4 || n_workers <= 1) {
    for (int t = 0; t < batch; ++t) fn(t);
    return;
  }
  const uint64_t tasks = std::min<uint64_t>(n_workers * 4, static_cast<uint64_t>(batch));
  pool.Run(0, tasks, [&](uint64_t tid, size_t /*worker*/) {
    const int t0 = static_cast<int>((static_cast<uint64_t>(batch) * tid) / tasks);
    const int t1 = static_cast<int>((static_cast<uint64_t>(batch) * (tid + 1)) / tasks);
    for (int t = t0; t < t1; ++t) fn(t);
  });
}

inline void QuantizeTokenForBatch(GgmlType wtype, const float* x, int cols,
                                  uint8_t* q_buf, size_t q_stride, int t, int batch) {
  if (batch <= kSmallBatchMax) {
    kernels::QuantizeInputFor(wtype, x, cols, q_buf + static_cast<size_t>(t) * q_stride);
  } else {
    kernels::QuantizeInputPacked(wtype, x, cols, q_buf, q_stride, t, batch);
  }
}

void QuantizeBatch(hwy::ThreadPool& pool, GgmlType wtype, const float* x_batch,
                   int batch, int cols, uint8_t* q_buf, size_t q_stride) {
  if (batch == 1) {
    kernels::QuantizeInputFor(wtype, x_batch, cols, q_buf);
    return;
  }
  ParallelTokens(pool, batch, [&](int t) {
    QuantizeTokenForBatch(wtype, x_batch + static_cast<size_t>(t) * cols, cols,
                          q_buf, q_stride, t, batch);
  });
}

inline void RunMatMulRows(GgmlType wtype, const uint8_t* rows_ptr, size_t row_bytes,
                          size_t num_rows, const uint8_t* q_buf, size_t q_stride,
                          int batch, int cols, float* y_out, size_t y_stride) {
  if (batch == 1) {
    kernels::DispatchMatVecRows(wtype, rows_ptr, row_bytes, num_rows, q_buf, cols, y_out);
  } else if (batch <= kSmallBatchMax) {
    for (int t = 0; t < batch; ++t) {
      kernels::DispatchMatVecRows(wtype, rows_ptr, row_bytes, num_rows,
                                  q_buf + static_cast<size_t>(t) * q_stride,
                                  cols, y_out + static_cast<size_t>(t) * y_stride);
    }
  } else {
    kernels::DispatchMatMulBatch(wtype, rows_ptr, row_bytes, num_rows,
                                 q_buf, q_stride, batch, cols, y_out, y_stride);
  }
}

// Hybrid-aware coarse dynamic partitioning across 1..3 matrices sharing a single barrier.
// Aligns slices to 16 rows (64B cache line) so fast P-cores take more chunks than E-cores
// while keeping weight slices L2-resident across tokens for small batches (B <= 3).
void MatMulGroup(hwy::ThreadPool& pool,
                 const ProjTarget* targets,
                 int count,
                 const uint8_t* q_buf,
                 size_t q_stride,
                 int batch) {
  const uint64_t n_threads = static_cast<uint64_t>(pool.NumWorkers()) + 1;
  uint64_t b_end[4] = {0, 0, 0, 0};
  for (int i = 0; i < count; ++i) {
    b_end[i + 1] = b_end[i] + (targets[i].w->rows + 15) / 16;
  }
  const uint64_t total_b = b_end[count];
  // Short matvec slices reduce the time spent waiting for slower cores.
  // Batched projections benefit from larger slices for activation reuse.
  const bool large_output = count == 1 && targets[0].w->rows >= 16384;
  // A full vocabulary projection spans far more rows than the FFN.
  // Give workers smaller pieces of the final projection to balance the tail.
  const uint64_t decode_slices = large_output ? 48 : 16;
  const uint64_t mult = batch == 1 ? decode_slices : (large_output ? 8 : 4);
  const uint64_t tasks = std::min(n_threads * mult, total_b);
  const int cols = static_cast<int>(targets[0].w->cols);
  const GgmlType wtype = targets[0].w->type;

  pool.Run(0, tasks, [&](uint64_t tid, size_t /*worker*/) {
    const uint64_t lo = (total_b * tid) / tasks;
    const uint64_t hi = (total_b * (tid + 1)) / tasks;
    for (int i = 0; i < count; ++i) {
      if (lo >= b_end[i + 1] || hi <= b_end[i]) continue;
      const TensorView& W = *targets[i].w;
      const uint64_t r0 = (std::max(lo, b_end[i]) - b_end[i]) * 16;
      const uint64_t r1 = std::min((std::min(hi, b_end[i + 1]) - b_end[i]) * 16, W.rows);
      if (r0 < r1) {
        RunMatMulRows(wtype, W.RowPtr(r0), W.row_bytes, static_cast<size_t>(r1 - r0),
                      q_buf, q_stride, batch, cols, targets[i].y + r0, targets[i].y_stride);
      }
    }
  });
}

// Runs 1..3 projections sharing the same FP32 input `x` (shape [batch, cols]).
// Fuses contiguous same-type projections into one ThreadPool barrier and avoids redundant
// re-quantization when adjacent weight types share the same input activation format.
void ProjectSharedInput(hwy::ThreadPool& pool,
                        const float* x,
                        int cols,
                        const ProjTarget* targets,
                        int count,
                        uint8_t* q_buf,
                        size_t q_stride,
                        int batch,
                        bool first_already_quantized) {
  GgmlType cur_qtype = targets[0].w->type;
  if (!first_already_quantized) {
    QuantizeBatch(pool, cur_qtype, x, batch, cols, q_buf, q_stride);
  }
  int i = 0;
  while (i < count) {
    const GgmlType wtype = targets[i].w->type;
    if (i > 0 && !SameInputQuant(cur_qtype, wtype)) {
      QuantizeBatch(pool, wtype, x, batch, cols, q_buf, q_stride);
      cur_qtype = wtype;
    }
    int j = i + 1;
    while (j < count && targets[j].w->type == wtype) ++j;
    MatMulGroup(pool, targets + i, j - i, q_buf, q_stride, batch);
    i = j;
  }
}

uint8_t* TryPrepareFfnDown(hwy::ThreadPool& pool, const LayerWeights& weights,
                           Scratchpad& sp, int hidden, int inter) {
  const GgmlType gate_type = weights.ffn_gate.type;
  const GgmlType up_type = weights.ffn_up.type;
  const GgmlType down_type = weights.ffn_down.type;

  const bool down_q2 = (down_type == GgmlType::Q2_0C);
  const bool down_q8k = (down_type == GgmlType::Q4_K || down_type == GgmlType::Q6_K);
  if ((!down_q2 && !down_q8k) || !SameInputQuant(gate_type, up_type)) {
    return nullptr;
  }

  static_assert(kActQ2_0CBlock == kQkK);
  constexpr int kChunk = kQkK;
  if (inter % kChunk != 0 || kChunk % kernels::SwiGLUVectorLanes() != 0) {
    return nullptr;
  }

  auto* input = sp.q_buf.get();
  auto* down = input + sp.q_stride;
  kernels::QuantizeInputFor(gate_type, sp.xb.get(), hidden, input);
  // Each task produces one complete Down activation block. Keep its storage
  // separate from the shared Gate/Up input until all tasks have finished.
  pool.Run(0, static_cast<uint64_t>(inter / kChunk), [&](uint64_t block, size_t) {
    const size_t row = static_cast<size_t>(block) * kChunk;
    alignas(64) float gate[kChunk], up[kChunk];
    kernels::DispatchMatVecRows(gate_type, weights.ffn_gate.RowPtr(row),
                                weights.ffn_gate.row_bytes, kChunk, input, hidden, gate);
    kernels::DispatchMatVecRows(up_type, weights.ffn_up.RowPtr(row),
                                weights.ffn_up.row_bytes, kChunk, input, hidden, up);
    if (down_q2) {
      kernels::SwiGLUQ2(gate, up, reinterpret_cast<ActQ2_0C*>(down) + block);
    } else {
      kernels::SwiGLUQ8K(gate, up, reinterpret_cast<BlockQ8K*>(down) + block);
    }
  });
  return down;
}

inline void ApplyHeadsRopeAndNorm(float* vec, int n_heads, int head_dim,
                                  const float* cos, const float* sin,
                                  const float* norm_w, float eps) {
  for (int h = 0; h < n_heads; ++h) {
    float* vh = vec + static_cast<size_t>(h) * head_dim;
    kernels::ApplyRopeNeoxPrecomputed(vh, cos, sin, head_dim);
    if (norm_w) {
      kernels::RmsNorm(vh, vh, norm_w, head_dim, eps);
    }
  }
}

// Zero-overhead single-token fast path (used automatically when batch == 1).
void ForwardToken(const ModelWeights& model,
                  KvCache& kv,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  int32_t token_id,
                  int pos,
                  bool needs_output) {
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
  uint8_t* q_buf = sp.q_buf.get();

  // Precompute RoPE cos/sin ONCE for this position (reused across all layers & heads).
  kernels::ComputeRopeCosSin(rope_cos, rope_sin, head_dim, pos, cfg.rope_freq_base);

  // 1. Token embedding lookup
  const uint64_t safe_tok = (token_id >= 0 && token_id < cfg.vocab_size)
                                ? static_cast<uint64_t>(token_id)
                                : 0;
  kernels::DequantizeRow(model.token_embd.type, model.token_embd.RowPtr(safe_tok), x, hidden);

  // 2. Transformer layers (hunyuan-dense)
  for (int l = 0; l < cfg.num_layers; ++l) {
    const LayerWeights& lw = model.layers[static_cast<size_t>(l)];

    // 2a-2b. Pre-attention RMSNorm + fused Q, K, V projections
    kernels::RmsNorm(xb, x, lw.attn_norm.AsF32(), hidden, cfg.rms_norm_eps);
    const ProjTarget qkv[3] = {
        {&lw.attn_q, q, 0},
        {&lw.attn_k, k, 0},
        {&lw.attn_v, v, 0},
    };
    ProjectSharedInput(pool, xb, hidden, qkv, 3, q_buf, 0, 1, false);

    // 2c-2d. Per-head RoPE + QK-Norm (hunyuan-dense order) + KV store
    const float* q_norm_w = lw.attn_q_norm.Valid() ? lw.attn_q_norm.AsF32() : nullptr;
    const float* k_norm_w = lw.attn_k_norm.Valid() ? lw.attn_k_norm.AsF32() : nullptr;
    ApplyHeadsRopeAndNorm(q, num_heads, head_dim, rope_cos, rope_sin, q_norm_w, cfg.rms_norm_eps);
    ApplyHeadsRopeAndNorm(k, num_kv_heads, head_dim, rope_cos, rope_sin, k_norm_w, cfg.rms_norm_eps);
    kv.Store(l, pos, k, v);

    // 2e. Multi-head Grouped-Query Attention (Q8_0 INT8 kernel; 4-head fused + Split-K on long context)
    const int att_stride = sp.att_capacity;
    if (kv_group == 4 && seq_len >= 256) {
      const int n_threads = static_cast<int>(pool.NumWorkers());
      const int target = (n_threads + num_kv_heads - 1) / num_kv_heads;
      const int splits = std::clamp(std::min(target, seq_len / 128), 1, sp.attn_max_splits);

      if (splits > 1) {
        const size_t slot_floats = sp.attn_slot_floats;
        const size_t out_floats = static_cast<size_t>(4) * head_dim;
        float* partials = sp.attn_partial.get();
        pool.Run(0, static_cast<uint64_t>(num_kv_heads * splits), [&](uint64_t task, size_t tid) {
          const int kvh = static_cast<int>(task) / splits;
          const int sp_idx = static_cast<int>(task) % splits;
          const int s0 = (seq_len * sp_idx) / splits;
          const int s1 = (seq_len * (sp_idx + 1)) / splits;
          const int h0 = kvh * 4;
          float* slot = partials + (static_cast<size_t>(kvh) * splits + sp_idx) * slot_floats;
          kernels::AttentionGqa4Q8Partial(
              q + static_cast<size_t>(h0) * head_dim,
              kv.KeyPtr(l, kvh, s0), kv.KeyScale(l, kvh, s0),
              kv.ValPtr(l, kvh, s0), kv.ValScale(l, kvh, s0),
              s1 - s0, head_dim, inv_sqrt_hd,
              att_all + tid * static_cast<size_t>(4) * att_stride,
              slot, slot + out_floats, slot + out_floats + 4);
        });
        for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
          const int h0 = kvh * 4;
          const float* kv_partials = partials + static_cast<size_t>(kvh) * splits * slot_floats;
          kernels::AttentionGqa4MergeSplits(kv_partials, slot_floats, splits, head_dim,
                                            xb + static_cast<size_t>(h0) * head_dim);
        }
      } else {
        pool.Run(0, static_cast<uint64_t>(num_kv_heads), [&](uint64_t kvh_u64, size_t tid) {
          const int kvh = static_cast<int>(kvh_u64);
          const int h0 = kvh * 4;
          kernels::AttentionGqa4Q8(q + static_cast<size_t>(h0) * head_dim,
                                   kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                   kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                   seq_len, head_dim, inv_sqrt_hd,
                                   att_all + tid * static_cast<size_t>(4) * att_stride,
                                   xb + static_cast<size_t>(h0) * head_dim);
        });
      }
    } else {
      pool.Run(0, static_cast<uint64_t>(num_heads), [&](uint64_t h_u64, size_t tid) {
        const int h = static_cast<int>(h_u64);
        const int kvh = h / kv_group;
        kernels::AttentionHeadQ8(q + static_cast<size_t>(h) * head_dim,
                                 kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 seq_len, head_dim, inv_sqrt_hd,
                                 att_all + tid * static_cast<size_t>(att_stride),
                                 xb + static_cast<size_t>(h) * head_dim);
      });
    }

    // 2f. Attention output projection + residual
    const ProjTarget o_proj = {&lw.attn_output, xb2, 0};
    ProjectSharedInput(pool, xb, hidden, &o_proj, 1, q_buf, 0, 1, false);
    kernels::VecAdd(x, xb2, hidden);

    // 2g-2h. Pre-FFN RMSNorm + fused FFN Gate & Up projections
    kernels::RmsNorm(xb, x, lw.ffn_norm.AsF32(), hidden, cfg.rms_norm_eps);
    uint8_t* down_q = TryPrepareFfnDown(pool, lw, sp, hidden, inter);
    if (!down_q) {
      const ProjTarget ffn_gu[2] = {
          {&lw.ffn_gate, hb, 0},
          {&lw.ffn_up, hb2, 0},
      };
      ProjectSharedInput(pool, xb, hidden, ffn_gu, 2, q_buf, 0, 1, false);
      kernels::SwiGLU(hb, hb, hb2, inter);
    }

    // 2i. Down projection + residual
    const ProjTarget ffn_d = {&lw.ffn_down, xb, 0};
    ProjectSharedInput(pool, hb, inter, &ffn_d, 1, down_q ? down_q : q_buf, 0, 1,
                       down_q != nullptr);
    kernels::VecAdd(x, xb, hidden);
  }

  kv.set_current_len(seq_len);

  if (needs_output)
    kernels::RmsNorm(xb, x, model.output_norm.AsF32(), hidden, cfg.rms_norm_eps);
}

}  // namespace

void ForwardBatch(const ModelWeights& model,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  const BatchToken* items,
                  int batch) {
  if (batch <= 0) return;
  if (batch == 1) {
    const BatchToken& it = items[0];
    ForwardToken(model, *it.kv, sp, pool, it.token_id, it.pos, it.logit_slot >= 0);
    return;
  }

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

  int max_seq_len = 0;
  for (int t = 0; t < batch; ++t) {
    max_seq_len = std::max(max_seq_len, items[t].pos + 1);
  }
  const bool use_gqa4 = (kv_group == 4) && (batch >= 4 || max_seq_len >= 256);

  // 1. Token embeddings + RoPE cos/sin tables computed ONCE for the whole batch
  const int half_hd = head_dim / 2;
  ParallelTokens(pool, batch, [&](int t) {
    const int32_t tok = items[t].token_id;
    const uint64_t safe_tok = (tok >= 0 && tok < cfg.vocab_size) ? static_cast<uint64_t>(tok) : 0;
    kernels::DequantizeRow(model.token_embd.type, model.token_embd.RowPtr(safe_tok),
                           x + static_cast<size_t>(t) * hidden, hidden);
    kernels::ComputeRopeCosSin(rope_cos + static_cast<size_t>(t) * half_hd,
                               rope_sin + static_cast<size_t>(t) * half_hd,
                               head_dim, items[t].pos, cfg.rope_freq_base);
  });

  BatchToken selected[Scratchpad::kPrefillBatch];
  // 2. Transformer layers (reading each weight matrix ONCE for all `batch` tokens)
  for (int l = 0; l < cfg.num_layers; ++l) {
    const LayerWeights& lw = model.layers[static_cast<size_t>(l)];

    // 2a. Fused [prev FFN residual add +] Pre-attention RMSNorm + Activation Quantization
    const float* attn_norm_w = lw.attn_norm.AsF32();
    const GgmlType q_type = lw.attn_q.type;
    ParallelTokens(pool, batch, [&](int t) {
      float* xt = x + static_cast<size_t>(t) * hidden;
      float* xbt = xb + static_cast<size_t>(t) * hidden;
      if (l > 0) kernels::VecAdd(xt, xb2 + static_cast<size_t>(t) * hidden, hidden);
      kernels::RmsNorm(xbt, xt, attn_norm_w, hidden, cfg.rms_norm_eps);
      QuantizeTokenForBatch(q_type, xbt, hidden, q_buf, q_stride, t, batch);
    });

    // 2b. Batched Q, K, V projections
    const ProjTarget qkv[3] = {
        {&lw.attn_q, q, static_cast<size_t>(q_dim)},
        {&lw.attn_k, k, static_cast<size_t>(kv_dim)},
        {&lw.attn_v, v, static_cast<size_t>(kv_dim)},
    };
    ProjectSharedInput(pool, xb, hidden, qkv, 3, q_buf, q_stride, batch, true);

    // 2c-2d. Parallel RoPE + QK-Norm + KV store into each token's own KvCache
    const float* q_norm_w = lw.attn_q_norm.Valid() ? lw.attn_q_norm.AsF32() : nullptr;
    const float* k_norm_w = lw.attn_k_norm.Valid() ? lw.attn_k_norm.AsF32() : nullptr;
    ParallelTokens(pool, batch, [&](int t) {
      const float* ct = rope_cos + static_cast<size_t>(t) * half_hd;
      const float* st = rope_sin + static_cast<size_t>(t) * half_hd;
      float* qt = q + static_cast<size_t>(t) * q_dim;
      float* kt = k + static_cast<size_t>(t) * kv_dim;
      float* vt = v + static_cast<size_t>(t) * kv_dim;
      ApplyHeadsRopeAndNorm(qt, num_heads, head_dim, ct, st, q_norm_w, cfg.rms_norm_eps);
      ApplyHeadsRopeAndNorm(kt, num_kv_heads, head_dim, ct, st, k_norm_w, cfg.rms_norm_eps);
      items[t].kv->Store(l, items[t].pos, kt, vt);
    });

    // The last layer only needs K/V for non-output prompt rows. Compact
    // residuals and queries in place after all stores, before attention.
    if (l + 1 == cfg.num_layers) {
      int outputs = 0;
      for (int t = 0; t < batch; ++t) {
        auto& kv = *items[t].kv;
        kv.set_current_len(std::max(kv.current_len(), items[t].pos + 1));
        outputs += items[t].logit_slot >= 0;
      }
      if (!outputs) return;
      // Keep the original matmul family (packed vs matvec) for rounding.
      const int keep = batch > kSmallBatchMax ? std::max(outputs, kSmallBatchMax + 1) : outputs;
      if (keep < batch) {
        int padding = keep - outputs;
        int dst = 0;
        for (int t = 0; t < batch; ++t) {
          if (items[t].logit_slot < 0) {
            if (!padding) continue;
            --padding;
          }
          if (dst != t) {
            std::copy_n(x + t * hidden, hidden, x + dst * hidden);
            std::copy_n(q + t * q_dim, q_dim, q + dst * q_dim);
          }
          selected[dst++] = items[t];
        }
        items = selected;
        batch = keep;
      }
    }

    // 2e. Causal GQA Attention per token against its own KvCache.
    // Order by KV/query head outer and fold token indices (heavy paired with light)
    // to balance causal sequence work across threads while maximizing KV cache locality.
    const int att_stride = sp.att_capacity;
    if (use_gqa4) {
      pool.Run(0, static_cast<uint64_t>(batch * num_kv_heads), [&](uint64_t idx, size_t tid) {
        const int kvh = static_cast<int>(idx) / batch;
        const int raw_t = static_cast<int>(idx) % batch;
        const int t = (raw_t & 1) ? (raw_t >> 1) : (batch - 1 - (raw_t >> 1));
        const int h0 = kvh * 4;
        const KvCache& kv = *items[t].kv;
        kernels::AttentionGqa4Q8(q + (static_cast<size_t>(t) * num_heads + h0) * head_dim,
                                 kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 items[t].pos + 1, head_dim, inv_sqrt_hd,
                                 att_all + tid * static_cast<size_t>(4) * att_stride,
                                 xb + (static_cast<size_t>(t) * num_heads + h0) * head_dim);
      });
    } else {
      pool.Run(0, static_cast<uint64_t>(batch * num_heads), [&](uint64_t idx, size_t tid) {
        const int h = static_cast<int>(idx) / batch;
        const int raw_t = static_cast<int>(idx) % batch;
        const int t = (raw_t & 1) ? (raw_t >> 1) : (batch - 1 - (raw_t >> 1));
        const int kvh = h / kv_group;
        const KvCache& kv = *items[t].kv;
        kernels::AttentionHeadQ8(q + (static_cast<size_t>(t) * num_heads + h) * head_dim,
                                 kv.KeyPtr(l, kvh, 0), kv.KeyScale(l, kvh, 0),
                                 kv.ValPtr(l, kvh, 0), kv.ValScale(l, kvh, 0),
                                 items[t].pos + 1, head_dim, inv_sqrt_hd,
                                 att_all + tid * static_cast<size_t>(4) * att_stride,
                                 xb + (static_cast<size_t>(t) * num_heads + h) * head_dim);
      });
    }

    // 2f. Batched attention output projection
    const ProjTarget o_proj = {&lw.attn_output, xb2, static_cast<size_t>(hidden)};
    ProjectSharedInput(pool, xb, hidden, &o_proj, 1, q_buf, q_stride, batch, false);

    // 2g. Fused Attention Residual Add + Pre-FFN RMSNorm + Activation Quantization
    const float* ffn_norm_w = lw.ffn_norm.AsF32();
    const GgmlType gate_type = lw.ffn_gate.type;
    ParallelTokens(pool, batch, [&](int t) {
      float* xt = x + static_cast<size_t>(t) * hidden;
      float* xbt = xb + static_cast<size_t>(t) * hidden;
      kernels::VecAdd(xt, xb2 + static_cast<size_t>(t) * hidden, hidden);
      kernels::RmsNorm(xbt, xt, ffn_norm_w, hidden, cfg.rms_norm_eps);
      QuantizeTokenForBatch(gate_type, xbt, hidden, q_buf, q_stride, t, batch);
    });

    // 2h. Batched Fused FFN Gate + Up projections
    const ProjTarget ffn_gu[2] = {
        {&lw.ffn_gate, hb, static_cast<size_t>(inter)},
        {&lw.ffn_up, hb2, static_cast<size_t>(inter)},
    };
    ProjectSharedInput(pool, xb, hidden, ffn_gu, 2, q_buf, q_stride, batch, true);

    // 2i. Fused SwiGLU + Activation Quantization -> Batched Down projection
    const GgmlType down_type = lw.ffn_down.type;
    ParallelTokens(pool, batch, [&](int t) {
      float* hbt = hb + static_cast<size_t>(t) * inter;
      kernels::SwiGLU(hbt, hbt, hb2 + static_cast<size_t>(t) * inter, inter);
      QuantizeTokenForBatch(down_type, hbt, inter, q_buf, q_stride, t, batch);
    });
    const ProjTarget ffn_d = {&lw.ffn_down, xb2, static_cast<size_t>(hidden)};
    ProjectSharedInput(pool, hb, inter, &ffn_d, 1, q_buf, q_stride, batch, true);
  }

  // Normalize only rows requested by the LM head.
  const float* out_norm_w = model.output_norm.AsF32();
  for (int t = 0; t < batch; ++t) {
    const int slot = items[t].logit_slot;
    if (slot < 0) continue;
    float* xt = x + static_cast<size_t>(t) * hidden;
    float* dst = xb + static_cast<size_t>(slot) * hidden;
    kernels::VecAdd(xt, xb2 + static_cast<size_t>(t) * hidden, hidden);
    kernels::RmsNorm(dst, xt, out_norm_w, hidden, cfg.rms_norm_eps);
  }
}

void ProjectLogits(const TensorView& w, const float* input, Scratchpad& sp,
                   hwy::ThreadPool& pool, int count,
                   size_t row_begin, size_t row_end) {
  if (row_end == 0 || row_end > w.rows) row_end = w.rows;
  const TensorView view = (row_begin == 0 && row_end == w.rows)
                              ? w
                              : TensorView{w.RowPtr(row_begin), w.cols, row_end - row_begin,
                                           w.type, w.row_bytes};
  const ProjTarget target = {&view, sp.logits.get() + row_begin, static_cast<size_t>(w.rows)};
  ProjectSharedInput(pool, input, static_cast<int>(w.cols), &target, 1,
                     sp.q_buf.get(), sp.q_stride, count, false);
}

}  // namespace hymt
