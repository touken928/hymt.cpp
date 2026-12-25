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

  // The caller already quantized the normalized gate input.
  auto* input = sp.q_buf.get();
  auto* down = input + sp.q_stride;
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

// Long single-token decode can split each KV head across workers.
void SplitAttention(hwy::ThreadPool& pool, Scratchpad& sp, const ModelConfig& cfg,
                    const BatchToken& item, int l, int splits, float inv_sqrt_hd) {
  const KvCache& kv = *item.kv;
  const int seq_len = item.pos + 1;
  const int num_kv_heads = cfg.num_kv_heads;
  const int head_dim = cfg.head_dim;
  const int att_stride = sp.att_capacity;
  float* att_all = sp.att.get();
  const float* q = sp.q.get();
  float* xb = sp.xb.get();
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
}

// Fold short and long sequences together within each head to balance causal work.
void Attention(hwy::ThreadPool& pool, Scratchpad& sp, const ModelConfig& cfg,
               const BatchToken* items, int batch, int layer, bool gqa4, float scale) {
  const int width = gqa4 ? 4 : 1;
  const int groups = cfg.num_heads / width;
  const int kv_group = cfg.kv_group_size();
  const auto kernel = gqa4 ? kernels::AttentionGqa4Q8 : kernels::AttentionHeadQ8;
  pool.Run(0, static_cast<uint64_t>(batch * groups), [&](uint64_t idx, size_t tid) {
    const int h = static_cast<int>(idx) / batch * width;
    const int raw = static_cast<int>(idx) % batch;
    const int t = (raw & 1) ? raw / 2 : batch - 1 - raw / 2;
    const int kvh = h / kv_group;
    const KvCache& kv = *items[t].kv;
    const size_t offset = (static_cast<size_t>(t) * cfg.num_heads + h) * cfg.head_dim;
    kernel(sp.q.get() + offset, kv.KeyPtr(layer, kvh, 0), kv.KeyScale(layer, kvh, 0),
           kv.ValPtr(layer, kvh, 0), kv.ValScale(layer, kvh, 0),
           items[t].pos + 1, cfg.head_dim, scale,
           sp.att.get() + tid * width * sp.att_capacity, sp.xb.get() + offset);
  });
}

}  // namespace

void ForwardBatch(const ModelWeights& model,
                  Scratchpad& sp,
                  hwy::ThreadPool& pool,
                  const BatchToken* items,
                  int batch) {
  if (batch <= 0) return;
  const bool decode = batch == 1;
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
  float* rope_cos = sp.rope_cos.get();
  float* rope_sin = sp.rope_sin.get();
  uint8_t* q_buf = sp.q_buf.get();

  int max_seq_len = 0;
  for (int t = 0; t < batch; ++t) {
    max_seq_len = std::max(max_seq_len, items[t].pos + 1);
  }
  const bool use_gqa4 = (kv_group == 4) && (batch >= 4 || max_seq_len >= 256);

  int splits = 1;
  if (decode && use_gqa4) {
    const int target = (static_cast<int>(pool.NumWorkers()) + num_kv_heads - 1) / num_kv_heads;
    splits = std::clamp(std::min(target, max_seq_len / 128), 1, sp.attn_max_splits);
  }

  // Token embeddings + RoPE cos/sin tables computed ONCE for the whole batch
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

  // Fuse residual addition, RMSNorm and input quantization in one token pass.
  auto normalize = [&](const TensorView& norm, GgmlType type, bool add_residual) {
    ParallelTokens(pool, batch, [&](int t) {
      const size_t offset = static_cast<size_t>(t) * hidden;
      float* xt = x + offset;
      float* xbt = xb + offset;
      if (add_residual) kernels::VecAdd(xt, xb2 + offset, hidden);
      kernels::RmsNorm(xbt, xt, norm.AsF32(), hidden, cfg.rms_norm_eps);
      QuantizeTokenForBatch(type, xbt, hidden, q_buf, q_stride, t, batch);
    });
  };

  BatchToken selected[Scratchpad::kPrefillBatch];
  // Transformer layers (reading each weight matrix ONCE for all `batch` tokens)
  for (int l = 0; l < cfg.num_layers; ++l) {
    const LayerWeights& lw = model.layers[static_cast<size_t>(l)];

    normalize(lw.attn_norm, lw.attn_q.type, l > 0);

    // Batched Q, K, V projections
    const ProjTarget qkv[3] = {
        {&lw.attn_q, q, static_cast<size_t>(q_dim)},
        {&lw.attn_k, k, static_cast<size_t>(kv_dim)},
        {&lw.attn_v, v, static_cast<size_t>(kv_dim)},
    };
    ProjectSharedInput(pool, xb, hidden, qkv, 3, q_buf, q_stride, batch, true);

    // Parallel RoPE + QK-Norm + KV store into each token's own KvCache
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

    if (splits > 1)
      SplitAttention(pool, sp, cfg, items[0], l, splits, inv_sqrt_hd);
    else
      Attention(pool, sp, cfg, items, batch, l, use_gqa4, inv_sqrt_hd);

    // Batched attention output projection
    const ProjTarget o_proj = {&lw.attn_output, xb2, static_cast<size_t>(hidden)};
    ProjectSharedInput(pool, xb, hidden, &o_proj, 1, q_buf, q_stride, batch, false);

    normalize(lw.ffn_norm, lw.ffn_gate.type, true);

    // Single-token decode can fuse Gate, Up, SwiGLU and Down input quantization.
    uint8_t* down = decode ? TryPrepareFfnDown(pool, lw, sp, hidden, inter) : nullptr;
    if (!down) {
      // Batched Fused FFN Gate + Up projections
      const ProjTarget ffn_gu[2] = {
          {&lw.ffn_gate, hb, static_cast<size_t>(inter)},
          {&lw.ffn_up, hb2, static_cast<size_t>(inter)},
      };
      ProjectSharedInput(pool, xb, hidden, ffn_gu, 2, q_buf, q_stride, batch, true);

      // Fused SwiGLU + Activation Quantization -> Batched Down projection
      const GgmlType down_type = lw.ffn_down.type;
      ParallelTokens(pool, batch, [&](int t) {
        float* hbt = hb + static_cast<size_t>(t) * inter;
        kernels::SwiGLU(hbt, hbt, hb2 + static_cast<size_t>(t) * inter, inter);
        QuantizeTokenForBatch(down_type, hbt, inter, q_buf, q_stride, t, batch);
      });
      down = q_buf;
    }
    const ProjTarget ffn_d = {&lw.ffn_down, xb2, static_cast<size_t>(hidden)};
    ProjectSharedInput(pool, hb, inter, &ffn_d, 1, down, q_stride, batch, true);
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
