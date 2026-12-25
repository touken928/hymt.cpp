#include "kernels/kernels.h"
#include "model/forward.h"
#include "hwy/highway.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {
using namespace hymt;

// Exact FP64 reference matching Q8_0 quantized Q*K^T and P*V.
void ReferenceAttentionHeadQ8(const float* q, const int8_t* k_base, const float* k_scales,
                              const int8_t* v_base, const float* v_scales,
                              int seq_len, int head_dim, float scale, float* out) {
  std::vector<int8_t> q_q8(static_cast<size_t>(head_dim));
  const float q_scale = kernels::QuantizeF32ToQ8(q_q8.data(), q, head_dim) * scale;

  std::vector<double> logits(static_cast<size_t>(seq_len));
  double max_l = -std::numeric_limits<double>::infinity();
  for (int t = 0; t < seq_len; ++t) {
    int32_t dot = 0;
    const int8_t* kt = k_base + static_cast<size_t>(t) * head_dim;
    for (int i = 0; i < head_dim; ++i) {
      dot += static_cast<int32_t>(q_q8[static_cast<size_t>(i)]) * static_cast<int32_t>(kt[i]);
    }
    const double l = static_cast<double>(dot) * (static_cast<double>(q_scale) * k_scales[t]);
    logits[static_cast<size_t>(t)] = l;
    if (l > max_l) max_l = l;
  }

  std::vector<double> weights(static_cast<size_t>(seq_len));
  double sum_exp = 0.0;
  for (int t = 0; t < seq_len; ++t) {
    const double e = std::exp(logits[static_cast<size_t>(t)] - max_l);
    weights[static_cast<size_t>(t)] = e;
    sum_exp += e;
  }
  const double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;

  for (int i = 0; i < head_dim; ++i) {
    double acc = 0.0;
    for (int t = 0; t < seq_len; ++t) {
      const double vf = static_cast<double>(v_base[static_cast<size_t>(t) * head_dim + i]) *
                        static_cast<double>(v_scales[t]);
      acc += (weights[static_cast<size_t>(t)] * inv_sum) * vf;
    }
    out[i] = static_cast<float>(acc);
  }
}

float MaxAbsDiff(const float* a, const float* b, size_t n) {
  float worst = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

bool TestAttentionKernelsForTarget(int head_dim, float logit_boost, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const float scale = (1.0f / std::sqrt(static_cast<float>(head_dim))) * logit_boost;

  const int seq_lens[] = {1, 3, 17, 64, 127, 128, 255, 256, 300, 513, 1024, 1500};
  const int max_seq = 1500;

  std::vector<float> q4(static_cast<size_t>(4) * head_dim);
  std::vector<int8_t> k_q8(static_cast<size_t>(max_seq) * head_dim);
  std::vector<int8_t> v_q8(static_cast<size_t>(max_seq) * head_dim);
  std::vector<float> k_scales(static_cast<size_t>(max_seq));
  std::vector<float> v_scales(static_cast<size_t>(max_seq));
  std::vector<float> tmp_vec(static_cast<size_t>(head_dim));

  for (float& x : q4) x = dist(rng);
  for (int t = 0; t < max_seq; ++t) {
    for (float& x : tmp_vec) x = dist(rng);
    k_scales[static_cast<size_t>(t)] =
        kernels::QuantizeF32ToQ8(k_q8.data() + static_cast<size_t>(t) * head_dim,
                                 tmp_vec.data(), head_dim);
    for (float& x : tmp_vec) x = dist(rng);
    v_scales[static_cast<size_t>(t)] =
        kernels::QuantizeF32ToQ8(v_q8.data() + static_cast<size_t>(t) * head_dim,
                                 tmp_vec.data(), head_dim);
  }

  std::vector<float> att_buf(static_cast<size_t>(4) * max_seq);
  std::vector<float> ref4(static_cast<size_t>(4) * head_dim);
  std::vector<float> head_out4(static_cast<size_t>(4) * head_dim);
  std::vector<float> gqa_out4(static_cast<size_t>(4) * head_dim);
  std::vector<float> split_out4(static_cast<size_t>(4) * head_dim);

  const size_t raw_slot = static_cast<size_t>(4) * head_dim + 8;
  const size_t slot_floats = (raw_slot + 15) & ~static_cast<size_t>(15);
  std::vector<float> partials(8 * slot_floats);

  for (int seq_len : seq_lens) {
    // Reference & single-head kernel
    for (int h = 0; h < 4; ++h) {
      ReferenceAttentionHeadQ8(q4.data() + static_cast<size_t>(h) * head_dim,
                               k_q8.data(), k_scales.data(),
                               v_q8.data(), v_scales.data(),
                               seq_len, head_dim, scale,
                               ref4.data() + static_cast<size_t>(h) * head_dim);
      kernels::AttentionHeadQ8(q4.data() + static_cast<size_t>(h) * head_dim,
                               k_q8.data(), k_scales.data(),
                               v_q8.data(), v_scales.data(),
                               seq_len, head_dim, scale,
                               att_buf.data(),
                               head_out4.data() + static_cast<size_t>(h) * head_dim);
    }

    const float err_head = MaxAbsDiff(head_out4.data(), ref4.data(), ref4.size());
    if (err_head > 1e-5f) {
      std::fprintf(stderr, "AttentionHeadQ8 mismatch (hd=%d seq=%d boost=%.1f): max_err=%g\n",
                   head_dim, seq_len, logit_boost, err_head);
      return false;
    }

    // Fused GQA4 kernel
    kernels::AttentionGqa4Q8(q4.data(), k_q8.data(), k_scales.data(),
                             v_q8.data(), v_scales.data(),
                             seq_len, head_dim, scale, att_buf.data(), gqa_out4.data());
    const float err_gqa = MaxAbsDiff(gqa_out4.data(), ref4.data(), ref4.size());
    if (err_gqa > 1e-5f) {
      std::fprintf(stderr, "AttentionGqa4Q8 mismatch (hd=%d seq=%d boost=%.1f): max_err=%g\n",
                   head_dim, seq_len, logit_boost, err_gqa);
      return false;
    }

    // Split-K partial + merge across various split counts
    for (int splits : {1, 2, 3, 4, 7, 8}) {
      if (splits > seq_len) continue;
      std::fill(partials.begin(), partials.begin() + static_cast<ptrdiff_t>(splits * slot_floats),
                0.0f);
      const size_t out_floats = static_cast<size_t>(4) * head_dim;
      for (int sp = 0; sp < splits; ++sp) {
        const int s0 = (seq_len * sp) / splits;
        const int s1 = (seq_len * (sp + 1)) / splits;
        float* slot = partials.data() + static_cast<size_t>(sp) * slot_floats;
        kernels::AttentionGqa4Q8Partial(
            q4.data(),
            k_q8.data() + static_cast<size_t>(s0) * head_dim, k_scales.data() + s0,
            v_q8.data() + static_cast<size_t>(s0) * head_dim, v_scales.data() + s0,
            s1 - s0, head_dim, scale, att_buf.data(),
            slot, slot + out_floats, slot + out_floats + 4);
      }
      kernels::AttentionGqa4MergeSplits(partials.data(), slot_floats, splits, head_dim,
                                        split_out4.data());

      const float err_split_ref = MaxAbsDiff(split_out4.data(), ref4.data(), ref4.size());
      const float err_split_gqa = MaxAbsDiff(split_out4.data(), gqa_out4.data(), gqa_out4.size());
      if (err_split_ref > 1e-5f || err_split_gqa > 1e-5f) {
        std::fprintf(stderr,
                     "Split-K mismatch (hd=%d seq=%d splits=%d boost=%.1f): err_ref=%g err_gqa=%g\n",
                     head_dim, seq_len, splits, logit_boost, err_split_ref, err_split_gqa);
        return false;
      }
    }
  }
  return true;
}

// End-to-end ForwardToken Split-K and ForwardBatch balanced causal attention consistency test:
// verifies single-thread (splits=1) vs multi-thread (Split-K enabled) on a GQA4 model at seq_len>=256.
bool TestForwardSplitKAndPrefillBalance() {
  constexpr int head_dim = 64;
  constexpr int num_kv_heads = 1;
  constexpr int num_heads = 4;  // kv_group == 4
  constexpr int hidden = num_heads * head_dim;  // 256
  constexpr int kv_dim = num_kv_heads * head_dim;  // 64
  constexpr int inter = 128;
  constexpr int vocab = 64;

  ModelWeights model;
  auto& cfg = model.config;
  cfg.hidden_size = hidden;
  cfg.intermediate_size = inter;
  cfg.head_dim = head_dim;
  cfg.num_heads = num_heads;
  cfg.num_kv_heads = num_kv_heads;
  cfg.vocab_size = vocab;
  cfg.num_layers = 1;
  cfg.rms_norm_eps = 1e-5f;
  cfg.rope_freq_base = 10000.0f;

  std::mt19937 rng(12345);
  auto make_mat = [&](int rows, int cols, std::vector<float>& storage) -> TensorView {
    storage.resize(static_cast<size_t>(rows) * cols);
    for (float& v : storage) v = (static_cast<int>(rng() % 201) - 100) * 0.002f;
    return {reinterpret_cast<const uint8_t*>(storage.data()), static_cast<uint64_t>(cols),
            static_cast<uint64_t>(rows), GgmlType::F32, static_cast<size_t>(cols) * sizeof(float)};
  };

  std::vector<float> emb_buf, q_buf, k_buf, v_buf, o_buf, g_buf, u_buf, d_buf;
  std::vector<float> norm_h(hidden, 1.0f);
  const TensorView norm_view{reinterpret_cast<const uint8_t*>(norm_h.data()), hidden, 1,
                             GgmlType::F32, hidden * sizeof(float)};
  model.token_embd = make_mat(vocab, hidden, emb_buf);
  model.output_norm = norm_view;
  model.layers.resize(1);
  auto& lw = model.layers[0];
  lw.attn_norm = lw.ffn_norm = norm_view;
  lw.attn_q = make_mat(hidden, hidden, q_buf);
  lw.attn_k = make_mat(kv_dim, hidden, k_buf);
  lw.attn_v = make_mat(kv_dim, hidden, v_buf);
  lw.attn_output = make_mat(hidden, hidden, o_buf);
  lw.ffn_gate = make_mat(inter, hidden, g_buf);
  lw.ffn_up = make_mat(inter, hidden, u_buf);
  lw.ffn_down = make_mat(hidden, inter, d_buf);

  auto run_with_threads = [&](size_t worker_threads) {
    hwy::ThreadPool pool(worker_threads);
    Scratchpad sp;
    constexpr int max_seq = 320;
    sp.Init(cfg, max_seq, pool.NumWorkers(), 1);
    KvCache kv;
    kv.Init(cfg, max_seq);

    // Prefill 270 tokens across two batches (triggers balanced GQA4 prefill attention).
    std::vector<BatchToken> items;
    for (int start = 0; start < 270; start += 135) {
      items.clear();
      for (int p = start; p < start + 135; ++p) {
        items.push_back({p % vocab, p, &kv, -1});
      }
      ForwardBatch(model, sp, pool, items.data(), static_cast<int>(items.size()));
    }

    // Single-token decode at pos=270 (seq_len=271 >= 256):
    // worker_threads=0 -> 1 thread (splits=1), worker_threads=3 -> 4 threads (Split-K splits=2).
    BatchToken dec{17, 270, &kv, 0};
    ForwardBatch(model, sp, pool, &dec, 1);
    return std::vector<float>(sp.xb.get(), sp.xb.get() + hidden);
  };

  const auto out_1t = run_with_threads(0);
  const auto out_4t = run_with_threads(3);
  const float diff = MaxAbsDiff(out_1t.data(), out_4t.data(), out_1t.size());
  if (diff > 1e-4f) {
    std::fprintf(stderr, "ForwardToken Split-K mismatch (1T vs 4T): max_err=%g\n", diff);
    return false;
  }
  return true;
}

}  // namespace

int main() {
  for (auto target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    std::printf("Testing attention kernels on %s\n", hwy::TargetName(target));
    if (!TestAttentionKernelsForTarget(128, 1.0f, 42)) return 1;
    if (!TestAttentionKernelsForTarget(128, 6.0f, 1337)) return 2;
    if (!TestAttentionKernelsForTarget(67, 2.0f, 99)) return 3;
  }
  hwy::SetSupportedTargetsForTest(0);

  if (!TestForwardSplitKAndPrefillBalance()) return 4;
  std::printf("All attention tests passed.\n");
  return 0;
}
