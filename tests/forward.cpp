#include "doctest.h"

#include "model/forward.h"

#include <random>
#include <vector>

namespace {
using namespace hymt;

// Compare sparse output selection against a full forward pass on the same
// two independent sequences. Check the next chunk also sees the same KV.
void CheckSparseOutputSelection(int batch, int outputs) {
  constexpr int dim = 128;
  ModelWeights model;
  auto& cfg = model.config;
  cfg.hidden_size = cfg.intermediate_size = cfg.head_dim = cfg.vocab_size = dim;
  cfg.num_heads = cfg.num_kv_heads = 1;
  cfg.num_layers = 2;
  std::vector<float> matrix(dim * dim), norm(dim, 1.f);
  std::mt19937 rng(42);
  for (auto& v : matrix) v = (static_cast<int>(rng() % 201) - 100) * 0.001f;
  const TensorView w{reinterpret_cast<const uint8_t*>(matrix.data()), dim, dim, GgmlType::F32,
                     dim * sizeof(float)};
  const TensorView n{reinterpret_cast<const uint8_t*>(norm.data()), dim, 1, GgmlType::F32,
                     dim * sizeof(float)};
  model.token_embd = w;
  model.output_norm = n;
  model.layers.resize(cfg.num_layers);
  for (auto& layer : model.layers) {
    layer.attn_norm = layer.ffn_norm = n;
    layer.attn_q = layer.attn_k = layer.attn_v = layer.attn_output = w;
    layer.ffn_gate = layer.ffn_up = layer.ffn_down = w;
  }

  hwy::ThreadPool pool(2);
  Scratchpad sp;
  REQUIRE(sp.Init(cfg, 32, pool.NumWorkers()));
  auto run = [&](bool full) {
    KvCache kv[2];
    for (auto& cache : kv) {
      cache.Init(cfg, 32);
      REQUIRE(cache.Reserve(32));
    }
    std::vector<BatchToken> items;
    for (int t = 0; t < batch; ++t) {
      const int slot = batch - t - 1;
      items.push_back({t, t / 2, &kv[t % 2], full || slot < outputs ? slot : -1});
    }
    ForwardBatch(model, sp, pool, items.data(), batch);
    std::vector<float> result(sp.xb.get(), sp.xb.get() + outputs * dim);
    const BatchToken next[] = {{21, kv[0].current_len(), &kv[0], 0},
                               {22, kv[1].current_len(), &kv[1], 1}};
    ForwardBatch(model, sp, pool, next, 2);
    result.insert(result.end(), sp.xb.get(), sp.xb.get() + 2 * dim);
    return result;
  };

  CAPTURE(batch);
  CAPTURE(outputs);
  REQUIRE(run(false) == run(true));
}

}  // namespace

TEST_CASE("ForwardBatch sparse output selection matches full pass") {
  for (int batch : {1, 2, 3, 4, 5, 13}) {
    for (int outputs = 0; outputs <= batch; ++outputs) {
      CheckSparseOutputSelection(batch, outputs);
    }
  }
}
