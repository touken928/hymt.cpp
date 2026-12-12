#include "model/lm_head.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>

#include "model/forward.h"
#include "model/sampler.h"

namespace {
using namespace hymt;

// Constant positive rows with increasing scales give a predictable winner
// for either sign of input, including when the last 128 IDs are penalized.
bool Check(GgmlType type, int cols, int batch) {
  constexpr int rows = 259;
  const size_t bytes = cols / BlockSize(type) * TypeSizeBytes(type);
  std::vector<uint8_t> weights(rows * bytes, 1);
  for (int r = 0; r < rows; ++r) {
    const float scale = (r + 1) / 512.f;
    const uint16_t d = Fp32ToFp16(scale);
    for (size_t j = 0; j < bytes; j += TypeSizeBytes(type)) {
      uint8_t* block = weights.data() + r * bytes + j;
      if (type == GgmlType::F32) {
        std::memcpy(block, &scale, sizeof(scale));
      } else if (type == GgmlType::Q6_K) {
        auto* b = reinterpret_cast<BlockQ6K*>(block);
        std::memset(b->qh, 0xaa, sizeof(b->qh));
        b->d = d;
      } else {
        if (type == GgmlType::Q2_0C) std::memset(block, 0xff, sizeof(BlockQ2_0C));
        if (type == GgmlType::Q4_K) std::memset(block + 2, 0, 2);
        std::memcpy(block, &d, sizeof(d));
      }
    }
  }
  const TensorView w{weights.data(), static_cast<size_t>(cols), rows, type, bytes};
  ModelConfig cfg;
  cfg.hidden_size = cols;
  cfg.vocab_size = rows;
  hwy::ThreadPool pool(1);
  Scratchpad sp;
  sp.Init(cfg, 16, pool.NumWorkers(), batch);
  LmHead head;
  head.Init(w, pool);
  std::vector<int32_t> history(128);
  std::iota(history.begin(), history.end(), rows - 128);
  GenerateOptions opts;
  opts.repetition_penalty = 4.f;
  Sampler sampler(history, opts);
  std::vector<const Sampler*> req(batch, &sampler);
  for (int t = 0; t < batch; ++t) std::fill_n(sp.xb.get() + t * cols, cols, t % 2 ? -1.f : 1.f);

  ProjectLogits(w, sp.xb.get(), sp, pool, batch);
  std::vector<float> ref(sp.logits.get(), sp.logits.get() + batch * rows);
  head.Run(pool, sp, req);
  for (int t = 0; t < batch; ++t) {
    float* scores = sp.logits.get() + t * rows;
    int selected = 0;
    for (int r = 0; r < rows; ++r) {
      if (scores[r] == -std::numeric_limits<float>::infinity()) continue;
      if (scores[r] != ref[t * rows + r]) return false;
      ++selected;
    }
    if (selected != (type == GgmlType::Q2_0C ? rows : 128)) return false;
    if (sampler.Sample(scores, rows) != (t % 2 ? 0 : rows - 129)) return false;
  }
  opts.temperature = 0.8f;
  Sampler stochastic(history, opts);
  req.back() = &stochastic;
  head.Run(pool, sp, req);
  return std::equal(ref.begin(), ref.end(), sp.logits.get());
}
}  // namespace

int main() {
  for (auto type :
       {GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Q2_0C}) {
    if (!Check(type, 512, 1) || !Check(type, type == GgmlType::Q2_0C ? 1024 : 768, 5)) {
      std::fprintf(stderr, "LM head failed for %s\n", GgmlTypeName(type));
      return 1;
    }
  }
}
