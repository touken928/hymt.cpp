#include "model/lm_head.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "kernels/kernels.h"
#include "model/forward.h"
#include "model/sampler.h"

namespace hymt {
namespace {
constexpr int kTile = 8;

// Fit the four levels {-3,-1,1,3} per block by alternating assignment
// and least-squares scale updates. Never change the tied embedding.
void Pack(const float* x, int valid, BlockQ2_0C& dst) {
  float d = 0;
  for (int i = 0; i < valid; ++i) d += std::abs(x[i]);
  d *= 0.625f / valid;
  for (int pass = 0; pass < 5; ++pass) {
    float xy = 0, yy = 0;
    for (int i = 0; i < valid; ++i) {
      const float a = std::abs(x[i]);
      const float q = a > 2 * d ? 3.f : 1.f;
      xy += a * q;
      yy += q * q;
    }
    d = xy / yy;
  }
  dst.d = Fp32ToFp16(d);
  for (int i = 0; i < kQk2_0C / 4; ++i) {
    int byte = 0;
    for (int j = 0; j < 4; ++j) {
      const float v = x[4 * i + j];
      const int mag = std::abs(v) > 2 * d;
      byte |= (v < 0 ? 1 - mag : 2 + mag) << (2 * j);
    }
    dst.qs[i] = static_cast<uint8_t>(byte);
  }
}

template <size_t K>
void Select(const float* scores, int rows, std::array<int, K>& ids) {
  auto better = [&](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); };
  std::iota(ids.begin(), ids.end(), 0);
  std::make_heap(ids.begin(), ids.end(), better);
  float cutoff = scores[ids.front()];
  for (int i = K; i < rows; ++i) {
    if (scores[i] <= cutoff) continue;
    std::pop_heap(ids.begin(), ids.end(), better);
    ids.back() = i;
    std::push_heap(ids.begin(), ids.end(), better);
    cutoff = scores[ids.front()];
  }
}
}  // namespace

void LmHead::Init(const TensorView& output, hwy::ThreadPool& pool) {
  full_ = output;
  coarse_ = {};
  if (output.type == GgmlType::Q2_0C || output.rows <= kCandidates) return;

  const size_t blocks = (output.cols + kQk2_0C - 1) / kQk2_0C;
  const size_t cols = blocks * kQk2_0C;
  auto scratch = hwy::AllocateAligned<float>(pool.NumWorkers() * cols);
  gathered_ = hwy::AllocateAligned<uint8_t>(pool.NumWorkers() * kTile * output.row_bytes);
  packed_ = hwy::AllocateAligned<BlockQ2_0C>(output.rows * blocks);
  if (!scratch || !gathered_ || !packed_) return;
  pool.Run(0, output.rows, [&](uint64_t r, size_t worker) {
    float* x = scratch.get() + worker * cols;
    std::fill(x + output.cols, x + cols, 0.f);
    kernels::DequantizeRow(output.type, output.RowPtr(r), x, output.cols);
    for (size_t b = 0; b < blocks; ++b) {
      const size_t offset = b * kQk2_0C;
      Pack(x + offset, std::min<size_t>(kQk2_0C, output.cols - offset), packed_[r * blocks + b]);
    }
  });
  coarse_ = {reinterpret_cast<const uint8_t*>(packed_.get()), cols, output.rows, GgmlType::Q2_0C,
             blocks * sizeof(BlockQ2_0C)};
}

void LmHead::Run(hwy::ThreadPool& pool, Scratchpad& sp, const std::vector<const Sampler*>& samplers) {
  const int count = static_cast<int>(samplers.size());
  if (!count) return;
  // Share one full weight pass if any request needs the sampling distribution.
  if (!coarse_.Valid() ||
      std::any_of(samplers.begin(), samplers.end(), [](const Sampler* s) { return !s->IsGreedy(); })) {
    ProjectLogits(full_, sp.xb.get(), sp, pool, count);
    return;
  }

  const float* input = sp.xb.get();
  if (coarse_.cols != full_.cols) {
    for (int t = 0; t < count; ++t) {
      float* dst = sp.x.get() + t * coarse_.cols;
      std::copy_n(input + t * full_.cols, full_.cols, dst);
      std::fill(dst + full_.cols, dst + coarse_.cols, 0.f);
    }
    input = sp.x.get();
  }
  ProjectLogits(coarse_, input, sp, pool, count);
  std::array<int, kCandidates> ids[Scratchpad::kPrefillBatch];
  pool.Run(0, count, [&](uint64_t t, size_t) {
    float* scores = sp.logits.get() + t * full_.rows;
    samplers[t]->Penalize(scores, full_.rows);
    Select(scores, full_.rows, ids[t]);
    // Sample applies the penalty once to the original scores after refinement.
    std::fill_n(scores, full_.rows, -std::numeric_limits<float>::infinity());
    kernels::QuantizeInputFor(full_.type, sp.xb.get() + t * full_.cols, full_.cols,
                              sp.q_buf.get() + t * sp.q_stride);
  });

  // Keep the same multi-row kernels as the full projection (notably Q4_K).
  constexpr int tiles = kCandidates / kTile;
  static_assert(kCandidates % kTile == 0);
  pool.Run(0, count * tiles, [&](uint64_t i, size_t worker) {
    const size_t t = i / tiles;
    const int* rows = ids[t].data() + (i % tiles) * kTile;
    uint8_t* tile = gathered_.get() + worker * kTile * full_.row_bytes;
    for (int j = 0; j < kTile; ++j)
      std::memcpy(tile + j * full_.row_bytes, full_.RowPtr(rows[j]), full_.row_bytes);
    float exact[kTile];
    kernels::DispatchMatVecRows(full_.type, tile, full_.row_bytes, kTile,
                                sp.q_buf.get() + t * sp.q_stride, full_.cols, exact);
    float* scores = sp.logits.get() + t * full_.rows;
    for (int j = 0; j < kTile; ++j) scores[rows[j]] = exact[j];
  });
}

}  // namespace hymt
