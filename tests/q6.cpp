#include "kernels/kernels.h"
#include "hwy/highway.h"

#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace hymt;

bool CheckBatch(int batch) {
  // Include odd rows > 32 (exercises 16-row tiles, 4-row/2-row/1-row paths) and padded output stride.
  constexpr int rows = 37, stride = rows + 3, blocks = 4, cols = blocks * kQkK;
  std::mt19937 rng(42 + batch);
  std::vector<BlockQ6K> w(rows * blocks);
  std::vector<BlockQ8K> x(batch * blocks);
  // Binary scales keep scalar reference and SIMD accumulation orders exact.
  for (auto& b : w) {
    b.d = (rng() & 1) ? 0x3800 : 0x3c00;  // 0.5 or 1.0
    for (auto& q : b.ql) q = static_cast<uint8_t>(rng());
    for (auto& q : b.qh) q = static_cast<uint8_t>(rng());
    for (auto& sc : b.scales) sc = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
  }
  for (auto& b : x) {
    b.d = (rng() & 1) ? 0.25f : 0.5f;
    for (auto& bs : b.bsums) bs = 0;
    for (int i = 0; i < kQkK; ++i) {
      b.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      b.bsums[i / 16] += b.qs[i];
    }
  }

  const auto* weights = reinterpret_cast<const uint8_t*>(w.data());
  constexpr size_t row_bytes = blocks * sizeof(BlockQ6K);
  std::vector<float> out(batch * stride, -1.0f);
  kernels::MatMulBatchQ6K(weights, row_bytes, rows, reinterpret_cast<const uint8_t*>(x.data()),
                          blocks * sizeof(BlockQ8K), batch, cols, out.data(), stride);

  // Check MatVecRowsQ6K and MatMulBatchQ6K against scalar reference on sampled tokens (all if <= 16,
  // plus boundary/tail tokens for large batches so test stays fast across all SIMD targets).
  for (int t = 0; t < batch; ++t) {
    if (batch > 16 && t >= 5 && t < batch - 5 && (t % 31) != 0) continue;
    BlockQ8K token[blocks];
    for (int b = 0; b < blocks; ++b) token[b] = x[b * batch + t];
    float vec[rows];
    kernels::MatVecRowsQ6K(weights, row_bytes, rows, token, cols, vec);
    for (int r = 0; r < rows; ++r) {
      float ref = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const auto& wb = w[r * blocks + b];
        int32_t sum = 0;
        for (int i = 0; i < kQkK; ++i) {
          const int lo = (wb.ql[i / 128 * 64 + i % 64] >> (4 * (i / 64 % 2))) & 15;
          const int hi = (wb.qh[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3;
          sum += (lo + 16 * hi - 32) * wb.scales[i / 16] * token[b].qs[i];
        }
        ref += static_cast<float>(sum) * token[b].d * (wb.d == 0x3800 ? 0.5f : 1.0f);
      }
      if (vec[r] != ref || out[t * stride + r] != ref) {
        std::fprintf(stderr, "Q6_K batch=%d token=%d row=%d ref=%g vec=%g batch_out=%g\n",
                     batch, t, r, ref, vec[r], out[t * stride + r]);
        return false;
      }
    }
    for (int r = rows; r < stride; ++r) {
      if (out[t * stride + r] != -1.0f) return false;
    }
  }
  return true;
}

bool CheckMatVec17() {
  // Match the tied Q6_K output projection, including a final unpaired row.
  constexpr int rows = 17, blocks = 8;
  BlockQ6K weights[rows][blocks];
  BlockQ8K x[blocks] = {};
  std::mt19937 rng(42);
  for (auto& block : x) {
    block.d = 0.25f;
    for (int i = 0; i < kQkK; ++i) {
      block.qs[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      block.bsums[i / 16] += block.qs[i];
    }
  }
  for (auto& row : weights) {
    for (auto& w : row) {
      w.d = (rng() & 1) ? 0x3800 : 0x3c00;
      for (auto& q : w.ql) q = static_cast<uint8_t>(rng());
      for (auto& q : w.qh) q = static_cast<uint8_t>(rng());
      for (auto& sc : w.scales) sc = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
    }
  }

  float out[rows];
  kernels::MatVecRowsQ6K(reinterpret_cast<const uint8_t*>(weights), sizeof(weights[0]),
                         rows, x, blocks * kQkK, out);
  for (int r = 0; r < rows; ++r) {
    float ref = 0;
    for (int b = 0; b < blocks; ++b) {
      const auto& w = weights[r][b];
      int sum = 0;
      for (int i = 0; i < kQkK; ++i) {
        const int lo = (w.ql[i / 128 * 64 + i % 64] >> (4 * (i / 64 % 2))) & 15;
        const int hi = (w.qh[i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4))) & 3;
        sum += (lo + 16 * hi - 32) * w.scales[i / 16] * x[b].qs[i];
      }
      ref += sum * x[b].d * (w.d == 0x3800 ? 0.5f : 1.f);
    }
    if (out[r] != ref) {
      std::fprintf(stderr, "row=%d ref=%g output=%g\n", r, ref, out[r]);
      return false;
    }
  }
  return true;
}
}  // namespace

int main() {
  for (auto target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    std::printf("Testing %s\n", hwy::TargetName(target));
    if (!CheckMatVec17()) return 1;
    for (int batch : {1, 2, 3, 4, 7, 33, 64, 67, 130, 256, 260}) {
      if (!CheckBatch(batch)) return 1;
    }
  }
  hwy::SetSupportedTargetsForTest(0);
}
