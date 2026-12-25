#include "kernels/kernels.h"
#include "hwy/highway.h"

#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace hymt;

bool CheckBatch(int batch) {
  constexpr int rows = 37, stride = rows + 3, blocks = 4, cols = blocks * kQkK;
  std::mt19937 rng(100 + batch);
  std::vector<BlockQ4K> w(rows * blocks);
  std::vector<BlockQ8K> x(batch * blocks);
  // Binary scales keep scalar reference and SIMD accumulation orders exact.
  for (auto& b : w) {
    b.d = (rng() & 1) ? 0x3800 : 0x3c00;     // 0.5 or 1.0
    b.dmin = (rng() & 1) ? 0x3400 : 0x3800;  // 0.25 or 0.5
    for (auto& sc : b.scales) sc = static_cast<uint8_t>(rng());
    for (auto& q : b.qs) q = static_cast<uint8_t>(rng());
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
  constexpr size_t row_bytes = blocks * sizeof(BlockQ4K);
  std::vector<float> out(batch * stride, -1.0f);
  kernels::MatMulBatchQ4K(weights, row_bytes, rows, reinterpret_cast<const uint8_t*>(x.data()),
                          blocks * sizeof(BlockQ8K), batch, cols, out.data(), stride);

  for (int t = 0; t < batch; ++t) {
    if (batch > 16 && t >= 5 && t < batch - 5 && (t % 31) != 0) continue;
    BlockQ8K token[blocks];
    for (int b = 0; b < blocks; ++b) token[b] = x[b * batch + t];
    float vec[rows];
    kernels::MatVecRowsQ4K(weights, row_bytes, rows, token, cols, vec);
    for (int r = 0; r < rows; ++r) {
      float ref = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const auto& wb = w[r * blocks + b];
        const float dx = (wb.d == 0x3800 ? 0.5f : 1.0f);
        const float dmin = (wb.dmin == 0x3400 ? 0.25f : 0.5f);
        int32_t sum_val = 0, sum_min = 0;
        for (int j = 0; j < 4; ++j) {
          uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
          GetScaleMinK4(2 * j + 0, wb.scales, sc1, m1);
          GetScaleMinK4(2 * j + 1, wb.scales, sc2, m2);
          sum_min += static_cast<int32_t>(m1) * (token[b].bsums[4 * j + 0] + token[b].bsums[4 * j + 1]) +
                     static_cast<int32_t>(m2) * (token[b].bsums[4 * j + 2] + token[b].bsums[4 * j + 3]);
          int32_t s1 = 0, s2 = 0;
          for (int l = 0; l < 32; ++l) {
            const uint8_t q = wb.qs[j * 32 + l];
            s1 += static_cast<int32_t>(q & 0x0F) * static_cast<int32_t>(token[b].qs[j * 64 + l]);
            s2 += static_cast<int32_t>(q >> 4) * static_cast<int32_t>(token[b].qs[j * 64 + 32 + l]);
          }
          sum_val += static_cast<int32_t>(sc1) * s1 + static_cast<int32_t>(sc2) * s2;
        }
        ref += token[b].d * (dx * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min));
      }
      if (vec[r] != ref || out[t * stride + r] != ref) {
        std::fprintf(stderr, "Q4_K batch=%d token=%d row=%d ref=%g vec=%g batch_out=%g\n",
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
}  // namespace

int main() {
  for (auto target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    std::printf("Testing %s\n", hwy::TargetName(target));
    for (int batch : {1, 2, 3, 4, 7, 33, 64, 67, 130, 256, 260}) {
      if (!CheckBatch(batch)) return 1;
    }
  }
  hwy::SetSupportedTargetsForTest(0);
}
