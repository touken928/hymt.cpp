#include "doctest.h"

#include "hwy/highway.h"
#include "kernels/kernels.h"

#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace hymt;

void CheckBatch(int batch) {
  constexpr int rows = 71, stride = rows + 3, cols = 1024;
  constexpr int blocks = cols / kQk2_0C;
  constexpr int subblocks = cols / kActQ2_0CBlock;
  std::mt19937 rng(42);
  std::vector<BlockQ2_0C> w(rows * blocks);
  std::vector<ActQ2_0C> x(batch * subblocks);
  // Binary scales keep the scalar reference and both accumulation orders exact.
  for (auto& b : w) {
    b.d = (rng() & 1) ? 0x3c00 : 0x3800;
    for (auto& q : b.qs) q = static_cast<uint8_t>(rng());
  }
  for (auto& b : x) {
    b.d = (rng() & 1) ? 0.25f : 0.5f;
    b.sum = 0;
    for (auto* group : {b.qs0, b.qs1, b.qs2, b.qs3}) {
      for (int i = 0; i < 64; ++i) {
        group[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        b.sum += group[i];
      }
    }
  }

  const auto* weights = reinterpret_cast<const uint8_t*>(w.data());
  constexpr size_t row_bytes = blocks * sizeof(BlockQ2_0C);
  std::vector<float> out(batch * stride, -1.0f);
  kernels::MatMulBatchQ2_0C(weights, row_bytes, rows, reinterpret_cast<const uint8_t*>(x.data()),
                            batch, cols, out.data(), stride);

  CAPTURE(batch);
  if (batch == 1 || batch == 4 || batch == 7) {
    constexpr int grouped = rows / 4 * 4;
    std::vector<kernels::Q2Quad> groups((rows + 3) / 4 * blocks);
    const kernels::CoarseQ2 coarse{groups.data(), blocks};
    for (int r = 0; r < rows; ++r) {
      const auto dst = coarse[r];
      for (int b = 0; b < blocks; ++b) {
        const auto& src = w[r * blocks + b];
        dst[b].d = src.d;
        std::memcpy(dst[b].qs, src.qs, sizeof(src.qs));
      }
    }
    // Bucket boundaries may split groups. Include single extra tokens and the final three rows.
    for (int begin : {0, 1, 2, 3, grouped - 1, grouped, rows - 1}) {
      for (int end : {begin + 1, grouped - 1, grouped, rows}) {
        if (end <= begin) continue;
        CAPTURE(begin);
        CAPTURE(end);
        std::vector<float> scores(batch * stride, -1.f);
        kernels::ProjectCoarseQ2(coarse, begin, end, x.data(), batch, scores.data() + begin, stride);
        for (int i = 0; i < batch * stride; ++i) {
          const int r = i % stride;
          REQUIRE(scores[i] == (r >= begin && r < end ? out[i] : -1.f));
        }
      }
    }
  }

  for (int t = 0; t < batch; ++t) {
    ActQ2_0C token[subblocks];
    for (int s = 0; s < subblocks; ++s) token[s] = x[s * batch + t];
    float vec[rows];
    kernels::MatVecRowsQ2_0C(weights, row_bytes, rows, token, cols, vec);
    for (int r = 0; r < rows; ++r) {
      float ref = 0.0f;
      for (int s = 0; s < subblocks; ++s) {
        const auto& b = w[r * blocks + s / 2];
        const auto& a = token[s];
        const int8_t* groups[] = {a.qs0, a.qs1, a.qs2, a.qs3};
        for (int i = 0; i < 64; ++i) {
          const int q = b.qs[(s % 2) * 64 + i];
          for (int j = 0; j < 4; ++j) {
            const int level = 2 * ((q >> (2 * j)) & 3) - 3;
            ref += level * groups[j][i] * a.d * (b.d == 0x3c00 ? 1.f : 0.5f);
          }
        }
      }
      if (vec[r] != ref || out[t * stride + r] != ref) {
        CAPTURE(t);
        CAPTURE(r);
        CHECK(vec[r] == ref);
        CHECK(out[t * stride + r] == ref);
        return;
      }
    }
    for (int r = rows; r < stride; ++r) {
      REQUIRE(out[t * stride + r] == -1.0f);
    }
  }
}

}  // namespace

TEST_CASE("Q2_0C matvec and batched matmul across SIMD targets") {
  for (auto target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    const char* target_name = hwy::TargetName(target);
    CAPTURE(target_name);
    for (int batch : {1, 2, 3, 4, 7, 33, 64, 67, 130, 256, 260}) {
      CheckBatch(batch);
    }
  }
  hwy::SetSupportedTargetsForTest(0);
}
