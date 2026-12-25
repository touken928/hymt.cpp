#include "doctest.h"

#include "hwy/highway.h"
#include "kernels/kernels.h"

#include <random>
#include <vector>

namespace {
using namespace hymt;

void CheckBatch(int batch) {
  constexpr int rows = 37, stride = rows + 3, blocks = 16, cols = blocks * kQk8_0;
  std::mt19937 rng(200 + batch);
  std::vector<BlockQ8_0> w(rows * blocks);
  std::vector<ActQ8_0> x(batch * blocks);
  // Binary scales keep scalar reference and SIMD accumulation orders exact.
  for (auto& b : w) {
    b.d = (rng() & 1) ? 0x3800 : 0x3c00;  // 0.5 or 1.0
    for (auto& q : b.qs) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  }
  for (auto& b : x) {
    b.d = (rng() & 1) ? 0.25f : 0.5f;
    for (auto& q : b.qs) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
  }

  const auto* weights = reinterpret_cast<const uint8_t*>(w.data());
  constexpr size_t row_bytes = blocks * sizeof(BlockQ8_0);
  std::vector<float> out(batch * stride, -1.0f);
  kernels::MatMulBatchQ8_0(weights, row_bytes, rows, reinterpret_cast<const uint8_t*>(x.data()),
                           blocks * sizeof(ActQ8_0), batch, cols, out.data(), stride);

  CAPTURE(batch);
  for (int t = 0; t < batch; ++t) {
    if (batch > 16 && t >= 5 && t < batch - 5 && (t % 31) != 0) continue;
    ActQ8_0 token[blocks];
    for (int b = 0; b < blocks; ++b) token[b] = x[b * batch + t];
    float vec[rows];
    kernels::MatVecRowsQ8_0(weights, row_bytes, rows, token, cols, vec);
    for (int r = 0; r < rows; ++r) {
      float ref = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const auto& wb = w[r * blocks + b];
        int32_t isum = 0;
        for (int i = 0; i < kQk8_0; ++i) {
          isum += static_cast<int32_t>(wb.qs[i]) * static_cast<int32_t>(token[b].qs[i]);
        }
        ref += (wb.d == 0x3800 ? 0.5f : 1.0f) * token[b].d * static_cast<float>(isum);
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

TEST_CASE("Q8_0 matvec and batched matmul across SIMD targets") {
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
