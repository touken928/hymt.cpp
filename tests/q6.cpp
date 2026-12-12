#include "kernels/kernels.h"
#include "hwy/highway.h"

#include <cstdio>
#include <random>

namespace {
using namespace hymt;

bool Check() {
  // Match the tied Q6_K output projection, including a final unpaired row.
  constexpr int rows = 17, blocks = 8;
  BlockQ6K weights[rows][blocks];
  BlockQ8K x[blocks] = {};
  std::mt19937 rng(42);
  for (auto& block : x) {
    block.d = 0.25f;
    for (int i = 0; i < kQkK; ++i) {
      block.qs[i] = static_cast<int>(rng() % 255) - 127;
      block.bsums[i / 16] += block.qs[i];
    }
  }
  for (auto& row : weights) {
    for (auto& w : row) {
      w.d = (rng() & 1) ? 0x3800 : 0x3c00;
      for (auto& q : w.ql) q = static_cast<uint8_t>(rng());
      for (auto& q : w.qh) q = static_cast<uint8_t>(rng());
      for (auto& sc : w.scales) sc = static_cast<int>(rng() % 256) - 128;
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
    if (!Check()) return 1;
  }
  hwy::SetSupportedTargetsForTest(0);
}
