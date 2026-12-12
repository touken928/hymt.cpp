#include "kernels/kernels.h"
#include "hwy/highway.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {
using namespace hymt;

bool CheckArgMax() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::mt19937 rng(42);
  for (int n : {1, 31, 256, 1023, 1024, 1025, 4096, 120818}) {
    std::vector<float> logits(n);
    for (float& x : logits) x = static_cast<float>(rng() % 5000) - 3000;
    auto check = [&]() {
      int best = 0;
      for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
      return kernels::ArgMax(logits.data(), n) == best;
    };
    if (!check()) return false;
    logits.back() = std::numeric_limits<float>::infinity();
    if (!check()) return false;
    logits[n / 3] = logits.back();
    logits[n / 2] = nan;
    if (!check()) return false;
    logits[0] = nan;
    if (!check()) return false;
    std::fill(logits.begin(), logits.end(), -1.f);
    if (!check()) return false;
  }
  return true;
}

bool CheckPacked(const float* values, const ActQ2_0C& packed) {
  float max_abs = 0;
  for (int i = 0; i < kActQ2_0CBlock; ++i) max_abs = std::max(max_abs, std::fabs(values[i]));
  if (packed.d != max_abs / 127.f) return false;
  const float inv = packed.d == 0 ? 0 : 1.f / packed.d;
  const int8_t* planes[] = {packed.qs0, packed.qs1, packed.qs2, packed.qs3};
  int sum = 0;
  for (int i = 0; i < kActQ2_0CBlock; ++i) {
    const int q = static_cast<int>(std::lrintf(values[i] * inv));
    if (planes[i % 4][i / 4] != q) return false;
    sum += q;
  }
  return packed.sum == sum;
}

bool CheckFfn() {
  std::mt19937 rng(88);
  constexpr int n = kActQ2_0CBlock;
  float gate[n] = {}, up[n] = {}, ref[n];
  for (int trial = 0; trial < 16; ++trial) {
    if (trial) {
      for (float& x : gate) x = (static_cast<int>(rng() % 2001) - 1000) / 50.f;
      for (float& x : up) x = (static_cast<int>(rng() % 2001) - 1000) / 100.f;
    }
    ActQ2_0C packed;
    kernels::QuantizeInputFor(GgmlType::Q2_0C, gate, n, &packed);
    if (!CheckPacked(gate, packed)) return false;
    kernels::SwiGLU(ref, gate, up, n);
    kernels::SwiGLUQ2(gate, up, &packed);
    if (!std::equal(ref, ref + n, gate) || !CheckPacked(ref, packed)) return false;
  }
  return true;
}
}  // namespace

int main() {
  for (auto target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    std::printf("Testing %s\n", hwy::TargetName(target));
    if (!CheckArgMax()) return 1;
    if (!CheckFfn()) return 2;
  }
  hwy::SetSupportedTargetsForTest(0);
}
