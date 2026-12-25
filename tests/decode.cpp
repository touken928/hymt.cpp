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

bool CheckPackedQ8K(const float* values, const BlockQ8K& packed) {
  float amax = 0.0f;
  float max_val = 0.0f;
  for (int i = 0; i < kQkK; ++i) {
    const float av = std::fabs(values[i]);
    if (av > amax) {
      amax = av;
      max_val = values[i];
    }
  }
  if (amax == 0.0f) {
    if (packed.d != 0.0f) return false;
    for (int i = 0; i < kQkK; ++i)
      if (packed.qs[i] != 0) return false;
    for (int j = 0; j < kQkK / 16; ++j)
      if (packed.bsums[j] != 0) return false;
    return true;
  }
  const float iscale = -127.0f / max_val;
  if (packed.d != 1.0f / iscale) return false;
  for (int i = 0; i < kQkK; ++i) {
    int32_t q = static_cast<int32_t>(std::lrintf(values[i] * iscale));
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    if (packed.qs[i] != static_cast<int8_t>(q)) return false;
  }
  for (int j = 0; j < kQkK / 16; ++j) {
    int sum = 0;
    for (int l = 0; l < 16; ++l) sum += packed.qs[j * 16 + l];
    if (packed.bsums[j] != static_cast<int16_t>(sum)) return false;
  }
  return true;
}

bool CheckFfn() {
  std::mt19937 rng(88);
  constexpr int n = kActQ2_0CBlock;
  static_assert(kActQ2_0CBlock == kQkK);
  float gate[n] = {}, up[n] = {}, ref[n], gate_copy[n];

  auto test_q8k_edge = [&](const float* vec) {
    BlockQ8K q8k_4{}, q8k_6{};
    kernels::QuantizeInputFor(GgmlType::Q4_K, vec, n, &q8k_4);
    kernels::QuantizeInputFor(GgmlType::Q6_K, vec, n, &q8k_6);
    if (!CheckPackedQ8K(vec, q8k_4) || !CheckPackedQ8K(vec, q8k_6)) return false;
    return q8k_4.d == q8k_6.d && std::equal(q8k_4.qs, q8k_4.qs + n, q8k_6.qs) &&
           std::equal(q8k_4.bsums, q8k_4.bsums + n / 16, q8k_6.bsums);
  };

  // Edge cases for PackQ2Activation & QuantizeRowQ8K:
  // all-zeros, all-positive, all-negative, +amax/-amax ties in both orders.
  for (int mode = 0; mode < 6; ++mode) {
    for (int i = 0; i < n; ++i) {
      if (mode == 0) gate[i] = 0.0f;
      else if (mode == 1) gate[i] = (i + 1) * 0.03f;
      else if (mode == 2) gate[i] = -(i + 1) * 0.03f;
      else if (mode == 3) gate[i] = ((i % 4 == 0) ? 1.0f : -0.5f) * (i + 1) * 0.01f;
      else if (mode == 4) gate[i] = (i == 17) ? 9.5f : ((i == 203) ? -9.5f : (i - 128) * 0.02f);
      else gate[i] = (i == 17) ? -9.5f : ((i == 203) ? 9.5f : (i - 128) * 0.02f);
    }
    ActQ2_0C q2{};
    kernels::QuantizeInputFor(GgmlType::Q2_0C, gate, n, &q2);
    if (!CheckPacked(gate, q2)) return false;
    if (!test_q8k_edge(gate)) return false;
  }

  // Multi-block QuantizeRowQ8K (3 blocks = 768 floats).
  {
    constexpr int kMulti = 3 * kQkK;
    std::vector<float> multi(kMulti);
    for (int i = 0; i < kMulti; ++i) multi[i] = (static_cast<int>(rng() % 2001) - 1000) / 50.f;
    BlockQ8K blocks[3]{};
    kernels::QuantizeInputFor(GgmlType::Q4_K, multi.data(), kMulti, blocks);
    for (int b = 0; b < 3; ++b) {
      if (!CheckPackedQ8K(multi.data() + b * kQkK, blocks[b])) return false;
    }
  }

  // Randomized SwiGLUQ2 & SwiGLUQ8K trials (including trial 0 = all zeros).
  std::fill_n(gate, n, 0.0f);
  std::fill_n(up, n, 0.0f);
  for (int trial = 0; trial < 16; ++trial) {
    if (trial) {
      for (float& x : gate) x = (static_cast<int>(rng() % 2001) - 1000) / 50.f;
      for (float& x : up) x = (static_cast<int>(rng() % 2001) - 1000) / 100.f;
    }
    ActQ2_0C packed_q2{};
    kernels::QuantizeInputFor(GgmlType::Q2_0C, gate, n, &packed_q2);
    if (!CheckPacked(gate, packed_q2)) return false;

    BlockQ8K packed_q8k{};
    kernels::QuantizeInputFor(GgmlType::Q4_K, gate, n, &packed_q8k);
    if (!CheckPackedQ8K(gate, packed_q8k)) return false;

    kernels::SwiGLU(ref, gate, up, n);
    std::copy_n(gate, n, gate_copy);

    kernels::SwiGLUQ2(gate, up, &packed_q2);
    if (!std::equal(ref, ref + n, gate) || !CheckPacked(ref, packed_q2)) return false;

    kernels::SwiGLUQ8K(gate_copy, up, &packed_q8k);
    if (!std::equal(ref, ref + n, gate_copy) || !CheckPackedQ8K(ref, packed_q8k)) return false;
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
