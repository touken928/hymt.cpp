#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/elementwise.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/contrib/algo/find-inl.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#include "kernels/common/simd_helpers-inl.h"

const char* TargetNameImpl() {
  return hwy::TargetName(HWY_TARGET);
}

// Keep the scalar strict-greater tie rule, including a NaN at index zero.
// Only revisit the winning block to locate the first matching token.
int ArgMaxImpl(const float* x, int n) {
  if (n <= 1 || std::isnan(x[0])) return 0;
  const hn::ScalableTag<float> d;
  const int lanes = static_cast<int>(hn::Lanes(d));
  const int block = 256 * lanes;
  float best = x[0];
  int start = 0;
  int i = 0;
  for (; i <= n - block; i += block) {
    auto m0 = hn::Set(d, best), m1 = m0, m2 = m0, m3 = m0;
    for (int j = i; j < i + block; j += 4 * lanes) {
      m0 = hn::MaxNumber(m0, hn::LoadU(d, x + j));
      m1 = hn::MaxNumber(m1, hn::LoadU(d, x + j + lanes));
      m2 = hn::MaxNumber(m2, hn::LoadU(d, x + j + 2 * lanes));
      m3 = hn::MaxNumber(m3, hn::LoadU(d, x + j + 3 * lanes));
    }
    const float value = hn::ReduceMax(d, hn::Max(hn::Max(m0, m1), hn::Max(m2, m3)));
    if (value > best) {
      best = value;
      start = i;
    }
  }
  int idx = 0;
  for (; i < n; ++i) {
    if (x[i] > best) {
      best = x[i];
      idx = i;
    }
  }
  if (idx != 0 || best == x[0]) return idx;
  return start + static_cast<int>(hn::Find(d, best, x + start, block));
}

void RmsNormImpl(float* out, const float* x, const float* weight, int n, float eps) {
  const hn::ScalableTag<float> d;
  const size_t N = hn::Lanes(d);
  auto vsum = hn::Zero(d);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vx = hn::LoadU(d, x + i);
    vsum = hn::MulAdd(vx, vx, vsum);
  }
  float ss = hn::ReduceSum(d, vsum);
  for (; i < n; ++i) {
    ss += x[i] * x[i];
  }
  const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  const auto vscale = hn::Set(d, inv_rms);
  i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vx = hn::LoadU(d, x + i);
    const auto vw = hn::LoadU(d, weight + i);
    hn::StoreU(hn::Mul(hn::Mul(vx, vscale), vw), d, out + i);
  }
  for (; i < n; ++i) {
    out[i] = x[i] * inv_rms * weight[i];
  }
}

#include "kernels/common/pack_q2-inl.h"
#include "kernels/common/pack_q8k-inl.h"

enum class SwiGLUQuantMode { kNone, kQ2, kQ8K };

template <SwiGLUQuantMode kMode, class DstT = void>
HWY_INLINE void RunSwiGLU(float* out, const float* gate, const float* up, int n, DstT* dst) {
  const hn::ScalableTag<float> d;
  auto vmin = hn::Zero(d);
  auto vmax = hn::Zero(d);
  const size_t N = hn::Lanes(d);
  const auto vone = hn::Set(d, 1.0f);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vg = hn::LoadU(d, gate + i);
    const auto vu = hn::LoadU(d, up + i);
    // silu(g) = g / (1 + exp(-g))
    const auto vneg_g = hn::Neg(vg);
    const auto vexp = hn::Exp(d, vneg_g);
    const auto vsilu = hn::Div(vg, hn::Add(vone, vexp));
    const auto value = hn::Mul(vsilu, vu);
    hn::StoreU(value, d, out + i);
    if constexpr (kMode == SwiGLUQuantMode::kQ2) {
      vmax = hn::Max(vmax, hn::Abs(value));
    } else if constexpr (kMode == SwiGLUQuantMode::kQ8K) {
      vmin = hn::Min(vmin, value);
      vmax = hn::Max(vmax, value);
    }
  }
  float min_s = 0.0f;
  float max_s = 0.0f;
  if constexpr (kMode == SwiGLUQuantMode::kQ2) {
    max_s = hn::ReduceMax(d, vmax);
  } else if constexpr (kMode == SwiGLUQuantMode::kQ8K) {
    min_s = hn::ReduceMin(d, vmin);
    max_s = hn::ReduceMax(d, vmax);
  }
  for (; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    if constexpr (kMode == SwiGLUQuantMode::kQ2) {
      max_s = std::fmax(max_s, std::fabs(out[i]));
    } else if constexpr (kMode == SwiGLUQuantMode::kQ8K) {
      if (out[i] < min_s) min_s = out[i];
      if (out[i] > max_s) max_s = out[i];
    }
  }
  if constexpr (kMode == SwiGLUQuantMode::kQ2) {
    PackQ2Activation(out, max_s, *dst);
  } else if constexpr (kMode == SwiGLUQuantMode::kQ8K) {
    PackQ8KActivation(out, min_s, max_s, *dst);
  }
}

void SwiGLUImpl(float* out, const float* gate, const float* up, int n) {
  RunSwiGLU<SwiGLUQuantMode::kNone>(out, gate, up, n, static_cast<void*>(nullptr));
}

void SwiGLUQ2Impl(float* gate, const float* up, ActQ2_0C* dst) {
  RunSwiGLU<SwiGLUQuantMode::kQ2>(gate, gate, up, kActQ2_0CBlock, dst);
}

void SwiGLUQ8KImpl(float* gate, const float* up, BlockQ8K* dst) {
  RunSwiGLU<SwiGLUQuantMode::kQ8K>(gate, gate, up, kQkK, dst);
}

int SwiGLUVectorLanesImpl() {
  return static_cast<int>(hn::Lanes(hn::ScalableTag<float>()));
}

void VecAddImpl(float* dst, const float* src, int n) {
  const hn::ScalableTag<float> d;
  const size_t N = hn::Lanes(d);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    hn::StoreU(hn::Add(hn::LoadU(d, dst + i), hn::LoadU(d, src + i)), d, dst + i);
  }
  for (; i < n; ++i) {
    dst[i] += src[i];
  }
}

float DotF32Impl(const float* a, const float* b, int n) {
  const hn::ScalableTag<float> d;
  const size_t N = hn::Lanes(d);
  auto vsum0 = hn::Zero(d);
  auto vsum1 = hn::Zero(d);
  int i = 0;
  const int step2 = static_cast<int>(N * 2);
  for (; i + step2 <= n; i += step2) {
    vsum0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), vsum0);
    vsum1 = hn::MulAdd(hn::LoadU(d, a + i + N), hn::LoadU(d, b + i + N), vsum1);
  }
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    vsum0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), vsum0);
  }
  float sum = hn::ReduceSum(d, hn::Add(vsum0, vsum1));
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

float DotF32F16Impl(const float* a, const uint16_t* b, int n) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<hwy::float16_t, decltype(df)> dh;
  const size_t N = hn::Lanes(df);
  auto vsum = hn::Zero(df);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto va = hn::LoadU(df, a + i);
    const auto vb16 = hn::LoadU(dh, reinterpret_cast<const hwy::float16_t*>(b + i));
    const auto vb = hn::PromoteTo(df, vb16);
    vsum = hn::MulAdd(va, vb, vsum);
  }
  float sum = hn::ReduceSum(df, vsum);
  for (; i < n; ++i) {
    sum += a[i] * Fp16ToFp32(b[i]);
  }
  return sum;
}

void ApplyRopeNeoxPrecomputedImpl(float* vec, const float* cos_tbl, const float* sin_tbl, int head_dim) {
  const int half = head_dim / 2;
  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  int i = 0;
  for (; i + static_cast<int>(N) <= half; i += static_cast<int>(N)) {
    const auto x0 = hn::LoadU(df, vec + i);
    const auto x1 = hn::LoadU(df, vec + i + half);
    const auto vc = hn::LoadU(df, cos_tbl + i);
    const auto vs = hn::LoadU(df, sin_tbl + i);
    hn::StoreU(hn::NegMulAdd(x1, vs, hn::Mul(x0, vc)), df, vec + i);
    hn::StoreU(hn::MulAdd(x0, vs, hn::Mul(x1, vc)), df, vec + i + half);
  }
  for (; i < half; ++i) {
    const float c = cos_tbl[i];
    const float s = sin_tbl[i];
    const float x0 = vec[i];
    const float x1 = vec[i + half];
    vec[i] = x0 * c - x1 * s;
    vec[i + half] = x0 * s + x1 * c;
  }
}

float QuantizeF32ToQ8Impl(int8_t* dst, const float* src, int n) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  const size_t un = static_cast<size_t>(n);

  auto vmax = hn::Zero(df);
  size_t i = 0;
  for (; i + N <= un; i += N) {
    vmax = hn::Max(vmax, hn::Abs(hn::LoadU(df, src + i)));
  }
  float max_abs = hn::ReduceMax(df, vmax);
  for (; i < un; ++i) {
    const float a = std::fabs(src[i]);
    if (a > max_abs) max_abs = a;
  }

  const float scale = max_abs / 127.0f;
  const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  const auto vinv = hn::Set(df, inv_scale);
  i = 0;
  for (; i + N <= un; i += N) {
    const auto q32 = hn::NearestInt(hn::Mul(hn::LoadU(df, src + i), vinv));
    hn::StoreU(hn::DemoteTo(di8, q32), di8, dst + i);
  }
  for (; i < un; ++i) {
    int v = static_cast<int>(std::lrintf(src[i] * inv_scale));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    dst[i] = static_cast<int8_t>(v);
  }
  return scale;
}

// Signed int8 x int8 -> int32 dot product:
// - ARM / SVE: native single-instruction sdot (SumOfMulQuadAccumulate)
// - x86: widening int16 -> int32 (ReorderWidenMulAccumulate / vpmaddwd)
HWY_INLINE int32_t DotI8I8(const int8_t* a, const int8_t* b, int n) {
  const size_t un = static_cast<size_t>(n);
#if HWY_TARGET != HWY_SCALAR
#if !HWY_ARCH_X86
  const hn::ScalableTag<int32_t> d32;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(di8);
  auto acc0 = hn::Zero(d32);
  auto acc1 = hn::Zero(d32);
  size_t i = 0;
  for (; i + N8 * 2 <= un; i += N8 * 2) {
    acc0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, a + i), hn::LoadU(di8, b + i), acc0);
    acc1 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, a + i + N8),
                                      hn::LoadU(di8, b + i + N8), acc1);
  }
  for (; i + N8 <= un; i += N8) {
    acc0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, a + i), hn::LoadU(di8, b + i), acc0);
  }
  int32_t sum = hn::ReduceSum(d32, hn::Add(acc0, acc1));
#else
  const hn::ScalableTag<int32_t> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);
  auto acc0 = hn::Zero(d32);
  auto acc1 = hn::Zero(d32);
  size_t i = 0;
  for (; i + N16 <= un; i += N16) {
    const auto va = hn::PromoteTo(d16, hn::LoadU(di8, a + i));
    const auto vb = hn::PromoteTo(d16, hn::LoadU(di8, b + i));
    acc0 = hn::ReorderWidenMulAccumulate(d32, va, vb, acc0, acc1);
  }
  int32_t sum = hn::ReduceSum(d32, hn::Add(acc0, acc1));
#endif
  for (; i < un; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
#else
  int32_t sum = 0;
  for (size_t i = 0; i < un; ++i) {
    sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
  }
  return sum;
#endif
}

// 4-way horizontal sum of 4 int32 vectors -> 4 scalar int32 results.
template <class D32, class V32>
HWY_INLINE void Reduce4I32(D32 d32, V32 s0, V32 s1, V32 s2, V32 s3,
                           int32_t& r0, int32_t& r1, int32_t& r2, int32_t& r3) {
#if HWY_TARGET != HWY_SCALAR
  const hn::FixedTag<int32_t, 4> di4;
  HWY_ALIGN int32_t tmp[4];
  hn::Store(Hsum4I32ToI32x4(d32, s0, s1, s2, s3), di4, tmp);
  r0 = tmp[0]; r1 = tmp[1]; r2 = tmp[2]; r3 = tmp[3];
#else
  r0 = hn::ReduceSum(d32, s0);
  r1 = hn::ReduceSum(d32, s1);
  r2 = hn::ReduceSum(d32, s2);
  r3 = hn::ReduceSum(d32, s3);
#endif
}

// 4-vector simultaneous int8 x int8 dot product: shares one common vector `shared`
// against 4 vectors `v0..v3` (used both for 4 K tokens vs 1 Q, and 4 Q heads vs 1 K).
HWY_INLINE void Dot1x4I8I8(const int8_t* shared,
                           const int8_t* v0, const int8_t* v1, const int8_t* v2, const int8_t* v3,
                           int n, int32_t& r0, int32_t& r1, int32_t& r2, int32_t& r3) {
  const size_t un = static_cast<size_t>(n);
#if HWY_TARGET != HWY_SCALAR
#if !HWY_ARCH_X86
  const hn::ScalableTag<int32_t> d32;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(di8);
  auto s0 = hn::Zero(d32), s1 = hn::Zero(d32), s2 = hn::Zero(d32), s3 = hn::Zero(d32);
  size_t i = 0;
  for (; i + N8 <= un; i += N8) {
    const auto vs = hn::LoadU(di8, shared + i);
    s0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, v0 + i), vs, s0);
    s1 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, v1 + i), vs, s1);
    s2 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, v2 + i), vs, s2);
    s3 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, v3 + i), vs, s3);
  }
  Reduce4I32(d32, s0, s1, s2, s3, r0, r1, r2, r3);
#else
  const hn::ScalableTag<int32_t> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);
  auto s0a = hn::Zero(d32), s0b = hn::Zero(d32);
  auto s1a = hn::Zero(d32), s1b = hn::Zero(d32);
  auto s2a = hn::Zero(d32), s2b = hn::Zero(d32);
  auto s3a = hn::Zero(d32), s3b = hn::Zero(d32);
  size_t i = 0;
  for (; i + N16 <= un; i += N16) {
    const auto vs = hn::PromoteTo(d16, hn::LoadU(di8, shared + i));
    s0a = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, v0 + i)), vs, s0a, s0b);
    s1a = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, v1 + i)), vs, s1a, s1b);
    s2a = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, v2 + i)), vs, s2a, s2b);
    s3a = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, v3 + i)), vs, s3a, s3b);
  }
  Reduce4I32(d32, hn::Add(s0a, s0b), hn::Add(s1a, s1b), hn::Add(s2a, s2b), hn::Add(s3a, s3b),
             r0, r1, r2, r3);
#endif
  for (; i < un; ++i) {
    const int32_t sv = static_cast<int32_t>(shared[i]);
    r0 += static_cast<int32_t>(v0[i]) * sv;
    r1 += static_cast<int32_t>(v1[i]) * sv;
    r2 += static_cast<int32_t>(v2[i]) * sv;
    r3 += static_cast<int32_t>(v3[i]) * sv;
  }
#else
  r0 = r1 = r2 = r3 = 0;
  for (size_t i = 0; i < un; ++i) {
    const int32_t sv = static_cast<int32_t>(shared[i]);
    r0 += static_cast<int32_t>(v0[i]) * sv;
    r1 += static_cast<int32_t>(v1[i]) * sv;
    r2 += static_cast<int32_t>(v2[i]) * sv;
    r3 += static_cast<int32_t>(v3[i]) * sv;
  }
#endif
}

// L1 tile size along sequence dimension for P * V (64 * 128 B = 8 KB V slice fits in L1D).
constexpr int kPvTileT = 64;

HWY_INLINE void ScaleVecInPlace(float* dst, size_t n, float scale) {
  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  const auto vs = hn::Set(df, scale);
  size_t i = 0;
  for (; i + N <= n; i += N) {
    hn::StoreU(hn::Mul(hn::LoadU(df, dst + i), vs), df, dst + i);
  }
  for (; i < n; ++i) dst[i] *= scale;
}

// Computes max logit, sum of exp(x - max), and overwrites x[i] with exp(x[i] - max) * v_scales[i].
HWY_INLINE void SoftmaxExpSumScaleV(float* x, const float* v_scales, int n,
                                    float& out_max, float& out_sum) {
  if (n <= 0) {
    out_max = -std::numeric_limits<float>::infinity();
    out_sum = 0.0f;
    return;
  }
  const hn::ScalableTag<float> d;
  const size_t N = hn::Lanes(d);

  // 1. Find max
  float max_val = x[0];
  int i = 0;
  if (n >= static_cast<int>(N)) {
    auto vmax = hn::LoadU(d, x);
    i = static_cast<int>(N);
    for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
      vmax = hn::Max(vmax, hn::LoadU(d, x + i));
    }
    max_val = hn::ReduceMax(d, vmax);
  }
  for (; i < n; ++i) {
    if (x[i] > max_val) max_val = x[i];
  }

  // 2. Exp(x - max), accumulate sum, and fold v_scales in one pass
  const auto vmax_v = hn::Set(d, max_val);
  auto vsum = hn::Zero(d);
  i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vx = hn::LoadU(d, x + i);
    const auto ve = hn::Exp(d, hn::Sub(vx, vmax_v));
    vsum = hn::Add(vsum, ve);
    hn::StoreU(hn::Mul(ve, hn::LoadU(d, v_scales + i)), d, x + i);
  }
  float sum = hn::ReduceSum(d, vsum);
  for (; i < n; ++i) {
    const float e = std::exp(x[i] - max_val);
    sum += e;
    x[i] = e * v_scales[i];
  }
  out_max = max_val;
  out_sum = sum;
}

void AttentionHeadQ8Impl(const float* q, const int8_t* k_base, const float* k_scales,
                         const int8_t* v_base, const float* v_scales,
                         int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  if (seq_len <= 0) {
    std::memset(out, 0, static_cast<size_t>(head_dim) * sizeof(float));
    return;
  }
  const hn::ScalableTag<float> df;
  const hn::Rebind<int32_t, decltype(df)> di32;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);

  // 1. Quantize Q once to int8; process 4 K tokens per step to reuse Q loads & batch reductions.
  alignas(64) int8_t q_stack[256];
  std::vector<int8_t> q_heap;
  int8_t* q_q8 = q_stack;
  if (head_dim > 256) {
    q_heap.resize(static_cast<size_t>(head_dim));
    q_q8 = q_heap.data();
  }
  const float q_scale = QuantizeF32ToQ8Impl(q_q8, q, head_dim) * scale;

  int s = 0;
  for (; s + 4 <= seq_len; s += 4) {
    const int8_t* k0 = k_base + static_cast<size_t>(s) * head_dim;
    int32_t r0, r1, r2, r3;
    Dot1x4I8I8(q_q8, k0, k0 + head_dim, k0 + 2 * head_dim, k0 + 3 * head_dim,
               head_dim, r0, r1, r2, r3);
    att_buf[s + 0] = static_cast<float>(r0) * (q_scale * k_scales[s + 0]);
    att_buf[s + 1] = static_cast<float>(r1) * (q_scale * k_scales[s + 1]);
    att_buf[s + 2] = static_cast<float>(r2) * (q_scale * k_scales[s + 2]);
    att_buf[s + 3] = static_cast<float>(r3) * (q_scale * k_scales[s + 3]);
  }
  for (; s < seq_len; ++s) {
    const int8_t* ks = k_base + static_cast<size_t>(s) * head_dim;
    att_buf[s] = static_cast<float>(DotI8I8(q_q8, ks, head_dim)) * (q_scale * k_scales[s]);
  }

  // 2. Fused Softmax exp+sum + V-scale folding.
  float max_logit = 0.0f;
  float sum_exp = 0.0f;
  SoftmaxExpSumScaleV(att_buf, v_scales, seq_len, max_logit, sum_exp);

  // 3. L1-tiled register-blocked P * V with full-width int8 loads (16 B on NEON, 32 B on AVX2):
  // V[t0..t1) is brought into L1D once and reused across all `i` chunks of `head_dim`.
  const size_t hd = static_cast<size_t>(head_dim);
  for (int t0 = 0; t0 < seq_len; t0 += kPvTileT) {
    const int t1 = std::min(t0 + kPvTileT, seq_len);
    const bool first_tile = (t0 == 0);
    const int8_t* v_tile = v_base + static_cast<size_t>(t0) * hd;
    size_t i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::Repartition<int16_t, decltype(df)> d16_full;
    const hn::Repartition<int8_t, decltype(df)> d8_full;
    const size_t N8 = hn::Lanes(d8_full);  // 4 * N
    for (; i + N8 <= hd; i += N8) {
      auto y0 = first_tile ? hn::Zero(df) : hn::LoadU(df, out + i);
      auto y1 = first_tile ? hn::Zero(df) : hn::LoadU(df, out + i + N);
      auto y2 = first_tile ? hn::Zero(df) : hn::LoadU(df, out + i + N * 2);
      auto y3 = first_tile ? hn::Zero(df) : hn::LoadU(df, out + i + N * 3);
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        const auto vw = hn::Set(df, att_buf[t]);
        const auto v8 = hn::LoadU(d8_full, vp);
        const auto v16_lo = hn::PromoteLowerTo(d16_full, v8);
        const auto v16_hi = hn::PromoteUpperTo(d16_full, v8);
        y0 = hn::MulAdd(vw, hn::ConvertTo(df, hn::PromoteLowerTo(di32, v16_lo)), y0);
        y1 = hn::MulAdd(vw, hn::ConvertTo(df, hn::PromoteUpperTo(di32, v16_lo)), y1);
        y2 = hn::MulAdd(vw, hn::ConvertTo(df, hn::PromoteLowerTo(di32, v16_hi)), y2);
        y3 = hn::MulAdd(vw, hn::ConvertTo(df, hn::PromoteUpperTo(di32, v16_hi)), y3);
      }
      hn::StoreU(y0, df, out + i);
      hn::StoreU(y1, df, out + i + N);
      hn::StoreU(y2, df, out + i + N * 2);
      hn::StoreU(y3, df, out + i + N * 3);
    }
#endif
    for (; i + N <= hd; i += N) {
      auto y0 = first_tile ? hn::Zero(df) : hn::LoadU(df, out + i);
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        const auto vw = hn::Set(df, att_buf[t]);
        const auto vf = hn::ConvertTo(df, hn::PromoteTo(di32, hn::LoadU(di8, vp)));
        y0 = hn::MulAdd(vw, vf, y0);
      }
      hn::StoreU(y0, df, out + i);
    }
    for (; i < hd; ++i) {
      float r = first_tile ? 0.0f : out[i];
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        r += att_buf[t] * static_cast<float>(*vp);
      }
      out[i] = r;
    }
  }
  ScaleVecInPlace(out, hd, (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f);
}

template <bool kNormalize>
HWY_INLINE void AttentionGqa4Q8Core(const float* q4, const int8_t* k_base, const float* k_scales,
                                    const int8_t* v_base, const float* v_scales,
                                    int seq_len, int head_dim, float scale, float* att_buf4,
                                    float* out4, float* max4_out, float* sum4_out) {
  if (seq_len <= 0) {
    std::memset(out4, 0, static_cast<size_t>(4) * head_dim * sizeof(float));
    if constexpr (!kNormalize) {
      for (int h = 0; h < 4; ++h) {
        max4_out[h] = -std::numeric_limits<float>::infinity();
        sum4_out[h] = 0.0f;
      }
    }
    return;
  }
  const hn::ScalableTag<float> df;
  const hn::Rebind<int32_t, decltype(df)> di32;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  float* a0 = att_buf4 + static_cast<size_t>(0) * seq_len;
  float* a1 = att_buf4 + static_cast<size_t>(1) * seq_len;
  float* a2 = att_buf4 + static_cast<size_t>(2) * seq_len;
  float* a3 = att_buf4 + static_cast<size_t>(3) * seq_len;

  // 1. Quantize all 4 query heads once to int8; share K[s] loads across 4x INT8 dot products.
  alignas(64) int8_t q_stack[4 * 256];
  std::vector<int8_t> q_heap;
  int8_t* q_q8 = q_stack;
  if (head_dim > 256) {
    q_heap.resize(static_cast<size_t>(4) * head_dim);
    q_q8 = q_heap.data();
  }
  int8_t* q0 = q_q8 + 0 * head_dim;
  int8_t* q1 = q_q8 + 1 * head_dim;
  int8_t* q2 = q_q8 + 2 * head_dim;
  int8_t* q3 = q_q8 + 3 * head_dim;
  const float qs0 = QuantizeF32ToQ8Impl(q0, q4 + 0 * head_dim, head_dim) * scale;
  const float qs1 = QuantizeF32ToQ8Impl(q1, q4 + 1 * head_dim, head_dim) * scale;
  const float qs2 = QuantizeF32ToQ8Impl(q2, q4 + 2 * head_dim, head_dim) * scale;
  const float qs3 = QuantizeF32ToQ8Impl(q3, q4 + 3 * head_dim, head_dim) * scale;

  for (int s = 0; s < seq_len; ++s) {
    const int8_t* ks = k_base + static_cast<size_t>(s) * head_dim;
    int32_t r0, r1, r2, r3;
    Dot1x4I8I8(ks, q0, q1, q2, q3, head_dim, r0, r1, r2, r3);
    const float ks_val = k_scales[s];
    a0[s] = static_cast<float>(r0) * (qs0 * ks_val);
    a1[s] = static_cast<float>(r1) * (qs1 * ks_val);
    a2[s] = static_cast<float>(r2) * (qs2 * ks_val);
    a3[s] = static_cast<float>(r3) * (qs3 * ks_val);
  }

  // 2. Fused Softmax exp+sum + V-scale folding before L1-tiled P * V.
  float m0, m1, m2, m3;
  float l0, l1, l2, l3;
  SoftmaxExpSumScaleV(a0, v_scales, seq_len, m0, l0);
  SoftmaxExpSumScaleV(a1, v_scales, seq_len, m1, l1);
  SoftmaxExpSumScaleV(a2, v_scales, seq_len, m2, l2);
  SoftmaxExpSumScaleV(a3, v_scales, seq_len, m3, l3);
  if constexpr (!kNormalize) {
    max4_out[0] = m0; max4_out[1] = m1; max4_out[2] = m2; max4_out[3] = m3;
    sum4_out[0] = l0; sum4_out[1] = l1; sum4_out[2] = l2; sum4_out[3] = l3;
  }

  // 3. L1-tiled register-blocked P * V shared across all 4 query heads:
  // stream V[t0..t1) into L1D once and reuse across all `i` chunks of `head_dim`.
  float* o0 = out4 + 0 * head_dim;
  float* o1 = out4 + 1 * head_dim;
  float* o2 = out4 + 2 * head_dim;
  float* o3 = out4 + 3 * head_dim;
  const size_t hd = static_cast<size_t>(head_dim);

  for (int t0 = 0; t0 < seq_len; t0 += kPvTileT) {
    const int t1 = std::min(t0 + kPvTileT, seq_len);
    const bool first_tile = (t0 == 0);
    const int8_t* v_tile = v_base + static_cast<size_t>(t0) * hd;
    size_t i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::Repartition<int16_t, decltype(df)> d16_full;
    const hn::Rebind<int8_t, decltype(d16_full)> d8_half;  // 2 * N bytes
    const size_t step2 = N * 2;
    for (; i + step2 <= hd; i += step2) {
      auto y0a = first_tile ? hn::Zero(df) : hn::LoadU(df, o0 + i);
      auto y0b = first_tile ? hn::Zero(df) : hn::LoadU(df, o0 + i + N);
      auto y1a = first_tile ? hn::Zero(df) : hn::LoadU(df, o1 + i);
      auto y1b = first_tile ? hn::Zero(df) : hn::LoadU(df, o1 + i + N);
      auto y2a = first_tile ? hn::Zero(df) : hn::LoadU(df, o2 + i);
      auto y2b = first_tile ? hn::Zero(df) : hn::LoadU(df, o2 + i + N);
      auto y3a = first_tile ? hn::Zero(df) : hn::LoadU(df, o3 + i);
      auto y3b = first_tile ? hn::Zero(df) : hn::LoadU(df, o3 + i + N);
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        const auto v16 = hn::PromoteTo(d16_full, hn::LoadU(d8_half, vp));
        const auto va = hn::ConvertTo(df, hn::PromoteLowerTo(di32, v16));
        const auto vb = hn::ConvertTo(df, hn::PromoteUpperTo(di32, v16));
        const auto w0 = hn::Set(df, a0[t]);
        const auto w1 = hn::Set(df, a1[t]);
        const auto w2 = hn::Set(df, a2[t]);
        const auto w3 = hn::Set(df, a3[t]);
        y0a = hn::MulAdd(w0, va, y0a); y0b = hn::MulAdd(w0, vb, y0b);
        y1a = hn::MulAdd(w1, va, y1a); y1b = hn::MulAdd(w1, vb, y1b);
        y2a = hn::MulAdd(w2, va, y2a); y2b = hn::MulAdd(w2, vb, y2b);
        y3a = hn::MulAdd(w3, va, y3a); y3b = hn::MulAdd(w3, vb, y3b);
      }
      hn::StoreU(y0a, df, o0 + i); hn::StoreU(y0b, df, o0 + i + N);
      hn::StoreU(y1a, df, o1 + i); hn::StoreU(y1b, df, o1 + i + N);
      hn::StoreU(y2a, df, o2 + i); hn::StoreU(y2b, df, o2 + i + N);
      hn::StoreU(y3a, df, o3 + i); hn::StoreU(y3b, df, o3 + i + N);
    }
#endif
    for (; i + N <= hd; i += N) {
      auto y0 = first_tile ? hn::Zero(df) : hn::LoadU(df, o0 + i);
      auto y1 = first_tile ? hn::Zero(df) : hn::LoadU(df, o1 + i);
      auto y2 = first_tile ? hn::Zero(df) : hn::LoadU(df, o2 + i);
      auto y3 = first_tile ? hn::Zero(df) : hn::LoadU(df, o3 + i);
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        const auto vv = hn::ConvertTo(df, hn::PromoteTo(di32, hn::LoadU(di8, vp)));
        y0 = hn::MulAdd(hn::Set(df, a0[t]), vv, y0);
        y1 = hn::MulAdd(hn::Set(df, a1[t]), vv, y1);
        y2 = hn::MulAdd(hn::Set(df, a2[t]), vv, y2);
        y3 = hn::MulAdd(hn::Set(df, a3[t]), vv, y3);
      }
      hn::StoreU(y0, df, o0 + i);
      hn::StoreU(y1, df, o1 + i);
      hn::StoreU(y2, df, o2 + i);
      hn::StoreU(y3, df, o3 + i);
    }
    for (; i < hd; ++i) {
      float r0 = first_tile ? 0.0f : o0[i];
      float r1 = first_tile ? 0.0f : o1[i];
      float r2 = first_tile ? 0.0f : o2[i];
      float r3 = first_tile ? 0.0f : o3[i];
      const int8_t* vp = v_tile + i;
      for (int t = t0; t < t1; ++t, vp += hd) {
        const float vf = static_cast<float>(*vp);
        r0 += a0[t] * vf; r1 += a1[t] * vf; r2 += a2[t] * vf; r3 += a3[t] * vf;
      }
      o0[i] = r0; o1[i] = r1; o2[i] = r2; o3[i] = r3;
    }
  }
  if constexpr (kNormalize) {
    ScaleVecInPlace(o0, hd, (l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    ScaleVecInPlace(o1, hd, (l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    ScaleVecInPlace(o2, hd, (l2 > 0.0f) ? (1.0f / l2) : 0.0f);
    ScaleVecInPlace(o3, hd, (l3 > 0.0f) ? (1.0f / l3) : 0.0f);
  }
}

void AttentionGqa4Q8Impl(const float* q4, const int8_t* k_base, const float* k_scales,
                         const int8_t* v_base, const float* v_scales,
                         int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  AttentionGqa4Q8Core<true>(q4, k_base, k_scales, v_base, v_scales,
                            seq_len, head_dim, scale, att_buf4, out4, nullptr, nullptr);
}

void AttentionGqa4Q8PartialImpl(const float* q4, const int8_t* k_base, const float* k_scales,
                                const int8_t* v_base, const float* v_scales,
                                int chunk_len, int head_dim, float scale, float* att_buf4,
                                float* out4, float* max4, float* sum4) {
  AttentionGqa4Q8Core<false>(q4, k_base, k_scales, v_base, v_scales,
                             chunk_len, head_dim, scale, att_buf4, out4, max4, sum4);
}

void AttentionGqa4MergeSplitsImpl(const float* partials, size_t slot_floats,
                                  int num_splits, int head_dim, float* out4) {
  const size_t hd = static_cast<size_t>(head_dim);
  const size_t out_floats = 4 * hd;
  if (num_splits <= 0) {
    std::memset(out4, 0, out_floats * sizeof(float));
    return;
  }

  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  float w[64];
  const int splits = std::min(num_splits, 64);

  for (int h = 0; h < 4; ++h) {
    float max_m = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < splits; ++s) {
      const float* slot = partials + static_cast<size_t>(s) * slot_floats;
      if (slot[out_floats + 4 + h] > 0.0f && slot[out_floats + h] > max_m) {
        max_m = slot[out_floats + h];
      }
    }
    float total_l = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float* slot = partials + static_cast<size_t>(s) * slot_floats;
      const float ls = slot[out_floats + 4 + h];
      const float alpha = (ls > 0.0f) ? std::exp(slot[out_floats + h] - max_m) : 0.0f;
      w[s] = alpha;
      total_l += alpha * ls;
    }
    const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    for (int s = 0; s < splits; ++s) w[s] *= inv_l;

    float* dst = out4 + h * hd;
    size_t i = 0;
    for (; i + N <= hd; i += N) {
      auto acc = hn::Mul(hn::Set(df, w[0]), hn::LoadU(df, partials + h * hd + i));
      for (int s = 1; s < splits; ++s) {
        const float* src = partials + static_cast<size_t>(s) * slot_floats + h * hd + i;
        acc = hn::MulAdd(hn::Set(df, w[s]), hn::LoadU(df, src), acc);
      }
      hn::StoreU(acc, df, dst + i);
    }
    for (; i < hd; ++i) {
      float acc = w[0] * partials[h * hd + i];
      for (int s = 1; s < splits; ++s) {
        acc += w[s] * partials[static_cast<size_t>(s) * slot_floats + h * hd + i];
      }
      dst[i] = acc;
    }
  }
}


}  // namespace HWY_NAMESPACE
}  // namespace kernels
}  // namespace hymt
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hymt {
namespace kernels {

HWY_EXPORT(TargetNameImpl);
HWY_EXPORT(RmsNormImpl);
HWY_EXPORT(ArgMaxImpl);
HWY_EXPORT(SwiGLUImpl);
HWY_EXPORT(SwiGLUQ2Impl);
HWY_EXPORT(SwiGLUQ8KImpl);
HWY_EXPORT(SwiGLUVectorLanesImpl);
HWY_EXPORT(VecAddImpl);
HWY_EXPORT(DotF32Impl);
HWY_EXPORT(DotF32F16Impl);
HWY_EXPORT(ApplyRopeNeoxPrecomputedImpl);
HWY_EXPORT(QuantizeF32ToQ8Impl);
HWY_EXPORT(AttentionHeadQ8Impl);
HWY_EXPORT(AttentionGqa4Q8Impl);
HWY_EXPORT(AttentionGqa4Q8PartialImpl);
HWY_EXPORT(AttentionGqa4MergeSplitsImpl);

const char* ActiveSimdTargetName() {
  return HWY_DYNAMIC_DISPATCH(TargetNameImpl)();
}

int ArgMax(const float* x, int n) {
  return HWY_DYNAMIC_DISPATCH(ArgMaxImpl)(x, n);
}

void RmsNorm(float* out, const float* x, const float* weight, int n, float eps) {
  HWY_DYNAMIC_DISPATCH(RmsNormImpl)(out, x, weight, n, eps);
}

void ComputeRopeCosSin(float* cos_out, float* sin_out, int head_dim, int pos, float freq_base) {
  const int half = head_dim / 2;
  const double inv_dim = -2.0 / static_cast<double>(head_dim);
  const double log_base = std::log(static_cast<double>(freq_base));
  const double dpos = static_cast<double>(pos);
  for (int i = 0; i < half; ++i) {
    const double theta = dpos * std::exp(static_cast<double>(i) * inv_dim * log_base);
    cos_out[i] = static_cast<float>(std::cos(theta));
    sin_out[i] = static_cast<float>(std::sin(theta));
  }
}

void ApplyRopeNeoxPrecomputed(float* vec, const float* cos_tbl, const float* sin_tbl, int head_dim) {
  HWY_DYNAMIC_DISPATCH(ApplyRopeNeoxPrecomputedImpl)(vec, cos_tbl, sin_tbl, head_dim);
}

void SwiGLU(float* out, const float* gate, const float* up, int n) {
  HWY_DYNAMIC_DISPATCH(SwiGLUImpl)(out, gate, up, n);
}

void SwiGLUQ2(float* gate, const float* up, ActQ2_0C* dst) {
  HWY_DYNAMIC_DISPATCH(SwiGLUQ2Impl)(gate, up, dst);
}

void SwiGLUQ8K(float* gate, const float* up, BlockQ8K* dst) {
  HWY_DYNAMIC_DISPATCH(SwiGLUQ8KImpl)(gate, up, dst);
}

int SwiGLUVectorLanes() {
  return HWY_DYNAMIC_DISPATCH(SwiGLUVectorLanesImpl)();
}

void VecAdd(float* dst, const float* src, int n) {
  HWY_DYNAMIC_DISPATCH(VecAddImpl)(dst, src, n);
}

float DotF32(const float* a, const float* b, int n) {
  return HWY_DYNAMIC_DISPATCH(DotF32Impl)(a, b, n);
}

float DotF32F16(const float* a, const uint16_t* b, int n) {
  return HWY_DYNAMIC_DISPATCH(DotF32F16Impl)(a, b, n);
}

float QuantizeF32ToQ8(int8_t* dst, const float* src, int n) {
  return HWY_DYNAMIC_DISPATCH(QuantizeF32ToQ8Impl)(dst, src, n);
}

void AttentionHeadQ8(const float* q, const int8_t* k_base, const float* k_scales,
                     const int8_t* v_base, const float* v_scales,
                     int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  HWY_DYNAMIC_DISPATCH(AttentionHeadQ8Impl)(q, k_base, k_scales, v_base, v_scales,
                                            seq_len, head_dim, scale, att_buf, out);
}

void AttentionGqa4Q8(const float* q4, const int8_t* k_base, const float* k_scales,
                     const int8_t* v_base, const float* v_scales,
                     int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  HWY_DYNAMIC_DISPATCH(AttentionGqa4Q8Impl)(q4, k_base, k_scales, v_base, v_scales,
                                            seq_len, head_dim, scale, att_buf4, out4);
}

void AttentionGqa4Q8Partial(const float* q4, const int8_t* k_base, const float* k_scales,
                            const int8_t* v_base, const float* v_scales,
                            int chunk_len, int head_dim, float scale, float* att_buf4,
                            float* out4, float* max4, float* sum4) {
  HWY_DYNAMIC_DISPATCH(AttentionGqa4Q8PartialImpl)(q4, k_base, k_scales, v_base, v_scales,
                                                   chunk_len, head_dim, scale, att_buf4,
                                                   out4, max4, sum4);
}

void AttentionGqa4MergeSplits(const float* partials, size_t slot_floats,
                              int num_splits, int head_dim, float* out4) {
  HWY_DYNAMIC_DISPATCH(AttentionGqa4MergeSplitsImpl)(partials, slot_floats, num_splits,
                                                     head_dim, out4);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
