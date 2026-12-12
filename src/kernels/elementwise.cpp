#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/elementwise.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/contrib/algo/find-inl.h"

#include "kernels/kernels.h"

#include <cmath>
#include <cstdint>
#include <cstring>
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

template <bool kQuantize>
HWY_INLINE void RunSwiGLU(float* out, const float* gate, const float* up, int n, ActQ2_0C* dst) {
  const hn::ScalableTag<float> d;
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
    if constexpr (kQuantize) vmax = hn::Max(vmax, hn::Abs(value));
  }
  float amax = 0;
  if constexpr (kQuantize) amax = hn::ReduceMax(d, vmax);
  for (; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    if constexpr (kQuantize) amax = std::fmax(amax, std::fabs(out[i]));
  }
  if constexpr (kQuantize) PackQ2Activation(out, amax, *dst);
}

void SwiGLUImpl(float* out, const float* gate, const float* up, int n) {
  RunSwiGLU<false>(out, gate, up, n, nullptr);
}

void SwiGLUQ2Impl(float* gate, const float* up, ActQ2_0C* dst) {
  RunSwiGLU<true>(gate, gate, up, kActQ2_0CBlock, dst);
}

int SwiGLUVectorLanesImpl() {
  return static_cast<int>(hn::Lanes(hn::ScalableTag<float>()));
}

void SoftmaxImpl(float* x, int n) {
  if (n <= 0) return;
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

  // 2. Exp(x - max) and sum
  const auto vmax_v = hn::Set(d, max_val);
  auto vsum = hn::Zero(d);
  i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vx = hn::LoadU(d, x + i);
    const auto ve = hn::Exp(d, hn::Sub(vx, vmax_v));
    hn::StoreU(ve, d, x + i);
    vsum = hn::Add(vsum, ve);
  }
  float sum = hn::ReduceSum(d, vsum);
  for (; i < n; ++i) {
    float e = std::exp(x[i] - max_val);
    x[i] = e;
    sum += e;
  }

  // 3. Normalize
  const float inv_sum = 1.0f / sum;
  const auto vinv = hn::Set(d, inv_sum);
  i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    hn::StoreU(hn::Mul(hn::LoadU(d, x + i), vinv), d, x + i);
  }
  for (; i < n; ++i) {
    x[i] *= inv_sum;
  }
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

void AxpyF32Impl(float* y, float a, const float* x, int n) {
  const hn::ScalableTag<float> d;
  const size_t N = hn::Lanes(d);
  const auto va = hn::Set(d, a);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vy = hn::LoadU(d, y + i);
    const auto vx = hn::LoadU(d, x + i);
    hn::StoreU(hn::MulAdd(va, vx, vy), d, y + i);
  }
  for (; i < n; ++i) {
    y[i] += a * x[i];
  }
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

void AttentionHeadQ8Impl(const float* q, const int8_t* k_base, const float* k_scales,
                         const int8_t* v_base, const float* v_scales,
                         int seq_len, int head_dim, float scale, float* att_buf, float* out) {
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

  // 2. Softmax + fold V scales once before P * V.
  SoftmaxImpl(att_buf, seq_len);
  for (int t = 0; t < seq_len; ++t) {
    att_buf[t] *= v_scales[t];
  }

  // 3. Register-blocked P * V with full-width int8 loads (16 B on NEON, 32 B on AVX2):
  // zero `out` loads/stores inside the `s` loop, 4x fewer V loads & half the widening ops.
  const size_t hd = static_cast<size_t>(head_dim);
  size_t i = 0;
#if HWY_TARGET != HWY_SCALAR
  const hn::Repartition<int16_t, decltype(df)> d16_full;
  const hn::Repartition<int8_t, decltype(df)> d8_full;
  const size_t N8 = hn::Lanes(d8_full);  // 4 * N
  for (; i + N8 <= hd; i += N8) {
    auto y0 = hn::Zero(df), y1 = hn::Zero(df), y2 = hn::Zero(df), y3 = hn::Zero(df);
    for (int t = 0; t < seq_len; ++t) {
      const auto vw = hn::Set(df, att_buf[t]);
      const auto v8 = hn::LoadU(d8_full, v_base + static_cast<size_t>(t) * hd + i);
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
    auto y0 = hn::Zero(df);
    for (int t = 0; t < seq_len; ++t) {
      const auto vw = hn::Set(df, att_buf[t]);
      const auto vf = hn::ConvertTo(
          df, hn::PromoteTo(di32, hn::LoadU(di8, v_base + static_cast<size_t>(t) * hd + i)));
      y0 = hn::MulAdd(vw, vf, y0);
    }
    hn::StoreU(y0, df, out + i);
  }
  for (; i < hd; ++i) {
    float r = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
      r += att_buf[t] * static_cast<float>(v_base[static_cast<size_t>(t) * hd + i]);
    }
    out[i] = r;
  }
}

void AttentionGqa4Q8Impl(const float* q4, const int8_t* k_base, const float* k_scales,
                         const int8_t* v_base, const float* v_scales,
                         int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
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

  // 2. Softmax + fold V scales once before L1-tiled P * V.
  SoftmaxImpl(a0, seq_len);
  SoftmaxImpl(a1, seq_len);
  SoftmaxImpl(a2, seq_len);
  SoftmaxImpl(a3, seq_len);
  for (int s = 0; s < seq_len; ++s) {
    const float vs = v_scales[s];
    a0[s] *= vs;
    a1[s] *= vs;
    a2[s] *= vs;
    a3[s] *= vs;
  }

  // 3. Register-blocked P * V shared across all 4 query heads with paired int8->int16->float loads:
  // zero `out4` loads/stores inside the `s` loop, half the V loads & widening ops.
  float* o0 = out4 + 0 * head_dim;
  float* o1 = out4 + 1 * head_dim;
  float* o2 = out4 + 2 * head_dim;
  float* o3 = out4 + 3 * head_dim;
  const size_t hd = static_cast<size_t>(head_dim);
  size_t i = 0;
#if HWY_TARGET != HWY_SCALAR
  const hn::Repartition<int16_t, decltype(df)> d16_full;
  const hn::Rebind<int8_t, decltype(d16_full)> d8_half;  // 2 * N bytes
  const size_t step2 = N * 2;
  for (; i + step2 <= hd; i += step2) {
    auto y0a = hn::Zero(df), y0b = hn::Zero(df);
    auto y1a = hn::Zero(df), y1b = hn::Zero(df);
    auto y2a = hn::Zero(df), y2b = hn::Zero(df);
    auto y3a = hn::Zero(df), y3b = hn::Zero(df);
    for (int t = 0; t < seq_len; ++t) {
      const auto v16 = hn::PromoteTo(
          d16_full, hn::LoadU(d8_half, v_base + static_cast<size_t>(t) * hd + i));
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
    auto y0 = hn::Zero(df), y1 = hn::Zero(df), y2 = hn::Zero(df), y3 = hn::Zero(df);
    for (int t = 0; t < seq_len; ++t) {
      const auto vv = hn::ConvertTo(
          df, hn::PromoteTo(di32, hn::LoadU(di8, v_base + static_cast<size_t>(t) * hd + i)));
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
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
      const float vf = static_cast<float>(v_base[static_cast<size_t>(t) * hd + i]);
      r0 += a0[t] * vf; r1 += a1[t] * vf; r2 += a2[t] * vf; r3 += a3[t] * vf;
    }
    o0[i] = r0; o1[i] = r1; o2[i] = r2; o3[i] = r3;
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
HWY_EXPORT(SwiGLUVectorLanesImpl);
HWY_EXPORT(SoftmaxImpl);
HWY_EXPORT(VecAddImpl);
HWY_EXPORT(DotF32Impl);
HWY_EXPORT(AxpyF32Impl);
HWY_EXPORT(DotF32F16Impl);
HWY_EXPORT(ApplyRopeNeoxPrecomputedImpl);
HWY_EXPORT(QuantizeF32ToQ8Impl);
HWY_EXPORT(AttentionHeadQ8Impl);
HWY_EXPORT(AttentionGqa4Q8Impl);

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

void ApplyRopeNeox(float* vec, int head_dim, int pos, float freq_base) {
  const int half = head_dim / 2;
  const double inv_dim = -2.0 / static_cast<double>(head_dim);
  const double log_base = std::log(static_cast<double>(freq_base));
  for (int i = 0; i < half; ++i) {
    const double theta = static_cast<double>(pos) * std::exp(static_cast<double>(i) * inv_dim * log_base);
    const float c = static_cast<float>(std::cos(theta));
    const float s = static_cast<float>(std::sin(theta));
    const float x0 = vec[i];
    const float x1 = vec[i + half];
    vec[i] = x0 * c - x1 * s;
    vec[i + half] = x0 * s + x1 * c;
  }
}

void SwiGLU(float* out, const float* gate, const float* up, int n) {
  HWY_DYNAMIC_DISPATCH(SwiGLUImpl)(out, gate, up, n);
}

void SwiGLUQ2(float* gate, const float* up, ActQ2_0C* dst) {
  HWY_DYNAMIC_DISPATCH(SwiGLUQ2Impl)(gate, up, dst);
}

int SwiGLUVectorLanes() {
  return HWY_DYNAMIC_DISPATCH(SwiGLUVectorLanesImpl)();
}

void Softmax(float* x, int n) {
  HWY_DYNAMIC_DISPATCH(SoftmaxImpl)(x, n);
}

void VecAdd(float* dst, const float* src, int n) {
  HWY_DYNAMIC_DISPATCH(VecAddImpl)(dst, src, n);
}

float DotF32(const float* a, const float* b, int n) {
  return HWY_DYNAMIC_DISPATCH(DotF32Impl)(a, b, n);
}

void AxpyF32(float* y, float a, const float* x, int n) {
  HWY_DYNAMIC_DISPATCH(AxpyF32Impl)(y, a, x, n);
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

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
