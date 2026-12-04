#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/elementwise.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"

#include "kernels/kernels.h"

#include <cmath>
#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

const char* TargetNameImpl() {
  return hwy::TargetName(HWY_TARGET);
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

void SwiGLUImpl(float* out, const float* gate, const float* up, int n) {
  const hn::ScalableTag<float> d;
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
    hn::StoreU(hn::Mul(vsilu, vu), d, out + i);
  }
  for (; i < n; ++i) {
    const float g = gate[i];
    out[i] = (g / (1.0f + std::exp(-g))) * up[i];
  }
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

void AxpyF32F16Impl(float* y, float a, const uint16_t* x, int n) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<hwy::float16_t, decltype(df)> dh;
  const size_t N = hn::Lanes(df);
  const auto va = hn::Set(df, a);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vy = hn::LoadU(df, y + i);
    const auto vx16 = hn::LoadU(dh, reinterpret_cast<const hwy::float16_t*>(x + i));
    const auto vx = hn::PromoteTo(df, vx16);
    hn::StoreU(hn::MulAdd(va, vx, vy), df, y + i);
  }
  for (; i < n; ++i) {
    y[i] += a * Fp16ToFp32(x[i]);
  }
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

void ConvertF32ToF16Impl(uint16_t* dst, const float* src, int n) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<hwy::float16_t, decltype(df)> dh;
  const size_t N = hn::Lanes(df);
  int i = 0;
  for (; i + static_cast<int>(N) <= n; i += static_cast<int>(N)) {
    const auto vx = hn::LoadU(df, src + i);
    const auto vh = hn::DemoteTo(dh, vx);
    hn::StoreU(vh, dh, reinterpret_cast<hwy::float16_t*>(dst + i));
  }
  for (; i < n; ++i) {
    dst[i] = Fp32ToFp16(src[i]);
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
HWY_EXPORT(SwiGLUImpl);
HWY_EXPORT(SoftmaxImpl);
HWY_EXPORT(VecAddImpl);
HWY_EXPORT(DotF32Impl);
HWY_EXPORT(AxpyF32Impl);
HWY_EXPORT(DotF32F16Impl);
HWY_EXPORT(AxpyF32F16Impl);
HWY_EXPORT(ApplyRopeNeoxPrecomputedImpl);
HWY_EXPORT(ConvertF32ToF16Impl);

const char* ActiveSimdTargetName() {
  return HWY_DYNAMIC_DISPATCH(TargetNameImpl)();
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

void AxpyF32F16(float* y, float a, const uint16_t* x, int n) {
  HWY_DYNAMIC_DISPATCH(AxpyF32F16Impl)(y, a, x, n);
}

void ConvertF32ToF16(uint16_t* dst, const float* src, int n) {
  HWY_DYNAMIC_DISPATCH(ConvertF32ToF16Impl)(dst, src, n);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
