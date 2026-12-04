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

void AttentionHeadF16Impl(const float* q, const uint16_t* k_base, const uint16_t* v_base,
                          int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<hwy::float16_t, decltype(df)> dh;
  const size_t N = hn::Lanes(df);
  const int step2 = static_cast<int>(N * 2);

  // 1. Q * K^T (2x unrolled FMA accumulators, zero per-token dispatch overhead)
  for (int s = 0; s < seq_len; ++s) {
    const auto* ks = reinterpret_cast<const hwy::float16_t*>(
        k_base + static_cast<size_t>(s) * head_dim);
    auto vsum0 = hn::Zero(df);
    auto vsum1 = hn::Zero(df);
    int i = 0;
    for (; i + step2 <= head_dim; i += step2) {
      vsum0 = hn::MulAdd(hn::LoadU(df, q + i), hn::PromoteTo(df, hn::LoadU(dh, ks + i)), vsum0);
      vsum1 = hn::MulAdd(hn::LoadU(df, q + i + N),
                         hn::PromoteTo(df, hn::LoadU(dh, ks + i + N)), vsum1);
    }
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      vsum0 = hn::MulAdd(hn::LoadU(df, q + i), hn::PromoteTo(df, hn::LoadU(dh, ks + i)), vsum0);
    }
    float sum = hn::ReduceSum(df, hn::Add(vsum0, vsum1));
    for (; i < head_dim; ++i) {
      sum += q[i] * Fp16ToFp32(k_base[static_cast<size_t>(s) * head_dim + i]);
    }
    att_buf[s] = sum * scale;
  }

  // 2. Softmax in-place
  SoftmaxImpl(att_buf, seq_len);

  // 3. Weighted sum of V (zero-init out, then 2x unrolled FMA accumulation)
  for (int i = 0; i < head_dim; ++i) out[i] = 0.0f;
  for (int s = 0; s < seq_len; ++s) {
    const float w = att_buf[s];
    const auto vw = hn::Set(df, w);
    const auto* vs = reinterpret_cast<const hwy::float16_t*>(
        v_base + static_cast<size_t>(s) * head_dim);
    int i = 0;
    for (; i + step2 <= head_dim; i += step2) {
      const auto y0 = hn::LoadU(df, out + i);
      const auto y1 = hn::LoadU(df, out + i + N);
      hn::StoreU(hn::MulAdd(vw, hn::PromoteTo(df, hn::LoadU(dh, vs + i)), y0), df, out + i);
      hn::StoreU(hn::MulAdd(vw, hn::PromoteTo(df, hn::LoadU(dh, vs + i + N)), y1), df,
                 out + i + N);
    }
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      const auto y0 = hn::LoadU(df, out + i);
      hn::StoreU(hn::MulAdd(vw, hn::PromoteTo(df, hn::LoadU(dh, vs + i)), y0), df, out + i);
    }
    for (; i < head_dim; ++i) {
      out[i] += w * Fp16ToFp32(v_base[static_cast<size_t>(s) * head_dim + i]);
    }
  }
}

void AttentionHeadF32Impl(const float* q, const float* k_base, const float* v_base,
                          int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  const int step2 = static_cast<int>(N * 2);

  for (int s = 0; s < seq_len; ++s) {
    const float* ks = k_base + static_cast<size_t>(s) * head_dim;
    auto vsum0 = hn::Zero(df);
    auto vsum1 = hn::Zero(df);
    int i = 0;
    for (; i + step2 <= head_dim; i += step2) {
      vsum0 = hn::MulAdd(hn::LoadU(df, q + i), hn::LoadU(df, ks + i), vsum0);
      vsum1 = hn::MulAdd(hn::LoadU(df, q + i + N), hn::LoadU(df, ks + i + N), vsum1);
    }
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      vsum0 = hn::MulAdd(hn::LoadU(df, q + i), hn::LoadU(df, ks + i), vsum0);
    }
    float sum = hn::ReduceSum(df, hn::Add(vsum0, vsum1));
    for (; i < head_dim; ++i) {
      sum += q[i] * ks[i];
    }
    att_buf[s] = sum * scale;
  }

  SoftmaxImpl(att_buf, seq_len);

  for (int i = 0; i < head_dim; ++i) out[i] = 0.0f;
  for (int s = 0; s < seq_len; ++s) {
    const float w = att_buf[s];
    const auto vw = hn::Set(df, w);
    const float* vs = v_base + static_cast<size_t>(s) * head_dim;
    int i = 0;
    for (; i + step2 <= head_dim; i += step2) {
      hn::StoreU(hn::MulAdd(vw, hn::LoadU(df, vs + i), hn::LoadU(df, out + i)), df, out + i);
      hn::StoreU(hn::MulAdd(vw, hn::LoadU(df, vs + i + N), hn::LoadU(df, out + i + N)), df,
                 out + i + N);
    }
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      hn::StoreU(hn::MulAdd(vw, hn::LoadU(df, vs + i), hn::LoadU(df, out + i)), df, out + i);
    }
    for (; i < head_dim; ++i) {
      out[i] += w * vs[i];
    }
  }
}

void AttentionGqa4F16Impl(const float* q4, const uint16_t* k_base, const uint16_t* v_base,
                          int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<hwy::float16_t, decltype(df)> dh;
  const size_t N = hn::Lanes(df);
  const float* q0 = q4 + 0 * head_dim;
  const float* q1 = q4 + 1 * head_dim;
  const float* q2 = q4 + 2 * head_dim;
  const float* q3 = q4 + 3 * head_dim;
  float* a0 = att_buf4 + static_cast<size_t>(0) * seq_len;
  float* a1 = att_buf4 + static_cast<size_t>(1) * seq_len;
  float* a2 = att_buf4 + static_cast<size_t>(2) * seq_len;
  float* a3 = att_buf4 + static_cast<size_t>(3) * seq_len;

  // 1. Q * K^T: load & convert each K[s] ONCE across all 4 query heads (4x fewer vcvtph2ps & K loads!)
  for (int s = 0; s < seq_len; ++s) {
    const auto* ks = reinterpret_cast<const hwy::float16_t*>(
        k_base + static_cast<size_t>(s) * head_dim);
    auto s0 = hn::Zero(df), s1 = hn::Zero(df), s2 = hn::Zero(df), s3 = hn::Zero(df);
    int i = 0;
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      const auto vk = hn::PromoteTo(df, hn::LoadU(dh, ks + i));
      s0 = hn::MulAdd(hn::LoadU(df, q0 + i), vk, s0);
      s1 = hn::MulAdd(hn::LoadU(df, q1 + i), vk, s1);
      s2 = hn::MulAdd(hn::LoadU(df, q2 + i), vk, s2);
      s3 = hn::MulAdd(hn::LoadU(df, q3 + i), vk, s3);
    }
    float r0 = hn::ReduceSum(df, s0);
    float r1 = hn::ReduceSum(df, s1);
    float r2 = hn::ReduceSum(df, s2);
    float r3 = hn::ReduceSum(df, s3);
    for (; i < head_dim; ++i) {
      const float kf = Fp16ToFp32(k_base[static_cast<size_t>(s) * head_dim + i]);
      r0 += q0[i] * kf;
      r1 += q1[i] * kf;
      r2 += q2[i] * kf;
      r3 += q3[i] * kf;
    }
    a0[s] = r0 * scale;
    a1[s] = r1 * scale;
    a2[s] = r2 * scale;
    a3[s] = r3 * scale;
  }

  // 2. Softmax each head's attention weights
  SoftmaxImpl(a0, seq_len);
  SoftmaxImpl(a1, seq_len);
  SoftmaxImpl(a2, seq_len);
  SoftmaxImpl(a3, seq_len);

  // 3. P * V: register-blocked over head_dim (2 SIMD vectors x 4 heads = 8 YMM regs) so out4 is
  // NEVER loaded/stored inside the s loop, and V[s] is converted FP16->FP32 ONCE for all 4 heads!
  float* o0 = out4 + 0 * head_dim;
  float* o1 = out4 + 1 * head_dim;
  float* o2 = out4 + 2 * head_dim;
  float* o3 = out4 + 3 * head_dim;
  const int step2 = static_cast<int>(N * 2);
  int i = 0;
  for (; i + step2 <= head_dim; i += step2) {
    auto y0a = hn::Zero(df), y0b = hn::Zero(df);
    auto y1a = hn::Zero(df), y1b = hn::Zero(df);
    auto y2a = hn::Zero(df), y2b = hn::Zero(df);
    auto y3a = hn::Zero(df), y3b = hn::Zero(df);
    for (int s = 0; s < seq_len; ++s) {
      const auto* vs = reinterpret_cast<const hwy::float16_t*>(
          v_base + static_cast<size_t>(s) * head_dim + i);
      const auto va = hn::PromoteTo(df, hn::LoadU(dh, vs));
      const auto vb = hn::PromoteTo(df, hn::LoadU(dh, vs + N));
      const auto w0 = hn::Set(df, a0[s]);
      const auto w1 = hn::Set(df, a1[s]);
      const auto w2 = hn::Set(df, a2[s]);
      const auto w3 = hn::Set(df, a3[s]);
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
  for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
    auto y0 = hn::Zero(df), y1 = hn::Zero(df), y2 = hn::Zero(df), y3 = hn::Zero(df);
    for (int s = 0; s < seq_len; ++s) {
      const auto* vs = reinterpret_cast<const hwy::float16_t*>(
          v_base + static_cast<size_t>(s) * head_dim + i);
      const auto vv = hn::PromoteTo(df, hn::LoadU(dh, vs));
      y0 = hn::MulAdd(hn::Set(df, a0[s]), vv, y0);
      y1 = hn::MulAdd(hn::Set(df, a1[s]), vv, y1);
      y2 = hn::MulAdd(hn::Set(df, a2[s]), vv, y2);
      y3 = hn::MulAdd(hn::Set(df, a3[s]), vv, y3);
    }
    hn::StoreU(y0, df, o0 + i);
    hn::StoreU(y1, df, o1 + i);
    hn::StoreU(y2, df, o2 + i);
    hn::StoreU(y3, df, o3 + i);
  }
  for (; i < head_dim; ++i) {
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = 0; s < seq_len; ++s) {
      const float vf = Fp16ToFp32(v_base[static_cast<size_t>(s) * head_dim + i]);
      r0 += a0[s] * vf; r1 += a1[s] * vf; r2 += a2[s] * vf; r3 += a3[s] * vf;
    }
    o0[i] = r0; o1[i] = r1; o2[i] = r2; o3[i] = r3;
  }
}

void AttentionGqa4F32Impl(const float* q4, const float* k_base, const float* v_base,
                          int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  const float* q0 = q4 + 0 * head_dim;
  const float* q1 = q4 + 1 * head_dim;
  const float* q2 = q4 + 2 * head_dim;
  const float* q3 = q4 + 3 * head_dim;
  float* a0 = att_buf4 + static_cast<size_t>(0) * seq_len;
  float* a1 = att_buf4 + static_cast<size_t>(1) * seq_len;
  float* a2 = att_buf4 + static_cast<size_t>(2) * seq_len;
  float* a3 = att_buf4 + static_cast<size_t>(3) * seq_len;

  for (int s = 0; s < seq_len; ++s) {
    const float* ks = k_base + static_cast<size_t>(s) * head_dim;
    auto s0 = hn::Zero(df), s1 = hn::Zero(df), s2 = hn::Zero(df), s3 = hn::Zero(df);
    int i = 0;
    for (; i + static_cast<int>(N) <= head_dim; i += static_cast<int>(N)) {
      const auto vk = hn::LoadU(df, ks + i);
      s0 = hn::MulAdd(hn::LoadU(df, q0 + i), vk, s0);
      s1 = hn::MulAdd(hn::LoadU(df, q1 + i), vk, s1);
      s2 = hn::MulAdd(hn::LoadU(df, q2 + i), vk, s2);
      s3 = hn::MulAdd(hn::LoadU(df, q3 + i), vk, s3);
    }
    float r0 = hn::ReduceSum(df, s0);
    float r1 = hn::ReduceSum(df, s1);
    float r2 = hn::ReduceSum(df, s2);
    float r3 = hn::ReduceSum(df, s3);
    for (; i < head_dim; ++i) {
      const float kf = ks[i];
      r0 += q0[i] * kf; r1 += q1[i] * kf; r2 += q2[i] * kf; r3 += q3[i] * kf;
    }
    a0[s] = r0 * scale; a1[s] = r1 * scale; a2[s] = r2 * scale; a3[s] = r3 * scale;
  }

  SoftmaxImpl(a0, seq_len);
  SoftmaxImpl(a1, seq_len);
  SoftmaxImpl(a2, seq_len);
  SoftmaxImpl(a3, seq_len);

  float* o0 = out4 + 0 * head_dim;
  float* o1 = out4 + 1 * head_dim;
  float* o2 = out4 + 2 * head_dim;
  float* o3 = out4 + 3 * head_dim;
  const int step2 = static_cast<int>(N * 2);
  int i = 0;
  for (; i + step2 <= head_dim; i += step2) {
    auto y0a = hn::Zero(df), y0b = hn::Zero(df);
    auto y1a = hn::Zero(df), y1b = hn::Zero(df);
    auto y2a = hn::Zero(df), y2b = hn::Zero(df);
    auto y3a = hn::Zero(df), y3b = hn::Zero(df);
    for (int s = 0; s < seq_len; ++s) {
      const float* vs = v_base + static_cast<size_t>(s) * head_dim + i;
      const auto va = hn::LoadU(df, vs);
      const auto vb = hn::LoadU(df, vs + N);
      const auto w0 = hn::Set(df, a0[s]);
      const auto w1 = hn::Set(df, a1[s]);
      const auto w2 = hn::Set(df, a2[s]);
      const auto w3 = hn::Set(df, a3[s]);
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
  for (; i < head_dim; ++i) {
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = 0; s < seq_len; ++s) {
      const float vf = v_base[static_cast<size_t>(s) * head_dim + i];
      r0 += a0[s] * vf; r1 += a1[s] * vf; r2 += a2[s] * vf; r3 += a3[s] * vf;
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
HWY_EXPORT(SwiGLUImpl);
HWY_EXPORT(SoftmaxImpl);
HWY_EXPORT(VecAddImpl);
HWY_EXPORT(DotF32Impl);
HWY_EXPORT(AxpyF32Impl);
HWY_EXPORT(DotF32F16Impl);
HWY_EXPORT(AxpyF32F16Impl);
HWY_EXPORT(ApplyRopeNeoxPrecomputedImpl);
HWY_EXPORT(ConvertF32ToF16Impl);
HWY_EXPORT(AttentionHeadF16Impl);
HWY_EXPORT(AttentionHeadF32Impl);
HWY_EXPORT(AttentionGqa4F16Impl);
HWY_EXPORT(AttentionGqa4F32Impl);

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

void AttentionHeadF16(const float* q, const uint16_t* k_base, const uint16_t* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  HWY_DYNAMIC_DISPATCH(AttentionHeadF16Impl)(q, k_base, v_base, seq_len, head_dim, scale,
                                             att_buf, out);
}

void AttentionHeadF32(const float* q, const float* k_base, const float* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf, float* out) {
  HWY_DYNAMIC_DISPATCH(AttentionHeadF32Impl)(q, k_base, v_base, seq_len, head_dim, scale,
                                             att_buf, out);
}

void AttentionGqa4F16(const float* q4, const uint16_t* k_base, const uint16_t* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  HWY_DYNAMIC_DISPATCH(AttentionGqa4F16Impl)(q4, k_base, v_base, seq_len, head_dim, scale,
                                             att_buf4, out4);
}

void AttentionGqa4F32(const float* q4, const float* k_base, const float* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf4, float* out4) {
  HWY_DYNAMIC_DISPATCH(AttentionGqa4F32Impl)(q4, k_base, v_base, seq_len, head_dim, scale,
                                             att_buf4, out4);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
