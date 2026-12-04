#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q8_0.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#include "kernels/kernels.h"

#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR
// Signed i8 x i8 -> i32 dot product: native single-instruction sdot on ARM/SVE;
// x86 keeps widening int16 -> int32 (vpmaddwd) since AVX2/AVX-512 VNNI lacks signed i8 x i8.
#if !HWY_ARCH_X86
#define HYMT_Q8_USE_DOT32 1
#else
#define HYMT_Q8_USE_DOT32 0
#endif
#endif  // HWY_TARGET != HWY_SCALAR

HWY_INLINE float DotRow1Q8_0(const BlockQ8_0* x, const ActQ8_0* y, int nb) {
#if HWY_TARGET != HWY_SCALAR
#if HYMT_Q8_USE_DOT32
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(di8);

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    auto acc = hn::Zero(d32);
    for (size_t i = 0; i < kQk8_0; i += N8) {
      acc = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, x[b].qs + i),
                                       hn::LoadU(di8, y[b].qs + i), acc);
    }
    sumf += Fp16ToFp32(x[b].d) * y[b].d * static_cast<float>(hn::ReduceSum(d32, acc));
  }
  return sumf;
#else
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    auto acc0 = hn::Zero(d32), acc1 = hn::Zero(d32);
    for (size_t i = 0; i < kQk8_0; i += N16) {
      const auto vx = hn::PromoteTo(d16, hn::LoadU(di8, x[b].qs + i));
      const auto vy = hn::PromoteTo(d16, hn::LoadU(di8, y[b].qs + i));
      acc0 = hn::ReorderWidenMulAccumulate(d32, vx, vy, acc0, acc1);
    }
    sumf += Fp16ToFp32(x[b].d) * y[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(acc0, acc1)));
  }
  return sumf;
#endif
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    int32_t isum = 0;
    for (int i = 0; i < kQk8_0; ++i) {
      isum += static_cast<int32_t>(x[b].qs[i]) * static_cast<int32_t>(y[b].qs[i]);
    }
    sumf += Fp16ToFp32(x[b].d) * y[b].d * static_cast<float>(isum);
  }
  return sumf;
#endif
}

HWY_INLINE void DotRow4Q8_0(const BlockQ8_0* r0,
                            const BlockQ8_0* r1,
                            const BlockQ8_0* r2,
                            const BlockQ8_0* r3,
                            const ActQ8_0* y,
                            int nb,
                            float* y_out) {
#if HWY_TARGET != HWY_SCALAR
#if HYMT_Q8_USE_DOT32
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(di8);

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32);
    auto a3 = hn::Zero(d32);

    for (size_t i = 0; i < kQk8_0; i += N8) {
      const auto vy = hn::LoadU(di8, y[b].qs + i);
      a0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, r0[b].qs + i), vy, a0);
      a1 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, r1[b].qs + i), vy, a1);
      a2 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, r2[b].qs + i), vy, a2);
      a3 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, r3[b].qs + i), vy, a3);
    }

    tot0 += Fp16ToFp32(r0[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, a0));
    tot1 += Fp16ToFp32(r1[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, a1));
    tot2 += Fp16ToFp32(r2[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, a2));
    tot3 += Fp16ToFp32(r3[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, a3));
  }
  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#else
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
    auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
    auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);

    for (size_t i = 0; i < kQk8_0; i += N16) {
      const auto vy = hn::PromoteTo(d16, hn::LoadU(di8, y[b].qs + i));
      a0 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r0[b].qs + i)), vy, a0, a0_1);
      a1 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r1[b].qs + i)), vy, a1, a1_1);
      a2 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r2[b].qs + i)), vy, a2, a2_1);
      a3 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r3[b].qs + i)), vy, a3, a3_1);
    }

    tot0 += Fp16ToFp32(r0[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
    tot1 += Fp16ToFp32(r1[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)));
    tot2 += Fp16ToFp32(r2[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1)));
    tot3 += Fp16ToFp32(r3[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1)));
  }
  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#endif
#else
  y_out[0] = DotRow1Q8_0(r0, y, nb);
  y_out[1] = DotRow1Q8_0(r1, y, nb);
  y_out[2] = DotRow1Q8_0(r2, y, nb);
  y_out[3] = DotRow1Q8_0(r3, y, nb);
#endif
}

void MatVecRowsQ8_0Impl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQk8_0;
  const auto* y = static_cast<const ActQ8_0*>(q_input);
  size_t r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    DotRow4Q8_0(reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 0) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 1) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 2) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 3) * row_bytes),
                y, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q8_0(reinterpret_cast<const BlockQ8_0*>(rows_ptr + r * row_bytes), y, nb);
  }
}

#if HWY_TARGET != HWY_SCALAR

template <class D32, class V32>
HWY_INLINE void ReduceSum4Q8ToAccF32(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3,
                                     float dx, const float* yd4, float* acc_out) {
  const size_t N32 = hn::Lanes(d32);
  if (N32 == 4) {
    const hn::Repartition<int64_t, D32> d64;
    const hn::Rebind<float, D32> df;
    const auto t0 = hn::Add(hn::InterleaveLower(d32, v0, v1), hn::InterleaveUpper(d32, v0, v1));
    const auto t1 = hn::Add(hn::InterleaveLower(d32, v2, v3), hn::InterleaveUpper(d32, v2, v3));
    const auto sums4 = hn::Add(
        hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
        hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
    const auto fsum = hn::ConvertTo(df, sums4);
    const auto vyd = hn::LoadU(df, yd4);
    const auto vdx = hn::Set(df, dx);
    const auto vacc = hn::LoadU(df, acc_out);
    hn::StoreU(hn::MulAdd(hn::Mul(vdx, vyd), fsum, vacc), df, acc_out);
  } else if (N32 == 8) {
    const hn::Repartition<int64_t, D32> d64;
    const hn::Half<D32> dh32;
    const hn::Rebind<float, decltype(dh32)> dhf;
    const auto t0 = hn::Add(hn::InterleaveLower(d32, v0, v1), hn::InterleaveUpper(d32, v0, v1));
    const auto t1 = hn::Add(hn::InterleaveLower(d32, v2, v3), hn::InterleaveUpper(d32, v2, v3));
    const auto s8 = hn::Add(
        hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
        hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
    const auto fsum = hn::ConvertTo(dhf, hn::Add(hn::LowerHalf(dh32, s8), hn::UpperHalf(dh32, s8)));
    const auto vyd = hn::LoadU(dhf, yd4);
    const auto vdx = hn::Set(dhf, dx);
    const auto vacc = hn::LoadU(dhf, acc_out);
    hn::StoreU(hn::MulAdd(hn::Mul(vdx, vyd), fsum, vacc), dhf, acc_out);
  } else {
    acc_out[0] += dx * yd4[0] * static_cast<float>(hn::ReduceSum(d32, v0));
    acc_out[1] += dx * yd4[1] * static_cast<float>(hn::ReduceSum(d32, v1));
    acc_out[2] += dx * yd4[2] * static_cast<float>(hn::ReduceSum(d32, v2));
    acc_out[3] += dx * yd4[3] * static_cast<float>(hn::ReduceSum(d32, v3));
  }
}

HWY_NOINLINE void KernelQ8_0_2xN(const int8_t* HWY_RESTRICT w0_qs,
                                 const int8_t* HWY_RESTRICT w1_qs,
                                 const ActQ8_0* HWY_RESTRICT b_acts,
                                 float dx0, float dx1,
                                 int n_len,
                                 float* HWY_RESTRICT acc0,
                                 float* HWY_RESTRICT acc1) {
#if HYMT_Q8_USE_DOT32
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(di8);

  if (N8 == 16) {
    const auto w0_lo = hn::LoadU(di8, w0_qs + 0);
    const auto w0_hi = hn::LoadU(di8, w0_qs + 16);
    const auto w1_lo = hn::LoadU(di8, w1_qs + 0);
    const auto w1_hi = hn::LoadU(di8, w1_qs + 16);

    int t = 0;
    for (; t + 4 <= n_len; t += 4) {
      const ActQ8_0& y0 = b_acts[t + 0];
      const ActQ8_0& y1 = b_acts[t + 1];
      const ActQ8_0& y2 = b_acts[t + 2];
      const ActQ8_0& y3 = b_acts[t + 3];
      const auto z = hn::Zero(d32);
      auto a00 = z, a01 = z, a02 = z, a03 = z;
      auto a10 = z, a11 = z, a12 = z, a13 = z;

      auto dot1 = [&](const ActQ8_0& y, auto& r0, auto& r1) {
        const auto vy_lo = hn::LoadU(di8, y.qs + 0);
        const auto vy_hi = hn::LoadU(di8, y.qs + 16);
        r0 = hn::SumOfMulQuadAccumulate(d32, w0_lo, vy_lo, r0);
        r0 = hn::SumOfMulQuadAccumulate(d32, w0_hi, vy_hi, r0);
        r1 = hn::SumOfMulQuadAccumulate(d32, w1_lo, vy_lo, r1);
        r1 = hn::SumOfMulQuadAccumulate(d32, w1_hi, vy_hi, r1);
      };
      dot1(y0, a00, a10);
      dot1(y1, a01, a11);
      dot1(y2, a02, a12);
      dot1(y3, a03, a13);

      HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
      ReduceSum4Q8ToAccF32(d32, a00, a01, a02, a03, dx0, yd4, acc0 + t);
      ReduceSum4Q8ToAccF32(d32, a10, a11, a12, a13, dx1, yd4, acc1 + t);
    }
    for (; t < n_len; ++t) {
      const ActQ8_0& y = b_acts[t];
      auto a0 = hn::Zero(d32);
      auto a1 = hn::Zero(d32);
      const auto vy_lo = hn::LoadU(di8, y.qs + 0);
      const auto vy_hi = hn::LoadU(di8, y.qs + 16);
      a0 = hn::SumOfMulQuadAccumulate(d32, w0_lo, vy_lo, a0);
      a0 = hn::SumOfMulQuadAccumulate(d32, w0_hi, vy_hi, a0);
      a1 = hn::SumOfMulQuadAccumulate(d32, w1_lo, vy_lo, a1);
      a1 = hn::SumOfMulQuadAccumulate(d32, w1_hi, vy_hi, a1);
      acc0[t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, a0));
      acc1[t] += dx1 * y.d * static_cast<float>(hn::ReduceSum(d32, a1));
    }
  } else {
    for (int t = 0; t < n_len; ++t) {
      const ActQ8_0& y = b_acts[t];
      auto a0 = hn::Zero(d32);
      auto a1 = hn::Zero(d32);
      for (size_t i = 0; i < kQk8_0; i += N8) {
        const auto vy = hn::LoadU(di8, y.qs + i);
        a0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, w0_qs + i), vy, a0);
        a1 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8, w1_qs + i), vy, a1);
      }
      acc0[t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, a0));
      acc1[t] += dx1 * y.d * static_cast<float>(hn::ReduceSum(d32, a1));
    }
  }
#else
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);

  if (N16 == 16) {
    const auto w0_lo = hn::PromoteTo(d16, hn::LoadU(di8, w0_qs + 0));
    const auto w0_hi = hn::PromoteTo(d16, hn::LoadU(di8, w0_qs + 16));
    const auto w1_lo = hn::PromoteTo(d16, hn::LoadU(di8, w1_qs + 0));
    const auto w1_hi = hn::PromoteTo(d16, hn::LoadU(di8, w1_qs + 16));

    int t = 0;
    for (; t + 4 <= n_len; t += 4) {
      const ActQ8_0& y0 = b_acts[t + 0];
      const ActQ8_0& y1 = b_acts[t + 1];
      const ActQ8_0& y2 = b_acts[t + 2];
      const ActQ8_0& y3 = b_acts[t + 3];
      auto z = hn::Zero(d32);
      auto a00 = z, a00_1 = z, a01 = z, a01_1 = z, a02 = z, a02_1 = z, a03 = z, a03_1 = z;
      auto a10 = z, a10_1 = z, a11 = z, a11_1 = z, a12 = z, a12_1 = z, a13 = z, a13_1 = z;

      auto dot1 = [&](const ActQ8_0& y, auto& r0, auto& r0_1, auto& r1, auto& r1_1) {
        const auto vy_lo = hn::PromoteTo(d16, hn::LoadU(di8, y.qs + 0));
        const auto vy_hi = hn::PromoteTo(d16, hn::LoadU(di8, y.qs + 16));
        r0 = hn::ReorderWidenMulAccumulate(d32, w0_lo, vy_lo, r0, r0_1);
        r0 = hn::ReorderWidenMulAccumulate(d32, w0_hi, vy_hi, r0, r0_1);
        r1 = hn::ReorderWidenMulAccumulate(d32, w1_lo, vy_lo, r1, r1_1);
        r1 = hn::ReorderWidenMulAccumulate(d32, w1_hi, vy_hi, r1, r1_1);
      };
      dot1(y0, a00, a00_1, a10, a10_1);
      dot1(y1, a01, a01_1, a11, a11_1);
      dot1(y2, a02, a02_1, a12, a12_1);
      dot1(y3, a03, a03_1, a13, a13_1);

      HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
      ReduceSum4Q8ToAccF32(d32, hn::Add(a00, a00_1), hn::Add(a01, a01_1),
                           hn::Add(a02, a02_1), hn::Add(a03, a03_1), dx0, yd4, acc0 + t);
      ReduceSum4Q8ToAccF32(d32, hn::Add(a10, a10_1), hn::Add(a11, a11_1),
                           hn::Add(a12, a12_1), hn::Add(a13, a13_1), dx1, yd4, acc1 + t);
    }
    for (; t < n_len; ++t) {
      const ActQ8_0& y = b_acts[t];
      auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
      auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
      const auto vy_lo = hn::PromoteTo(d16, hn::LoadU(di8, y.qs + 0));
      const auto vy_hi = hn::PromoteTo(d16, hn::LoadU(di8, y.qs + 16));
      a0 = hn::ReorderWidenMulAccumulate(d32, w0_lo, vy_lo, a0, a0_1);
      a0 = hn::ReorderWidenMulAccumulate(d32, w0_hi, vy_hi, a0, a0_1);
      a1 = hn::ReorderWidenMulAccumulate(d32, w1_lo, vy_lo, a1, a1_1);
      a1 = hn::ReorderWidenMulAccumulate(d32, w1_hi, vy_hi, a1, a1_1);
      acc0[t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
      acc1[t] += dx1 * y.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)));
    }
  } else {
    HWY_ALIGN int16_t uw0[kQk8_0];
    HWY_ALIGN int16_t uw1[kQk8_0];
    for (size_t i = 0; i < kQk8_0; i += N16) {
      hn::StoreU(hn::PromoteTo(d16, hn::LoadU(di8, w0_qs + i)), d16, uw0 + i);
      hn::StoreU(hn::PromoteTo(d16, hn::LoadU(di8, w1_qs + i)), d16, uw1 + i);
    }
    for (int t = 0; t < n_len; ++t) {
      const ActQ8_0& y = b_acts[t];
      auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
      auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
      for (size_t i = 0; i < kQk8_0; i += N16) {
        const auto vy = hn::PromoteTo(d16, hn::LoadU(di8, y.qs + i));
        a0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, uw0 + i), vy, a0, a0_1);
        a1 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, uw1 + i), vy, a1, a1_1);
      }
      acc0[t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
      acc1[t] += dx1 * y.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)));
    }
  }
#endif
}

#endif  // HWY_TARGET != HWY_SCALAR

// L1-tiled 2D batched Q8_0 GEMM (supports any batch >= 1 with block-major packed ActQ8_0[nb][batch]):
// - Promotes 2 weight rows' 32 int8 weights to int16 ONCE and keeps them in registers across all 64 tokens!
// - Isolated zero-spill 2x4 microkernel + vectorized 4-way horizontal reduction
void MatMulBatchQ8_0Impl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                         const uint8_t* q_inputs, size_t /*q_stride*/, int batch,
                         int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQk8_0;
  const auto* acts = reinterpret_cast<const ActQ8_0*>(q_inputs);
  constexpr size_t kMTile = 16;
  constexpr int kNTile = 32;

#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
#if !HYMT_Q8_USE_DOT32
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);
#endif

  HWY_ALIGN float acc[kMTile][kNTile];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (size_t mr = 0; mr < m_len; ++mr) {
        for (int t = 0; t < n_len; ++t) acc[mr][t] = 0.0f;
      }

      for (int b = 0; b < nb; ++b) {
        const ActQ8_0* b_acts = acts + static_cast<size_t>(b) * static_cast<size_t>(batch) + t0;

        size_t mr = 0;
        for (; mr + 2 <= m_len; mr += 2) {
          const auto& blk0 =
              reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r0 + mr + 0) * row_bytes)[b];
          const auto& blk1 =
              reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r0 + mr + 1) * row_bytes)[b];
          KernelQ8_0_2xN(blk0.qs, blk1.qs, b_acts,
                         Fp16ToFp32(blk0.d), Fp16ToFp32(blk1.d),
                         n_len, acc[mr + 0], acc[mr + 1]);
        }

        for (; mr < m_len; ++mr) {
          const auto& blk0 =
              reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r0 + mr) * row_bytes)[b];
          const float dx0 = Fp16ToFp32(blk0.d);
#if HYMT_Q8_USE_DOT32
          const hn::Repartition<int8_t, decltype(d32)> di8_full;
          const size_t N8 = hn::Lanes(di8_full);
          for (int t = 0; t < n_len; ++t) {
            const ActQ8_0& y = b_acts[t];
            auto a0 = hn::Zero(d32);
            for (size_t i = 0; i < kQk8_0; i += N8) {
              a0 = hn::SumOfMulQuadAccumulate(d32, hn::LoadU(di8_full, blk0.qs + i),
                                              hn::LoadU(di8_full, y.qs + i), a0);
            }
            acc[mr][t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, a0));
          }
#else
          HWY_ALIGN int16_t uw0[kQk8_0];
          for (size_t i = 0; i < kQk8_0; i += N16) {
            hn::StoreU(hn::PromoteTo(d16, hn::LoadU(di8, blk0.qs + i)), d16, uw0 + i);
          }
          for (int t = 0; t < n_len; ++t) {
            const ActQ8_0& y = b_acts[t];
            auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
            for (size_t i = 0; i < kQk8_0; i += N16) {
              a0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, uw0 + i),
                                                 hn::PromoteTo(d16, hn::LoadU(di8, y.qs + i)), a0, a0_1);
            }
            acc[mr][t] += dx0 * y.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
          }
#endif
        }
      }

      for (int t = 0; t < n_len; ++t) {
        float* yt = y_out + static_cast<size_t>(t0 + t) * y_stride + r0;
        for (size_t mr = 0; mr < m_len; ++mr) {
          yt[mr] = acc[mr][t];
        }
      }
    }
  }
#else
  for (size_t r = 0; r < num_rows; ++r) {
    const auto* x = reinterpret_cast<const BlockQ8_0*>(rows_ptr + r * row_bytes);
    for (int t = 0; t < batch; ++t) {
      float sumf = 0.0f;
      for (int b = 0; b < nb; ++b) {
        const ActQ8_0& y = acts[static_cast<size_t>(b) * batch + t];
        int32_t isum = 0;
        for (int i = 0; i < kQk8_0; ++i) {
          isum += static_cast<int32_t>(x[b].qs[i]) * static_cast<int32_t>(y.qs[i]);
        }
        sumf += Fp16ToFp32(x[b].d) * y.d * static_cast<float>(isum);
      }
      y_out[static_cast<size_t>(t) * y_stride + r] = sumf;
    }
  }
#endif
}

#undef HYMT_Q8_USE_DOT32

}  // namespace HWY_NAMESPACE
}  // namespace kernels
}  // namespace hymt
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hymt {
namespace kernels {

HWY_EXPORT(MatVecRowsQ8_0Impl);
HWY_EXPORT(MatMulBatchQ8_0Impl);

void MatVecRowsQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ8_0Impl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const uint8_t* q_inputs, size_t q_stride, int batch,
                     int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ8_0Impl)(rows_ptr, row_bytes, num_rows,
                                            q_inputs, q_stride, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
