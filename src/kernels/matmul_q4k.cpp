#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q4k.cpp"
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
#if !HWY_ARCH_X86 || (HWY_TARGET <= HWY_AVX3_DL)
#define HYMT_USE_DOT32 1
#else
#define HYMT_USE_DOT32 0
#endif

#if HYMT_USE_DOT32
template <class D32, class VU8, class VI8, class V32>
HWY_INLINE V32 DotPos8xI8Acc(D32 d32, VU8 q_u8, VI8 x_i8, V32 acc) {
#if HWY_ARCH_X86
  return hn::SumOfMulQuadAccumulate(d32, q_u8, x_i8, acc);
#else
  const hn::Repartition<int8_t, D32> di8;
  return hn::SumOfMulQuadAccumulate(d32, hn::BitCast(di8, q_u8), x_i8, acc);
#endif
}
#endif
#endif  // HWY_TARGET != HWY_SCALAR

HWY_INLINE void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

HWY_INLINE float DotRow1Q4K(const BlockQ4K* x, const BlockQ8K* y, int nb) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float d = y[b].d * Fp16ToFp32(x[b].d);
    const float dmin = y[b].d * Fp16ToFp32(x[b].dmin);
    const uint8_t* q4 = x[b].qs;
    const int8_t* q8 = y[b].qs;

    int32_t sum_min = 0;
#if HYMT_USE_DOT32
    auto bacc = hn::Zero(d32);
    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
      GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
      sum_min += static_cast<int32_t>(m1) * (y[b].bsums[4 * j + 0] + y[b].bsums[4 * j + 1]) +
                 static_cast<int32_t>(m2) * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);

      auto s1 = hn::Zero(d32);
      auto s2 = hn::Zero(d32);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vq4 = hn::LoadU(du8, q4 + l);
        const auto vlo = hn::And(vq4, v0f);
        const auto vhi = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f);
        s1 = DotPos8xI8Acc(d32, vlo, hn::LoadU(di8, q8 + l), s1);
        s2 = DotPos8xI8Acc(d32, vhi, hn::LoadU(di8, q8 + 32 + l), s2);
      }
      bacc = hn::MulAdd(s1, hn::Set(d32, static_cast<int32_t>(sc1)), bacc);
      bacc = hn::MulAdd(s2, hn::Set(d32, static_cast<int32_t>(sc2)), bacc);
      q4 += 32;
      q8 += 64;
    }
    const int32_t sum_val = hn::ReduceSum(d32, bacc);
#else
    auto bacc0 = hn::Zero(d32);
    auto bacc1 = hn::Zero(d32);

    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
      GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
      sum_min += static_cast<int32_t>(m1) * (y[b].bsums[4 * j + 0] + y[b].bsums[4 * j + 1]) +
                 static_cast<int32_t>(m2) * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);

      const auto vsc1 = hn::Set(d16, static_cast<int16_t>(sc1));
      const auto vsc2 = hn::Set(d16, static_cast<int16_t>(sc2));

      for (size_t l = 0; l < 32; l += N8) {
        const auto vq4 = hn::LoadU(du8, q4 + l);
        const auto vlo = hn::And(vq4, v0f);
        const auto vhi = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f);
        const auto p1 = hn::SatWidenMulPairwiseAdd(d16, vlo, hn::LoadU(di8, q8 + l));
        const auto p2 = hn::SatWidenMulPairwiseAdd(d16, vhi, hn::LoadU(di8, q8 + 32 + l));
        bacc0 = hn::ReorderWidenMulAccumulate(d32, p1, vsc1, bacc0, bacc1);
        bacc0 = hn::ReorderWidenMulAccumulate(d32, p2, vsc2, bacc0, bacc1);
      }
      q4 += 32;
      q8 += 64;
    }
    const int32_t sum_val = hn::ReduceSum(d32, hn::Add(bacc0, bacc1));
#endif
    sumf += d * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min);
  }
  return sumf;
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float d = y[b].d * Fp16ToFp32(x[b].d);
    const float dmin = y[b].d * Fp16ToFp32(x[b].dmin);
    const uint8_t* q4 = x[b].qs;
    const int8_t* q8 = y[b].qs;
    int32_t sum_min = 0, sum_val = 0;
    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
      GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
      sum_min += static_cast<int32_t>(m1) * (y[b].bsums[4 * j + 0] + y[b].bsums[4 * j + 1]) +
                 static_cast<int32_t>(m2) * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);
      int32_t s1 = 0, s2 = 0;
      for (int l = 0; l < 32; ++l) {
        s1 += static_cast<int32_t>(q4[l] & 0x0F) * static_cast<int32_t>(q8[l]);
        s2 += static_cast<int32_t>(q4[l] >> 4) * static_cast<int32_t>(q8[32 + l]);
      }
      sum_val += static_cast<int32_t>(sc1) * s1 + static_cast<int32_t>(sc2) * s2;
      q4 += 32;
      q8 += 64;
    }
    sumf += d * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min);
  }
  return sumf;
#endif
}

// 4-row microkernel for Q4_K using vpmaddubsw + vpmaddwd (zero register spill on AVX2!)
HWY_INLINE void DotRow4Q4K(const BlockQ4K* r0,
                           const BlockQ4K* r1,
                           const BlockQ4K* r2,
                           const BlockQ4K* r3,
                           const BlockQ8K* y,
                           int nb,
                           float* y_out) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    const int8_t* q8_base = y[b].qs;
    const int16_t* bsums = y[b].bsums;

    int32_t smin0 = 0, smin1 = 0, smin2 = 0, smin3 = 0;
#if HYMT_USE_DOT32
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32);
    auto a3 = hn::Zero(d32);

    for (int j = 0; j < 4; ++j) {
      const int8_t* q8 = q8_base + j * 64;
      const int32_t bs_lo = bsums[4 * j + 0] + bsums[4 * j + 1];
      const int32_t bs_hi = bsums[4 * j + 2] + bsums[4 * j + 3];

      uint8_t sc1_0, m1_0, sc2_0, m2_0;
      uint8_t sc1_1, m1_1, sc2_1, m2_1;
      uint8_t sc1_2, m1_2, sc2_2, m2_2;
      uint8_t sc1_3, m1_3, sc2_3, m2_3;
      GetScaleMinK4(2 * j + 0, r0[b].scales, sc1_0, m1_0);
      GetScaleMinK4(2 * j + 1, r0[b].scales, sc2_0, m2_0);
      GetScaleMinK4(2 * j + 0, r1[b].scales, sc1_1, m1_1);
      GetScaleMinK4(2 * j + 1, r1[b].scales, sc2_1, m2_1);
      GetScaleMinK4(2 * j + 0, r2[b].scales, sc1_2, m1_2);
      GetScaleMinK4(2 * j + 1, r2[b].scales, sc2_2, m2_2);
      GetScaleMinK4(2 * j + 0, r3[b].scales, sc1_3, m1_3);
      GetScaleMinK4(2 * j + 1, r3[b].scales, sc2_3, m2_3);

      smin0 += static_cast<int32_t>(m1_0) * bs_lo + static_cast<int32_t>(m2_0) * bs_hi;
      smin1 += static_cast<int32_t>(m1_1) * bs_lo + static_cast<int32_t>(m2_1) * bs_hi;
      smin2 += static_cast<int32_t>(m1_2) * bs_lo + static_cast<int32_t>(m2_2) * bs_hi;
      smin3 += static_cast<int32_t>(m1_3) * bs_lo + static_cast<int32_t>(m2_3) * bs_hi;

      const uint8_t* q4_0 = r0[b].qs + j * 32;
      const uint8_t* q4_1 = r1[b].qs + j * 32;
      const uint8_t* q4_2 = r2[b].qs + j * 32;
      const uint8_t* q4_3 = r3[b].qs + j * 32;

      auto s1_0 = hn::Zero(d32), s2_0 = hn::Zero(d32);
      auto s1_1 = hn::Zero(d32), s2_1 = hn::Zero(d32);
      auto s1_2 = hn::Zero(d32), s2_2 = hn::Zero(d32);
      auto s1_3 = hn::Zero(d32), s2_3 = hn::Zero(d32);

      for (size_t l = 0; l < 32; l += N8) {
        const auto vx1 = hn::LoadU(di8, q8 + l);
        const auto vx2 = hn::LoadU(di8, q8 + 32 + l);

        auto dot_row = [&](const uint8_t* q4p, auto& s1, auto& s2) {
          const auto vq4 = hn::LoadU(du8, q4p + l);
          const auto vlo = hn::And(vq4, v0f);
          const auto vhi = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f);
          s1 = DotPos8xI8Acc(d32, vlo, vx1, s1);
          s2 = DotPos8xI8Acc(d32, vhi, vx2, s2);
        };

        dot_row(q4_0, s1_0, s2_0);
        dot_row(q4_1, s1_1, s2_1);
        dot_row(q4_2, s1_2, s2_2);
        dot_row(q4_3, s1_3, s2_3);
      }

      a0 = hn::MulAdd(s1_0, hn::Set(d32, static_cast<int32_t>(sc1_0)), a0);
      a0 = hn::MulAdd(s2_0, hn::Set(d32, static_cast<int32_t>(sc2_0)), a0);
      a1 = hn::MulAdd(s1_1, hn::Set(d32, static_cast<int32_t>(sc1_1)), a1);
      a1 = hn::MulAdd(s2_1, hn::Set(d32, static_cast<int32_t>(sc2_1)), a1);
      a2 = hn::MulAdd(s1_2, hn::Set(d32, static_cast<int32_t>(sc1_2)), a2);
      a2 = hn::MulAdd(s2_2, hn::Set(d32, static_cast<int32_t>(sc2_2)), a2);
      a3 = hn::MulAdd(s1_3, hn::Set(d32, static_cast<int32_t>(sc1_3)), a3);
      a3 = hn::MulAdd(s2_3, hn::Set(d32, static_cast<int32_t>(sc2_3)), a3);
    }

    tot0 += yd * (Fp16ToFp32(r0[b].d) * static_cast<float>(hn::ReduceSum(d32, a0)) - Fp16ToFp32(r0[b].dmin) * static_cast<float>(smin0));
    tot1 += yd * (Fp16ToFp32(r1[b].d) * static_cast<float>(hn::ReduceSum(d32, a1)) - Fp16ToFp32(r1[b].dmin) * static_cast<float>(smin1));
    tot2 += yd * (Fp16ToFp32(r2[b].d) * static_cast<float>(hn::ReduceSum(d32, a2)) - Fp16ToFp32(r2[b].dmin) * static_cast<float>(smin2));
    tot3 += yd * (Fp16ToFp32(r3[b].d) * static_cast<float>(hn::ReduceSum(d32, a3)) - Fp16ToFp32(r3[b].dmin) * static_cast<float>(smin3));
#else
    auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
    auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
    auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);

    for (int j = 0; j < 4; ++j) {
      const int8_t* q8 = q8_base + j * 64;
      const int32_t bs_lo = bsums[4 * j + 0] + bsums[4 * j + 1];
      const int32_t bs_hi = bsums[4 * j + 2] + bsums[4 * j + 3];

      uint8_t sc1_0, m1_0, sc2_0, m2_0;
      uint8_t sc1_1, m1_1, sc2_1, m2_1;
      uint8_t sc1_2, m1_2, sc2_2, m2_2;
      uint8_t sc1_3, m1_3, sc2_3, m2_3;
      GetScaleMinK4(2 * j + 0, r0[b].scales, sc1_0, m1_0);
      GetScaleMinK4(2 * j + 1, r0[b].scales, sc2_0, m2_0);
      GetScaleMinK4(2 * j + 0, r1[b].scales, sc1_1, m1_1);
      GetScaleMinK4(2 * j + 1, r1[b].scales, sc2_1, m2_1);
      GetScaleMinK4(2 * j + 0, r2[b].scales, sc1_2, m1_2);
      GetScaleMinK4(2 * j + 1, r2[b].scales, sc2_2, m2_2);
      GetScaleMinK4(2 * j + 0, r3[b].scales, sc1_3, m1_3);
      GetScaleMinK4(2 * j + 1, r3[b].scales, sc2_3, m2_3);

      smin0 += static_cast<int32_t>(m1_0) * bs_lo + static_cast<int32_t>(m2_0) * bs_hi;
      smin1 += static_cast<int32_t>(m1_1) * bs_lo + static_cast<int32_t>(m2_1) * bs_hi;
      smin2 += static_cast<int32_t>(m1_2) * bs_lo + static_cast<int32_t>(m2_2) * bs_hi;
      smin3 += static_cast<int32_t>(m1_3) * bs_lo + static_cast<int32_t>(m2_3) * bs_hi;

      const uint8_t* q4_0 = r0[b].qs + j * 32;
      const uint8_t* q4_1 = r1[b].qs + j * 32;
      const uint8_t* q4_2 = r2[b].qs + j * 32;
      const uint8_t* q4_3 = r3[b].qs + j * 32;

      for (size_t l = 0; l < 32; l += N8) {
        const auto vx1 = hn::LoadU(di8, q8 + l);
        const auto vx2 = hn::LoadU(di8, q8 + 32 + l);

        auto dot_row = [&](const uint8_t* q4p, uint8_t sc1, uint8_t sc2, auto& acc0, auto& acc1) {
          const auto vq4 = hn::LoadU(du8, q4p + l);
          const auto vlo = hn::And(vq4, v0f);
          const auto vhi = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f);
          acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vlo, vx1),
                                               hn::Set(d16, static_cast<int16_t>(sc1)), acc0, acc1);
          acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vhi, vx2),
                                               hn::Set(d16, static_cast<int16_t>(sc2)), acc0, acc1);
        };

        dot_row(q4_0, sc1_0, sc2_0, a0, a0_1);
        dot_row(q4_1, sc1_1, sc2_1, a1, a1_1);
        dot_row(q4_2, sc1_2, sc2_2, a2, a2_1);
        dot_row(q4_3, sc1_3, sc2_3, a3, a3_1);
      }
    }

    tot0 += yd * (Fp16ToFp32(r0[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1))) - Fp16ToFp32(r0[b].dmin) * static_cast<float>(smin0));
    tot1 += yd * (Fp16ToFp32(r1[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1))) - Fp16ToFp32(r1[b].dmin) * static_cast<float>(smin1));
    tot2 += yd * (Fp16ToFp32(r2[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1))) - Fp16ToFp32(r2[b].dmin) * static_cast<float>(smin2));
    tot3 += yd * (Fp16ToFp32(r3[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1))) - Fp16ToFp32(r3[b].dmin) * static_cast<float>(smin3));
#endif
  }
  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#else
  y_out[0] = DotRow1Q4K(r0, y, nb);
  y_out[1] = DotRow1Q4K(r1, y, nb);
  y_out[2] = DotRow1Q4K(r2, y, nb);
  y_out[3] = DotRow1Q4K(r3, y, nb);
#endif
}

void MatVecRowsQ4KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                       const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQkK;
  const auto* y = static_cast<const BlockQ8K*>(q_input);
  size_t r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    DotRow4Q4K(reinterpret_cast<const BlockQ4K*>(rows_ptr + (r + 0) * row_bytes),
               reinterpret_cast<const BlockQ4K*>(rows_ptr + (r + 1) * row_bytes),
               reinterpret_cast<const BlockQ4K*>(rows_ptr + (r + 2) * row_bytes),
               reinterpret_cast<const BlockQ4K*>(rows_ptr + (r + 3) * row_bytes),
               y, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q4K(reinterpret_cast<const BlockQ4K*>(rows_ptr + r * row_bytes), y, nb);
  }
}

#if HWY_TARGET != HWY_SCALAR

template <class D32, class V32>
HWY_INLINE hn::Vec<hn::Half<D32>> Hsum4I32x8(D32 d32, V32 x0, V32 x1, V32 x2, V32 x3) {
  const hn::Repartition<int64_t, D32> d64;
  const hn::Half<D32> dh32;
  const auto t0 = hn::Add(hn::InterleaveLower(d32, x0, x1), hn::InterleaveUpper(d32, x0, x1));
  const auto t1 = hn::Add(hn::InterleaveLower(d32, x2, x3), hn::InterleaveUpper(d32, x2, x3));
  const auto s8 = hn::Add(
      hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
      hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
  return hn::Add(hn::LowerHalf(dh32, s8), hn::UpperHalf(dh32, s8));
}

template <class D32, class V32>
HWY_INLINE V32 Hsum4I32x4(D32 d32, V32 x0, V32 x1, V32 x2, V32 x3) {
  const hn::Repartition<int64_t, D32> d64;
  const auto t0 = hn::Add(hn::InterleaveLower(d32, x0, x1), hn::InterleaveUpper(d32, x0, x1));
  const auto t1 = hn::Add(hn::InterleaveLower(d32, x2, x3), hn::InterleaveUpper(d32, x2, x3));
  return hn::Add(
      hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
      hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
}

template <class D32, class V32>
HWY_INLINE void ReduceSum4PairToAccF32(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3,
                                       V32 m0, V32 m1, V32 m2, V32 m3,
                                       float dx, float dmin,
                                       const float* yd4, float* acc_out) {
  const size_t N32 = hn::Lanes(d32);
  if (N32 == 4) {
    const hn::Rebind<float, D32> df;
    const auto fval = hn::ConvertTo(df, Hsum4I32x4(d32, v0, v1, v2, v3));
    const auto fmin = hn::ConvertTo(df, Hsum4I32x4(d32, m0, m1, m2, m3));
    const auto vyd = hn::LoadU(df, yd4);
    const auto vdx = hn::Set(df, dx);
    const auto vdmin = hn::Set(df, dmin);
    const auto vacc = hn::LoadU(df, acc_out);
    hn::StoreU(hn::MulAdd(vyd, hn::NegMulAdd(vdmin, fmin, hn::Mul(vdx, fval)), vacc), df, acc_out);
  } else if (N32 == 8) {
    const hn::Half<D32> dh32;
    const hn::Rebind<float, decltype(dh32)> dhf;
    const auto fval = hn::ConvertTo(dhf, Hsum4I32x8(d32, v0, v1, v2, v3));
    const auto fmin = hn::ConvertTo(dhf, Hsum4I32x8(d32, m0, m1, m2, m3));
    const auto vyd = hn::LoadU(dhf, yd4);
    const auto vdx = hn::Set(dhf, dx);
    const auto vdmin = hn::Set(dhf, dmin);
    const auto vacc = hn::LoadU(dhf, acc_out);
    hn::StoreU(hn::MulAdd(vyd, hn::NegMulAdd(vdmin, fmin, hn::Mul(vdx, fval)), vacc), dhf, acc_out);
  } else {
    acc_out[0] += yd4[0] * (dx * static_cast<float>(hn::ReduceSum(d32, v0)) - dmin * static_cast<float>(hn::ReduceSum(d32, m0)));
    acc_out[1] += yd4[1] * (dx * static_cast<float>(hn::ReduceSum(d32, v1)) - dmin * static_cast<float>(hn::ReduceSum(d32, m1)));
    acc_out[2] += yd4[2] * (dx * static_cast<float>(hn::ReduceSum(d32, v2)) - dmin * static_cast<float>(hn::ReduceSum(d32, m2)));
    acc_out[3] += yd4[3] * (dx * static_cast<float>(hn::ReduceSum(d32, v3)) - dmin * static_cast<float>(hn::ReduceSum(d32, m3)));
  }
}

// Isolated zero-spill 2x4 microkernel for Q4_K: keeps loop rolled over s=0..7 so Clang
// never hoists 16 scales + 16 weight vectors into registers and never spills accumulators!
HWY_NOINLINE void KernelQ4K_2xN(const uint8_t* HWY_RESTRICT uq0,
                                const uint8_t* HWY_RESTRICT uq1,
                                const int16_t* HWY_RESTRICT usc0,
                                const int16_t* HWY_RESTRICT usc1,
                                const int16_t* HWY_RESTRICT um0,
                                const int16_t* HWY_RESTRICT um1,
                                const BlockQ8K* HWY_RESTRICT b_acts,
                                float dx0, float dmin0,
                                float dx1, float dmin1,
                                int n_len,
                                float* HWY_RESTRICT acc0,
                                float* HWY_RESTRICT acc1) {
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);
  const size_t N16 = hn::Lanes(d16);

  auto dot_m = [&](const int16_t* um, const int16_t* bsums) {
    auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, um + i),
                                         hn::LoadU(d16, bsums + i), c0, c1);
    }
    return hn::Add(c0, c1);
  };

#if HYMT_USE_DOT32
  int t = 0;
  for (; t + 4 <= n_len; t += 4) {
    const BlockQ8K& y0 = b_acts[t + 0];
    const BlockQ8K& y1 = b_acts[t + 1];
    const BlockQ8K& y2 = b_acts[t + 2];
    const BlockQ8K& y3 = b_acts[t + 3];

    auto a00 = hn::Zero(d32), a01 = hn::Zero(d32), a02 = hn::Zero(d32), a03 = hn::Zero(d32);
    auto a10 = hn::Zero(d32), a11 = hn::Zero(d32), a12 = hn::Zero(d32), a13 = hn::Zero(d32);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int s = 0; s < 8; ++s) {
      const auto vsc0 = hn::Set(d32, static_cast<int32_t>(usc0[s]));
      const auto vsc1 = hn::Set(d32, static_cast<int32_t>(usc1[s]));
      const int off = s * 32;
      auto p00 = hn::Zero(d32), p01 = hn::Zero(d32), p02 = hn::Zero(d32), p03 = hn::Zero(d32);
      auto p10 = hn::Zero(d32), p11 = hn::Zero(d32), p12 = hn::Zero(d32), p13 = hn::Zero(d32);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vw0 = hn::LoadU(du8, uq0 + off + l);
        const auto vw1 = hn::LoadU(du8, uq1 + off + l);

        const auto vx0 = hn::LoadU(di8, y0.qs + off + l);
        p00 = DotPos8xI8Acc(d32, vw0, vx0, p00);
        p10 = DotPos8xI8Acc(d32, vw1, vx0, p10);

        const auto vx1 = hn::LoadU(di8, y1.qs + off + l);
        p01 = DotPos8xI8Acc(d32, vw0, vx1, p01);
        p11 = DotPos8xI8Acc(d32, vw1, vx1, p11);

        const auto vx2 = hn::LoadU(di8, y2.qs + off + l);
        p02 = DotPos8xI8Acc(d32, vw0, vx2, p02);
        p12 = DotPos8xI8Acc(d32, vw1, vx2, p12);

        const auto vx3 = hn::LoadU(di8, y3.qs + off + l);
        p03 = DotPos8xI8Acc(d32, vw0, vx3, p03);
        p13 = DotPos8xI8Acc(d32, vw1, vx3, p13);
      }
      a00 = hn::MulAdd(p00, vsc0, a00);
      a01 = hn::MulAdd(p01, vsc0, a01);
      a02 = hn::MulAdd(p02, vsc0, a02);
      a03 = hn::MulAdd(p03, vsc0, a03);
      a10 = hn::MulAdd(p10, vsc1, a10);
      a11 = hn::MulAdd(p11, vsc1, a11);
      a12 = hn::MulAdd(p12, vsc1, a12);
      a13 = hn::MulAdd(p13, vsc1, a13);
    }

    HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
    ReduceSum4PairToAccF32(d32, a00, a01, a02, a03,
                           dot_m(um0, y0.bsums), dot_m(um0, y1.bsums),
                           dot_m(um0, y2.bsums), dot_m(um0, y3.bsums),
                           dx0, dmin0, yd4, acc0 + t);
    ReduceSum4PairToAccF32(d32, a10, a11, a12, a13,
                           dot_m(um1, y0.bsums), dot_m(um1, y1.bsums),
                           dot_m(um1, y2.bsums), dot_m(um1, y3.bsums),
                           dx1, dmin1, yd4, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const BlockQ8K& yt = b_acts[t];
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    for (int s = 0; s < 8; ++s) {
      const int off = s * 32;
      auto p0 = hn::Zero(d32);
      auto p1 = hn::Zero(d32);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vx = hn::LoadU(di8, yt.qs + off + l);
        p0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off + l), vx, p0);
        p1 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + off + l), vx, p1);
      }
      a0 = hn::MulAdd(p0, hn::Set(d32, static_cast<int32_t>(usc0[s])), a0);
      a1 = hn::MulAdd(p1, hn::Set(d32, static_cast<int32_t>(usc1[s])), a1);
    }
    acc0[t] += yt.d * (dx0 * static_cast<float>(hn::ReduceSum(d32, a0)) - dmin0 * static_cast<float>(hn::ReduceSum(d32, dot_m(um0, yt.bsums))));
    acc1[t] += yt.d * (dx1 * static_cast<float>(hn::ReduceSum(d32, a1)) - dmin1 * static_cast<float>(hn::ReduceSum(d32, dot_m(um1, yt.bsums))));
  }
#else
  int t = 0;
  for (; t + 4 <= n_len; t += 4) {
    const BlockQ8K& y0 = b_acts[t + 0];
    const BlockQ8K& y1 = b_acts[t + 1];
    const BlockQ8K& y2 = b_acts[t + 2];
    const BlockQ8K& y3 = b_acts[t + 3];

    auto a00 = hn::Zero(d32), a00_1 = hn::Zero(d32);
    auto a01 = hn::Zero(d32), a01_1 = hn::Zero(d32);
    auto a02 = hn::Zero(d32), a02_1 = hn::Zero(d32);
    auto a03 = hn::Zero(d32), a03_1 = hn::Zero(d32);
    auto a10 = hn::Zero(d32), a10_1 = hn::Zero(d32);
    auto a11 = hn::Zero(d32), a11_1 = hn::Zero(d32);
    auto a12 = hn::Zero(d32), a12_1 = hn::Zero(d32);
    auto a13 = hn::Zero(d32), a13_1 = hn::Zero(d32);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (int s = 0; s < 8; ++s) {
      const auto vsc0 = hn::Set(d16, usc0[s]);
      const auto vsc1 = hn::Set(d16, usc1[s]);
      const int off = s * 32;
      for (size_t l = 0; l < 32; l += N8) {
        const auto vw0 = hn::LoadU(du8, uq0 + off + l);
        const auto vw1 = hn::LoadU(du8, uq1 + off + l);

        const auto vx0 = hn::LoadU(di8, y0.qs + off + l);
        a00 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx0), vsc0, a00, a00_1);
        a10 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx0), vsc1, a10, a10_1);

        const auto vx1 = hn::LoadU(di8, y1.qs + off + l);
        a01 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx1), vsc0, a01, a01_1);
        a11 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx1), vsc1, a11, a11_1);

        const auto vx2 = hn::LoadU(di8, y2.qs + off + l);
        a02 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx2), vsc0, a02, a02_1);
        a12 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx2), vsc1, a12, a12_1);

        const auto vx3 = hn::LoadU(di8, y3.qs + off + l);
        a03 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx3), vsc0, a03, a03_1);
        a13 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx3), vsc1, a13, a13_1);
      }
    }

    HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
    ReduceSum4PairToAccF32(d32, hn::Add(a00, a00_1), hn::Add(a01, a01_1),
                           hn::Add(a02, a02_1), hn::Add(a03, a03_1),
                           dot_m(um0, y0.bsums), dot_m(um0, y1.bsums),
                           dot_m(um0, y2.bsums), dot_m(um0, y3.bsums),
                           dx0, dmin0, yd4, acc0 + t);
    ReduceSum4PairToAccF32(d32, hn::Add(a10, a10_1), hn::Add(a11, a11_1),
                           hn::Add(a12, a12_1), hn::Add(a13, a13_1),
                           dot_m(um1, y0.bsums), dot_m(um1, y1.bsums),
                           dot_m(um1, y2.bsums), dot_m(um1, y3.bsums),
                           dx1, dmin1, yd4, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const BlockQ8K& yt = b_acts[t];
    auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
    auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
    for (int s = 0; s < 8; ++s) {
      const auto vsc0 = hn::Set(d16, usc0[s]);
      const auto vsc1 = hn::Set(d16, usc1[s]);
      const int off = s * 32;
      for (size_t l = 0; l < 32; l += N8) {
        const auto vx = hn::LoadU(di8, yt.qs + off + l);
        a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off + l), vx), vsc0, a0, a0_1);
        a1 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + off + l), vx), vsc1, a1, a1_1);
      }
    }
    acc0[t] += yt.d * (dx0 * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1))) - dmin0 * static_cast<float>(hn::ReduceSum(d32, dot_m(um0, yt.bsums))));
    acc1[t] += yt.d * (dx1 * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1))) - dmin1 * static_cast<float>(hn::ReduceSum(d32, dot_m(um1, yt.bsums))));
  }
#endif
}

#endif  // HWY_TARGET != HWY_SCALAR

// L1-tiled 2D batched Q4_K GEMM (supports any batch >= 1 with block-major packed BlockQ8K[nb][batch]):
// - Unpacks nibbles + scales/mins for each pair of weight rows ONCE per block and reuses across up to 64 tokens
// - Isolated zero-spill 2x4 microkernel + vectorized 4-way horizontal reduction
void MatMulBatchQ4KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const uint8_t* q_inputs, size_t /*q_stride*/, int batch,
                        int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQkK;
  const auto* acts = reinterpret_cast<const BlockQ8K*>(q_inputs);
  constexpr size_t kMTile = 16;
  constexpr int kNTile = 32;

#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const size_t N16 = hn::Lanes(d16);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

  auto unpack_q4k = [&](const BlockQ4K& blk, uint8_t uq[256], int16_t usc[8], int16_t um16[16]) {
    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j + 0, blk.scales, sc1, m1);
      GetScaleMinK4(2 * j + 1, blk.scales, sc2, m2);
      usc[2 * j + 0] = static_cast<int16_t>(sc1);
      usc[2 * j + 1] = static_cast<int16_t>(sc2);
      um16[4 * j + 0] = static_cast<int16_t>(m1);
      um16[4 * j + 1] = static_cast<int16_t>(m1);
      um16[4 * j + 2] = static_cast<int16_t>(m2);
      um16[4 * j + 3] = static_cast<int16_t>(m2);
      const uint8_t* q4 = blk.qs + j * 32;
      uint8_t* dst = uq + j * 64;
      for (size_t l = 0; l < 32; l += N8) {
        const auto vq4 = hn::LoadU(du8, q4 + l);
        hn::StoreU(hn::And(vq4, v0f), du8, dst + l);
        hn::StoreU(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f),
                   du8, dst + 32 + l);
      }
    }
  };

  auto dot_m_bsums = [&](const int16_t* um16, const int16_t* bsums) -> int32_t {
    auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, um16 + i),
                                         hn::LoadU(d16, bsums + i), c0, c1);
    }
    return hn::ReduceSum(d32, hn::Add(c0, c1));
  };

  HWY_ALIGN float acc[kMTile][kNTile];
  HWY_ALIGN uint8_t uq0[256];
  HWY_ALIGN uint8_t uq1[256];
  HWY_ALIGN int16_t usc0[8];
  HWY_ALIGN int16_t usc1[8];
  HWY_ALIGN int16_t um0[16];
  HWY_ALIGN int16_t um1[16];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (size_t mr = 0; mr < m_len; ++mr) {
        for (int t = 0; t < n_len; ++t) acc[mr][t] = 0.0f;
      }

      for (int b = 0; b < nb; ++b) {
        const BlockQ8K* b_acts = acts + static_cast<size_t>(b) * static_cast<size_t>(batch) + t0;

        size_t mr = 0;
        for (; mr + 2 <= m_len; mr += 2) {
          const auto& blk0 =
              reinterpret_cast<const BlockQ4K*>(rows_ptr + (r0 + mr + 0) * row_bytes)[b];
          const auto& blk1 =
              reinterpret_cast<const BlockQ4K*>(rows_ptr + (r0 + mr + 1) * row_bytes)[b];
          unpack_q4k(blk0, uq0, usc0, um0);
          unpack_q4k(blk1, uq1, usc1, um1);
          KernelQ4K_2xN(uq0, uq1, usc0, usc1, um0, um1, b_acts,
                        Fp16ToFp32(blk0.d), Fp16ToFp32(blk0.dmin),
                        Fp16ToFp32(blk1.d), Fp16ToFp32(blk1.dmin),
                        n_len, acc[mr + 0], acc[mr + 1]);
        }

        for (; mr < m_len; ++mr) {
          const auto& blk0 =
              reinterpret_cast<const BlockQ4K*>(rows_ptr + (r0 + mr) * row_bytes)[b];
          const float dx0 = Fp16ToFp32(blk0.d);
          const float dmin0 = Fp16ToFp32(blk0.dmin);
          unpack_q4k(blk0, uq0, usc0, um0);

          for (int t = 0; t < n_len; ++t) {
            const BlockQ8K& yt = b_acts[t];
#if HYMT_USE_DOT32
            auto a0 = hn::Zero(d32);
            for (int s = 0; s < 8; ++s) {
              const int off = s * 32;
              auto p0 = hn::Zero(d32);
              for (size_t l = 0; l < 32; l += N8) {
                p0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off + l), hn::LoadU(di8, yt.qs + off + l), p0);
              }
              a0 = hn::MulAdd(p0, hn::Set(d32, static_cast<int32_t>(usc0[s])), a0);
            }
            acc[mr][t] += yt.d * (dx0 * static_cast<float>(hn::ReduceSum(d32, a0)) - dmin0 * static_cast<float>(dot_m_bsums(um0, yt.bsums)));
#else
            auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
            for (int s = 0; s < 8; ++s) {
              const auto vsc0 = hn::Set(d16, usc0[s]);
              const int off = s * 32;
              for (size_t l = 0; l < 32; l += N8) {
                a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off + l), hn::LoadU(di8, yt.qs + off + l)), vsc0, a0, a0_1);
              }
            }
            acc[mr][t] += yt.d * (dx0 * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1))) - dmin0 * static_cast<float>(dot_m_bsums(um0, yt.bsums)));
#endif
          }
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
    const auto* x = reinterpret_cast<const BlockQ4K*>(rows_ptr + r * row_bytes);
    for (int t = 0; t < batch; ++t) {
      float sumf = 0.0f;
      for (int b = 0; b < nb; ++b) {
        const BlockQ8K& y = acts[static_cast<size_t>(b) * batch + t];
        const float d = y.d * Fp16ToFp32(x[b].d);
        const float dmin = y.d * Fp16ToFp32(x[b].dmin);
        const uint8_t* q4 = x[b].qs;
        const int8_t* q8 = y.qs;
        int32_t sum_min = 0, sum_val = 0;
        for (int j = 0; j < 4; ++j) {
          uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
          GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
          GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
          sum_min += static_cast<int32_t>(m1) * (y.bsums[4 * j + 0] + y.bsums[4 * j + 1]) +
                     static_cast<int32_t>(m2) * (y.bsums[4 * j + 2] + y.bsums[4 * j + 3]);
          int32_t s1 = 0, s2 = 0;
          for (int l = 0; l < 32; ++l) {
            s1 += static_cast<int32_t>(q4[l] & 0x0F) * static_cast<int32_t>(q8[l]);
            s2 += static_cast<int32_t>(q4[l] >> 4) * static_cast<int32_t>(q8[32 + l]);
          }
          sum_val += static_cast<int32_t>(sc1) * s1 + static_cast<int32_t>(sc2) * s2;
          q4 += 32;
          q8 += 64;
        }
        sumf += d * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min);
      }
      y_out[static_cast<size_t>(t) * y_stride + r] = sumf;
    }
  }
#endif
}

#undef HYMT_USE_DOT32

}  // namespace HWY_NAMESPACE
}  // namespace kernels
}  // namespace hymt
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hymt {
namespace kernels {

HWY_EXPORT(MatVecRowsQ4KImpl);
HWY_EXPORT(MatMulBatchQ4KImpl);

void MatVecRowsQ4K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                   const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ4KImpl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ4K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, size_t q_stride, int batch,
                    int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ4KImpl)(rows_ptr, row_bytes, num_rows,
                                           q_inputs, q_stride, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
