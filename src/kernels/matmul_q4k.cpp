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

#include "kernels/common/simd_helpers-inl.h"

HWY_INLINE float DotRow1Q4K(const BlockQ4K* x, const BlockQ8K* y, int nb) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    const float dx = Fp16ToFp32(x[b].d);
    const float dmin = Fp16ToFp32(x[b].dmin);
    const uint8_t* q4 = x[b].qs;
    const int8_t* q8 = y[b].qs;

    int32_t sum_min = 0;
    auto bacc = hn::Zero(d32);
    for (int j = 0; j < 4; ++j) {
      uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
      GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
      sum_min += static_cast<int32_t>(m1) * (y[b].bsums[4 * j + 0] + y[b].bsums[4 * j + 1]) +
                 static_cast<int32_t>(m2) * (y[b].bsums[4 * j + 2] + y[b].bsums[4 * j + 3]);

#if HYMT_USE_DOT32
      auto s1 = hn::Zero(d32);
      auto s2 = hn::Zero(d32);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vq4 = hn::LoadU(du8, q4 + l);
        s1 = DotPos8xI8Acc(d32, hn::And(vq4, v0f), hn::LoadU(di8, q8 + l), s1);
        s2 = DotPos8xI8Acc(d32, hn::ShiftRight<4>(vq4), hn::LoadU(di8, q8 + 32 + l), s2);
      }
      bacc = hn::MulAdd(s1, hn::Set(d32, static_cast<int32_t>(sc1)), bacc);
      bacc = hn::MulAdd(s2, hn::Set(d32, static_cast<int32_t>(sc2)), bacc);
#else
      const auto vsc1 = hn::Set(d16, static_cast<int16_t>(sc1));
      const auto vsc2 = hn::Set(d16, static_cast<int16_t>(sc2));
      for (size_t l = 0; l < 32; l += N8) {
        const auto vq4 = hn::LoadU(du8, q4 + l);
        const auto p1 = hn::SatWidenMulPairwiseAdd(d16, hn::And(vq4, v0f), hn::LoadU(di8, q8 + l));
        const auto p2 = hn::SatWidenMulPairwiseAdd(d16, hn::ShiftRight<4>(vq4), hn::LoadU(di8, q8 + 32 + l));
        bacc = hn::Add(bacc, hn::WidenMulPairwiseAdd(d32, p1, vsc1));
        bacc = hn::Add(bacc, hn::WidenMulPairwiseAdd(d32, p2, vsc2));
      }
#endif
      q4 += 32;
      q8 += 64;
    }
    sumf += yd * (dx * static_cast<float>(hn::ReduceSum(d32, bacc)) - dmin * static_cast<float>(sum_min));
  }
  return sumf;
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    const float dx = Fp16ToFp32(x[b].d);
    const float dmin = Fp16ToFp32(x[b].dmin);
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
    sumf += yd * (dx * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min));
  }
  return sumf;
#endif
}

// 4-row microkernel for Q4_K: single-accumulator WidenMulPairwiseAdd (zero spill on AVX2)
// with batched 4-way int32 reduction.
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
  const hn::FixedTag<float, 4> df4;
  const hn::FixedTag<int32_t, 4> di4;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

  auto vtot = hn::Zero(df4);

  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    const int8_t* q8_base = y[b].qs;
    const int16_t* bsums = y[b].bsums;

    int32_t smin0 = 0, smin1 = 0, smin2 = 0, smin3 = 0;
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

#if HYMT_USE_DOT32
      auto s1_0 = hn::Zero(d32), s2_0 = hn::Zero(d32);
      auto s1_1 = hn::Zero(d32), s2_1 = hn::Zero(d32);
      auto s1_2 = hn::Zero(d32), s2_2 = hn::Zero(d32);
      auto s1_3 = hn::Zero(d32), s2_3 = hn::Zero(d32);

      for (size_t l = 0; l < 32; l += N8) {
        const auto vx1 = hn::LoadU(di8, q8 + l);
        const auto vx2 = hn::LoadU(di8, q8 + 32 + l);

        auto dot_row = [&](const uint8_t* q4p, auto& s1, auto& s2) {
          const auto vq4 = hn::LoadU(du8, q4p + l);
          s1 = DotPos8xI8Acc(d32, hn::And(vq4, v0f), vx1, s1);
          s2 = DotPos8xI8Acc(d32, hn::ShiftRight<4>(vq4), vx2, s2);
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
#else
      for (size_t l = 0; l < 32; l += N8) {
        const auto vx1 = hn::LoadU(di8, q8 + l);
        const auto vx2 = hn::LoadU(di8, q8 + 32 + l);

        auto dot_row = [&](const uint8_t* q4p, uint8_t sc1, uint8_t sc2, auto& acc) {
          const auto vq4 = hn::LoadU(du8, q4p + l);
          acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, hn::And(vq4, v0f), vx1),
                                                     hn::Set(d16, static_cast<int16_t>(sc1))));
          acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, hn::ShiftRight<4>(vq4), vx2),
                                                     hn::Set(d16, static_cast<int16_t>(sc2))));
        };

        dot_row(q4_0, sc1_0, sc2_0, a0);
        dot_row(q4_1, sc1_1, sc2_1, a1);
        dot_row(q4_2, sc1_2, sc2_2, a2);
        dot_row(q4_3, sc1_3, sc2_3, a3);
      }
#endif
    }

    const auto fval = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, a0, a1, a2, a3));
    HWY_ALIGN const int32_t smins[4] = {smin0, smin1, smin2, smin3};
    const auto fmin = hn::ConvertTo(df4, hn::Load(di4, smins));
    const auto vd = Fp16x4ToFp32(df4, r0[b].d, r1[b].d, r2[b].d, r3[b].d);
    const auto vdmin = Fp16x4ToFp32(df4, r0[b].dmin, r1[b].dmin, r2[b].dmin, r3[b].dmin);
    const auto term = hn::NegMulAdd(vdmin, fmin, hn::Mul(vd, fval));
    vtot = hn::MulAdd(hn::Set(df4, yd), term, vtot);
  }
  hn::StoreU(vtot, df4, y_out);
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
HWY_INLINE void ReduceSum4PairToAccF32(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3,
                                       V32 m0, V32 m1, V32 m2, V32 m3,
                                       float dx, float dmin,
                                       const float* yd4, float* acc_out) {
  const hn::FixedTag<float, 4> df4;
  const auto fval = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, v0, v1, v2, v3));
  const auto fmin = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, m0, m1, m2, m3));
  const auto term = hn::NegMulAdd(hn::Set(df4, dmin), fmin, hn::Mul(hn::Set(df4, dx), fval));
  hn::StoreU(hn::MulAdd(hn::LoadU(df4, yd4), term, hn::LoadU(df4, acc_out)), df4, acc_out);
}

// Isolated zero-spill 2x4 microkernel for Q4_K: single-accumulator WidenMulPairwiseAdd on AVX2
// and rolled s=0..7 loop to keep all accumulators in registers.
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
    auto c = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c = hn::Add(c, hn::WidenMulPairwiseAdd(d32, hn::LoadU(d16, um + i),
                                             hn::LoadU(d16, bsums + i)));
    }
    return c;
  };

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
      const int off = s * 32;
#if HYMT_USE_DOT32
      const auto vsc0 = hn::Set(d32, static_cast<int32_t>(usc0[s]));
      const auto vsc1 = hn::Set(d32, static_cast<int32_t>(usc1[s]));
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
#else
      const auto vsc0 = hn::Set(d16, usc0[s]);
      const auto vsc1 = hn::Set(d16, usc1[s]);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vw0 = hn::LoadU(du8, uq0 + off + l);
        const auto vw1 = hn::LoadU(du8, uq1 + off + l);
        const auto vx0 = hn::LoadU(di8, y0.qs + off + l);
        a00 = hn::Add(a00, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx0), vsc0));
        a10 = hn::Add(a10, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx0), vsc1));
        const auto vx1 = hn::LoadU(di8, y1.qs + off + l);
        a01 = hn::Add(a01, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx1), vsc0));
        a11 = hn::Add(a11, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx1), vsc1));
        const auto vx2 = hn::LoadU(di8, y2.qs + off + l);
        a02 = hn::Add(a02, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx2), vsc0));
        a12 = hn::Add(a12, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx2), vsc1));
        const auto vx3 = hn::LoadU(di8, y3.qs + off + l);
        a03 = hn::Add(a03, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx3), vsc0));
        a13 = hn::Add(a13, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx3), vsc1));
      }
#endif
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
#if HYMT_USE_DOT32
      auto p0 = hn::Zero(d32), p1 = hn::Zero(d32);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vx = hn::LoadU(di8, yt.qs + off + l);
        p0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off + l), vx, p0);
        p1 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + off + l), vx, p1);
      }
      a0 = hn::MulAdd(p0, hn::Set(d32, static_cast<int32_t>(usc0[s])), a0);
      a1 = hn::MulAdd(p1, hn::Set(d32, static_cast<int32_t>(usc1[s])), a1);
#else
      const auto vsc0 = hn::Set(d16, usc0[s]);
      const auto vsc1 = hn::Set(d16, usc1[s]);
      for (size_t l = 0; l < 32; l += N8) {
        const auto vx = hn::LoadU(di8, yt.qs + off + l);
        a0 = hn::Add(a0, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off + l), vx), vsc0));
        a1 = hn::Add(a1, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + off + l), vx), vsc1));
      }
#endif
    }
    acc0[t] += yt.d * (dx0 * static_cast<float>(hn::ReduceSum(d32, a0)) -
                       dmin0 * static_cast<float>(hn::ReduceSum(d32, dot_m(um0, yt.bsums))));
    acc1[t] += yt.d * (dx1 * static_cast<float>(hn::ReduceSum(d32, a1)) -
                       dmin1 * static_cast<float>(hn::ReduceSum(d32, dot_m(um1, yt.bsums))));
  }
}

#endif  // HWY_TARGET != HWY_SCALAR

// L1-tiled 2D batched Q4_K GEMM (supports any batch >= 1 with block-major packed BlockQ8K[nb][batch]):
// - Unpacks nibbles + scales/mins for each 16-row strip ONCE per block across up to 256 tokens
// - Streams activations in L1D-resident 32-token strips through zero-spill 2x4 microkernel
void MatMulBatchQ4KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const uint8_t* q_inputs, size_t /*q_stride*/, int batch,
                        int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQkK;
  const auto* acts = reinterpret_cast<const BlockQ8K*>(q_inputs);
  constexpr size_t kMTile = 16;
  constexpr int kNTile = 256;
  constexpr int kNSub = 32;

#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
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
        hn::StoreU(hn::ShiftRight<4>(vq4), du8, dst + 32 + l);
      }
    }
  };

  auto dot_m_bsums = [&](const int16_t* um16, const int16_t* bsums) -> int32_t {
    auto c = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c = hn::Add(c, hn::WidenMulPairwiseAdd(d32, hn::LoadU(d16, um16 + i),
                                             hn::LoadU(d16, bsums + i)));
    }
    return hn::ReduceSum(d32, c);
  };

  HWY_ALIGN float acc[kMTile][kNTile];
  HWY_ALIGN uint8_t uq[kMTile][256];
  HWY_ALIGN int16_t usc[kMTile][8];
  HWY_ALIGN int16_t um[kMTile][16];
  HWY_ALIGN float dx[kMTile];
  HWY_ALIGN float dmin[kMTile];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (size_t mr = 0; mr < m_len; ++mr) {
        for (int t = 0; t < n_len; ++t) acc[mr][t] = 0.0f;
      }

      for (int b = 0; b < nb; ++b) {
        const BlockQ8K* b_acts_base =
            acts + static_cast<size_t>(b) * static_cast<size_t>(batch) + t0;

        for (size_t mr = 0; mr < m_len; ++mr) {
          const auto& blk =
              reinterpret_cast<const BlockQ4K*>(rows_ptr + (r0 + mr) * row_bytes)[b];
          dx[mr] = Fp16ToFp32(blk.d);
          dmin[mr] = Fp16ToFp32(blk.dmin);
          unpack_q4k(blk, uq[mr], usc[mr], um[mr]);
        }

        for (int ts = 0; ts < n_len; ts += kNSub) {
          const int sub_len = (n_len - ts < kNSub) ? (n_len - ts) : kNSub;
          const BlockQ8K* b_acts = b_acts_base + ts;

          size_t mr = 0;
          for (; mr + 2 <= m_len; mr += 2) {
            KernelQ4K_2xN(uq[mr + 0], uq[mr + 1], usc[mr + 0], usc[mr + 1],
                          um[mr + 0], um[mr + 1], b_acts,
                          dx[mr + 0], dmin[mr + 0], dx[mr + 1], dmin[mr + 1],
                          sub_len, acc[mr + 0] + ts, acc[mr + 1] + ts);
          }

          for (; mr < m_len; ++mr) {
            for (int t = 0; t < sub_len; ++t) {
              const BlockQ8K& yt = b_acts[t];
              auto a0 = hn::Zero(d32);
              for (int s = 0; s < 8; ++s) {
                const int off = s * 32;
#if HYMT_USE_DOT32
                auto p0 = hn::Zero(d32);
                for (size_t l = 0; l < 32; l += N8) {
                  p0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq[mr] + off + l),
                                     hn::LoadU(di8, yt.qs + off + l), p0);
                }
                a0 = hn::MulAdd(p0, hn::Set(d32, static_cast<int32_t>(usc[mr][s])), a0);
#else
                const auto vsc0 = hn::Set(d16, usc[mr][s]);
                for (size_t l = 0; l < 32; l += N8) {
                  a0 = hn::Add(a0, hn::WidenMulPairwiseAdd(
                                       d32, hn::SatWidenMulPairwiseAdd(
                                                d16, hn::LoadU(du8, uq[mr] + off + l),
                                                hn::LoadU(di8, yt.qs + off + l)),
                                       vsc0));
                }
#endif
              }
              acc[mr][ts + t] += yt.d * (dx[mr] * static_cast<float>(hn::ReduceSum(d32, a0)) -
                                         dmin[mr] * static_cast<float>(dot_m_bsums(um[mr], yt.bsums)));
            }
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
        const float dx = Fp16ToFp32(x[b].d);
        const float dmin = Fp16ToFp32(x[b].dmin);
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
        sumf += y.d * (dx * static_cast<float>(sum_val) - dmin * static_cast<float>(sum_min));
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
