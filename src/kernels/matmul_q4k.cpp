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

HWY_INLINE void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// Pure 8-bit u8 x i8 -> i16 (vpmaddubsw) + i16 x i16 -> i32 (vpmaddwd) Q4_K kernel:
// SatWidenMulPairwiseAdd max = 2 * 15 * 128 = 3,840 << 32,767 (never saturates!).
// Zero PromoteTo, ONE ReduceSum per 256-weight block, 4-row microkernel fits in 12 YMM regs!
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

void MatMulBatchQ4KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const uint8_t* q_inputs, size_t q_stride, int batch,
                        int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQkK;
#if HWY_TARGET != HWY_SCALAR
  if (batch == 4 || batch == 8) {
    const hn::CappedTag<int32_t, 8> d32;
    const hn::Repartition<int16_t, decltype(d32)> d16;
    const hn::Repartition<uint8_t, decltype(d16)> du8;
    const hn::Repartition<int8_t, decltype(d16)> di8;
    const hn::Repartition<uint16_t, decltype(d16)> du16;
    const size_t N8 = hn::Lanes(du8);
    const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));

    for (size_t r = 0; r < num_rows; ++r) {
      const auto* x = reinterpret_cast<const BlockQ4K*>(rows_ptr + r * row_bytes);
      for (int base = 0; base < batch; base += 4) {
        const auto* y0 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 0) * q_stride);
        const auto* y1 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 1) * q_stride);
        const auto* y2 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 2) * q_stride);
        const auto* y3 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 3) * q_stride);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
          const float dx = Fp16ToFp32(x[b].d);
          const float dmin = Fp16ToFp32(x[b].dmin);
          const uint8_t* q4 = x[b].qs;

          int32_t sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;
          auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
          auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
          auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
          auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);

          for (int j = 0; j < 4; ++j) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            GetScaleMinK4(2 * j + 0, x[b].scales, sc1, m1);
            GetScaleMinK4(2 * j + 1, x[b].scales, sc2, m2);
            const int32_t im1 = m1, im2 = m2;
            sm0 += im1 * (y0[b].bsums[4 * j + 0] + y0[b].bsums[4 * j + 1]) + im2 * (y0[b].bsums[4 * j + 2] + y0[b].bsums[4 * j + 3]);
            sm1 += im1 * (y1[b].bsums[4 * j + 0] + y1[b].bsums[4 * j + 1]) + im2 * (y1[b].bsums[4 * j + 2] + y1[b].bsums[4 * j + 3]);
            sm2 += im1 * (y2[b].bsums[4 * j + 0] + y2[b].bsums[4 * j + 1]) + im2 * (y2[b].bsums[4 * j + 2] + y2[b].bsums[4 * j + 3]);
            sm3 += im1 * (y3[b].bsums[4 * j + 0] + y3[b].bsums[4 * j + 1]) + im2 * (y3[b].bsums[4 * j + 2] + y3[b].bsums[4 * j + 3]);

            const auto vsc1 = hn::Set(d16, static_cast<int16_t>(sc1));
            const auto vsc2 = hn::Set(d16, static_cast<int16_t>(sc2));
            const int off = j * 64;

            for (size_t l = 0; l < 32; l += N8) {
              const auto vq4 = hn::LoadU(du8, q4 + j * 32 + l);
              const auto vlo = hn::And(vq4, v0f);
              const auto vhi = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, vq4))), v0f);

              a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vlo, hn::LoadU(di8, y0[b].qs + off + l)), vsc1, a0, a0_1);
              a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vhi, hn::LoadU(di8, y0[b].qs + off + 32 + l)), vsc2, a0, a0_1);

              a1 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vlo, hn::LoadU(di8, y1[b].qs + off + l)), vsc1, a1, a1_1);
              a1 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vhi, hn::LoadU(di8, y1[b].qs + off + 32 + l)), vsc2, a1, a1_1);

              a2 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vlo, hn::LoadU(di8, y2[b].qs + off + l)), vsc1, a2, a2_1);
              a2 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vhi, hn::LoadU(di8, y2[b].qs + off + 32 + l)), vsc2, a2, a2_1);

              a3 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vlo, hn::LoadU(di8, y3[b].qs + off + l)), vsc1, a3, a3_1);
              a3 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vhi, hn::LoadU(di8, y3[b].qs + off + 32 + l)), vsc2, a3, a3_1);
            }
          }

          t0 += y0[b].d * (dx * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1))) - dmin * static_cast<float>(sm0));
          t1 += y1[b].d * (dx * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1))) - dmin * static_cast<float>(sm1));
          t2 += y2[b].d * (dx * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1))) - dmin * static_cast<float>(sm2));
          t3 += y3[b].d * (dx * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1))) - dmin * static_cast<float>(sm3));
        }
        y_out[(base + 0) * y_stride + r] = t0;
        y_out[(base + 1) * y_stride + r] = t1;
        y_out[(base + 2) * y_stride + r] = t2;
        y_out[(base + 3) * y_stride + r] = t3;
      }
    }
    return;
  }
#endif
  for (int t = 0; t < batch; ++t) {
    MatVecRowsQ4KImpl(rows_ptr, row_bytes, num_rows,
                      q_inputs + static_cast<size_t>(t) * q_stride,
                      cols, y_out + static_cast<size_t>(t) * y_stride);
  }
}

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
