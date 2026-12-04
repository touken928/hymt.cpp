#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q6k.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#include "kernels/kernels.h"

#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Zero-spill 2-row Q6_K kernel using 8-bit u8 x i8 -> i16 (vpmaddubsw) + SIMD bsums correction:
//   sum((q_u6 - 32) * x) = sum(q_u6 * x) - 32 * sum(sc[i] * bsums[i])
// Fits comfortably inside 16 AVX2 YMM registers (zero stack spilling!).

#if HWY_TARGET != HWY_SCALAR

template <class D32, class D16>
HWY_INLINE int32_t DotScBsums16(D32 d32, D16 d16, const int8_t* sc, const int16_t* bsums) {
  const hn::Rebind<int8_t, D16> di8;
  const size_t N16 = hn::Lanes(d16);
  auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
  for (size_t i = 0; i < 16; i += N16) {
    const auto vsc = hn::PromoteTo(d16, hn::LoadU(di8, sc + i));
    const auto vbs = hn::LoadU(d16, bsums + i);
    c0 = hn::ReorderWidenMulAccumulate(d32, vsc, vbs, c0, c1);
  }
  return hn::ReduceSum(d32, hn::Add(c0, c1));
}

#endif  // HWY_TARGET != HWY_SCALAR

HWY_INLINE float DotRow1Q6K(const BlockQ6K* x, const BlockQ8K* y, int nb) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    auto acc0 = hn::Zero(d32), acc1 = hn::Zero(d32);
    const int32_t c_bsum = DotScBsums16(d32, d16, x[b].scales, y[b].bsums);

    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = x[b].ql + half * 64;
      const uint8_t* qh = x[b].qh + half * 32;
      const int8_t* sc = x[b].scales + half * 8;
      const int8_t* q8 = y[b].qs + half * 128;

      if (N8 == 32) {
        const hn::Half<decltype(d16)> dh16;
        const auto ql0 = hn::LoadU(du8, ql);
        const auto ql1 = hn::LoadU(du8, ql + 32);
        const auto qhv = hn::LoadU(du8, qh);
        const auto ql0_16 = hn::BitCast(du16, ql0);
        const auto ql1_16 = hn::BitCast(du16, ql1);
        const auto qh_16 = hn::BitCast(du16, qhv);

        const auto q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30));
        const auto q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30));
        const auto q3 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql0_16)), v0f), hn::And(qhv, v30));
        const auto q4 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql1_16)), v0f),
                               hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30));

        acc0 = hn::ReorderWidenMulAccumulate(
            d32, hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, q8 + 0)),
            hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[1])), hn::Set(dh16, static_cast<int16_t>(sc[0]))),
            acc0, acc1);
        acc0 = hn::ReorderWidenMulAccumulate(
            d32, hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, q8 + 32)),
            hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[3])), hn::Set(dh16, static_cast<int16_t>(sc[2]))),
            acc0, acc1);
        acc0 = hn::ReorderWidenMulAccumulate(
            d32, hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, q8 + 64)),
            hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[5])), hn::Set(dh16, static_cast<int16_t>(sc[4]))),
            acc0, acc1);
        acc0 = hn::ReorderWidenMulAccumulate(
            d32, hn::SatWidenMulPairwiseAdd(d16, q4, hn::LoadU(di8, q8 + 96)),
            hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[7])), hn::Set(dh16, static_cast<int16_t>(sc[6]))),
            acc0, acc1);
      } else {
        for (int grp = 0; grp < 2; ++grp) {
          const auto s1 = hn::Set(d16, static_cast<int16_t>(sc[grp + 0]));
          const auto s2 = hn::Set(d16, static_cast<int16_t>(sc[grp + 2]));
          const auto s3 = hn::Set(d16, static_cast<int16_t>(sc[grp + 4]));
          const auto s4 = hn::Set(d16, static_cast<int16_t>(sc[grp + 6]));
          for (size_t l = 0; l < 16; l += N8) {
            const size_t idx = static_cast<size_t>(grp) * 16 + l;
            const auto ql0 = hn::LoadU(du8, ql + idx);
            const auto ql1 = hn::LoadU(du8, ql + 32 + idx);
            const auto qhv = hn::LoadU(du8, qh + idx);
            const auto ql0_16 = hn::BitCast(du16, ql0);
            const auto ql1_16 = hn::BitCast(du16, ql1);
            const auto qh_16 = hn::BitCast(du16, qhv);

            const auto q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30));
            const auto q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30));
            const auto q3 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql0_16)), v0f), hn::And(qhv, v30));
            const auto q4 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql1_16)), v0f),
                                   hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30));

            acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, q8 + idx)), s1, acc0, acc1);
            acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, q8 + 32 + idx)), s2, acc0, acc1);
            acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, q8 + 64 + idx)), s3, acc0, acc1);
            acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q4, hn::LoadU(di8, q8 + 96 + idx)), s4, acc0, acc1);
          }
        }
      }
    }
    const int32_t isum = hn::ReduceSum(d32, hn::Add(acc0, acc1)) - 32 * c_bsum;
    sumf += y[b].d * Fp16ToFp32(x[b].d) * static_cast<float>(isum);
  }
  return sumf;
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float d = y[b].d * Fp16ToFp32(x[b].d);
    const uint8_t* ql = x[b].ql;
    const uint8_t* qh = x[b].qh;
    const int8_t* sc = x[b].scales;
    const int8_t* q8 = y[b].qs;
    int32_t block_isum = 0;
    for (int half = 0; half < 2; ++half) {
      for (int grp = 0; grp < 2; ++grp) {
        int32_t s1 = 0, s2 = 0, s3 = 0, s4 = 0;
        for (int l = 0; l < 16; ++l) {
          const int idx = grp * 16 + l;
          s1 += (static_cast<int32_t>((ql[idx] & 0xF) | (((qh[idx] >> 0) & 3) << 4)) - 32) * q8[idx];
          s2 += (static_cast<int32_t>((ql[idx + 32] & 0xF) | (((qh[idx] >> 2) & 3) << 4)) - 32) * q8[idx + 32];
          s3 += (static_cast<int32_t>((ql[idx] >> 4) | (((qh[idx] >> 4) & 3) << 4)) - 32) * q8[idx + 64];
          s4 += (static_cast<int32_t>((ql[idx + 32] >> 4) | (((qh[idx] >> 6) & 3) << 4)) - 32) * q8[idx + 96];
        }
        block_isum += sc[grp + 0] * s1 + sc[grp + 2] * s2 + sc[grp + 4] * s3 + sc[grp + 6] * s4;
      }
      q8 += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
    sumf += d * static_cast<float>(block_isum);
  }
  return sumf;
#endif
}

// Zero-spill 2-row microkernel for Q6_K (fits cleanly inside 16 AVX2 YMM registers!)
HWY_INLINE void DotRow2Q6K(const BlockQ6K* r0,
                           const BlockQ6K* r1,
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

  if (N8 == 32) {
    const hn::Half<decltype(d16)> dh16;
    const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
    const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

    float tot0 = 0.0f, tot1 = 0.0f;

    for (int b = 0; b < nb; ++b) {
      const float yd = y[b].d;
      const int32_t c0 = DotScBsums16(d32, d16, r0[b].scales, y[b].bsums);
      const int32_t c1 = DotScBsums16(d32, d16, r1[b].scales, y[b].bsums);

      auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
      auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);

      for (int half = 0; half < 2; ++half) {
        const int8_t* q8 = y[b].qs + half * 128;
        const auto x0 = hn::LoadU(di8, q8 + 0);
        const auto x1 = hn::LoadU(di8, q8 + 32);
        const auto x2 = hn::LoadU(di8, q8 + 64);
        const auto x3 = hn::LoadU(di8, q8 + 96);

        auto dot_half = [&](const BlockQ6K& blk, auto& acc0, auto& acc1) {
          const uint8_t* ql = blk.ql + half * 64;
          const uint8_t* qh = blk.qh + half * 32;
          const int8_t* sc = blk.scales + half * 8;

          const auto ql0 = hn::LoadU(du8, ql);
          const auto ql1 = hn::LoadU(du8, ql + 32);
          const auto qhv = hn::LoadU(du8, qh);
          const auto ql0_16 = hn::BitCast(du16, ql0);
          const auto ql1_16 = hn::BitCast(du16, ql1);
          const auto qh_16 = hn::BitCast(du16, qhv);

          const auto q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30));
          const auto q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30));
          const auto q3 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql0_16)), v0f), hn::And(qhv, v30));
          const auto q4 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql1_16)), v0f),
                                 hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30));

          acc0 = hn::ReorderWidenMulAccumulate(
              d32, hn::SatWidenMulPairwiseAdd(d16, q1, x0),
              hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[1])), hn::Set(dh16, static_cast<int16_t>(sc[0]))),
              acc0, acc1);
          acc0 = hn::ReorderWidenMulAccumulate(
              d32, hn::SatWidenMulPairwiseAdd(d16, q2, x1),
              hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[3])), hn::Set(dh16, static_cast<int16_t>(sc[2]))),
              acc0, acc1);
          acc0 = hn::ReorderWidenMulAccumulate(
              d32, hn::SatWidenMulPairwiseAdd(d16, q3, x2),
              hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[5])), hn::Set(dh16, static_cast<int16_t>(sc[4]))),
              acc0, acc1);
          acc0 = hn::ReorderWidenMulAccumulate(
              d32, hn::SatWidenMulPairwiseAdd(d16, q4, x3),
              hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[7])), hn::Set(dh16, static_cast<int16_t>(sc[6]))),
              acc0, acc1);
        };

        dot_half(r0[b], a0, a0_1);
        dot_half(r1[b], a1, a1_1);
      }

      tot0 += yd * Fp16ToFp32(r0[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)) - 32 * c0);
      tot1 += yd * Fp16ToFp32(r1[b].d) * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)) - 32 * c1);
    }

    y_out[0] = tot0;
    y_out[1] = tot1;
    return;
  }
#endif
  y_out[0] = DotRow1Q6K(r0, y, nb);
  y_out[1] = DotRow1Q6K(r1, y, nb);
}

void MatVecRowsQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                       const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQkK;
  const auto* y = static_cast<const BlockQ8K*>(q_input);
  size_t r = 0;
  for (; r + 2 <= num_rows; r += 2) {
    DotRow2Q6K(reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 0) * row_bytes),
               reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 1) * row_bytes),
               y, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q6K(reinterpret_cast<const BlockQ6K*>(rows_ptr + r * row_bytes), y, nb);
  }
}

void MatMulBatchQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const uint8_t* q_inputs, size_t q_stride, int batch,
                        int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQkK;
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  if ((batch == 4 || batch == 8) && hn::Lanes(du8) == 32) {
    const hn::Half<decltype(d16)> dh16;
    const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
    const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

    for (int base = 0; base < batch; base += 4) {
      const auto* y0 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 0) * q_stride);
      const auto* y1 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 1) * q_stride);
      const auto* y2 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 2) * q_stride);
      const auto* y3 = reinterpret_cast<const BlockQ8K*>(q_inputs + (base + 3) * q_stride);

      for (size_t r = 0; r < num_rows; ++r) {
        const auto* x = reinterpret_cast<const BlockQ6K*>(rows_ptr + r * row_bytes);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
          const float dx = Fp16ToFp32(x[b].d);
          const int32_t c0 = DotScBsums16(d32, d16, x[b].scales, y0[b].bsums);
          const int32_t c1 = DotScBsums16(d32, d16, x[b].scales, y1[b].bsums);
          const int32_t c2 = DotScBsums16(d32, d16, x[b].scales, y2[b].bsums);
          const int32_t c3 = DotScBsums16(d32, d16, x[b].scales, y3[b].bsums);

          auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
          auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
          auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
          auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);

          for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = x[b].ql + half * 64;
            const uint8_t* qh = x[b].qh + half * 32;
            const int8_t* sc = x[b].scales + half * 8;
            const int q8_off = half * 128;

            const auto ql0 = hn::LoadU(du8, ql);
            const auto ql1 = hn::LoadU(du8, ql + 32);
            const auto qhv = hn::LoadU(du8, qh);
            const auto ql0_16 = hn::BitCast(du16, ql0);
            const auto ql1_16 = hn::BitCast(du16, ql1);
            const auto qh_16 = hn::BitCast(du16, qhv);

            const auto q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30));
            const auto q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30));
            const auto q3 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql0_16)), v0f), hn::And(qhv, v30));
            const auto q4 = hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql1_16)), v0f),
                                   hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30));

            const auto s1 = hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[1])), hn::Set(dh16, static_cast<int16_t>(sc[0])));
            const auto s2 = hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[3])), hn::Set(dh16, static_cast<int16_t>(sc[2])));
            const auto s3 = hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[5])), hn::Set(dh16, static_cast<int16_t>(sc[4])));
            const auto s4 = hn::Combine(d16, hn::Set(dh16, static_cast<int16_t>(sc[7])), hn::Set(dh16, static_cast<int16_t>(sc[6])));

            auto dot_tok = [&](const int8_t* q8, auto& acc0, auto& acc1) {
              acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, q8 + 0)), s1, acc0, acc1);
              acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, q8 + 32)), s2, acc0, acc1);
              acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, q8 + 64)), s3, acc0, acc1);
              acc0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, q4, hn::LoadU(di8, q8 + 96)), s4, acc0, acc1);
            };

            dot_tok(y0[b].qs + q8_off, a0, a0_1);
            dot_tok(y1[b].qs + q8_off, a1, a1_1);
            dot_tok(y2[b].qs + q8_off, a2, a2_1);
            dot_tok(y3[b].qs + q8_off, a3, a3_1);
          }

          t0 += dx * y0[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)) - 32 * c0);
          t1 += dx * y1[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)) - 32 * c1);
          t2 += dx * y2[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1)) - 32 * c2);
          t3 += dx * y3[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1)) - 32 * c3);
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
    MatVecRowsQ6KImpl(rows_ptr, row_bytes, num_rows,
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

HWY_EXPORT(MatVecRowsQ6KImpl);
HWY_EXPORT(MatMulBatchQ6KImpl);

void MatVecRowsQ6K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                   const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ6KImpl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ6K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, size_t q_stride, int batch,
                    int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ6KImpl)(rows_ptr, row_bytes, num_rows,
                                           q_inputs, q_stride, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
