#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q6k.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"
#include "hwy/cache_control.h"

#include "kernels/kernels.h"

#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#include "kernels/common/simd_helpers-inl.h"

#if HWY_TARGET != HWY_SCALAR

template <class D32, class D16>
HWY_INLINE auto ScBsumLanes(D32 d32, D16 d16, const int8_t* sc, const int16_t* bsums) {
  const hn::Rebind<int8_t, D16> di8;
  const size_t N16 = hn::Lanes(d16);
  auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
  for (size_t i = 0; i < 16; i += N16) {
    const auto vsc = hn::PromoteTo(d16, hn::LoadU(di8, sc + i));
    const auto vbs = hn::LoadU(d16, bsums + i);
    c0 = hn::ReorderWidenMulAccumulate(d32, vsc, vbs, c0, c1);
  }
  return hn::Add(c0, c1);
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
    const int32_t c_bsum = hn::ReduceSum(d32, ScBsumLanes(d32, d16, x[b].scales, y[b].bsums));
#if HYMT_USE_DOT32
    auto acc = hn::Zero(d32);
    const auto zero32 = hn::Zero(d32);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = x[b].ql + half * 64;
      const uint8_t* qh = x[b].qh + half * 32;
      const int8_t* sc = x[b].scales + half * 8;
      const int8_t* q8 = y[b].qs + half * 128;

      if (N8 == 32) {
        const hn::Half<decltype(d32)> dh32;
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

        acc = hn::MulAdd(DotPos8xI8Acc(d32, q1, hn::LoadU(di8, q8 + 0), zero32),
                         hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[1])), hn::Set(dh32, static_cast<int32_t>(sc[0]))), acc);
        acc = hn::MulAdd(DotPos8xI8Acc(d32, q2, hn::LoadU(di8, q8 + 32), zero32),
                         hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[3])), hn::Set(dh32, static_cast<int32_t>(sc[2]))), acc);
        acc = hn::MulAdd(DotPos8xI8Acc(d32, q3, hn::LoadU(di8, q8 + 64), zero32),
                         hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[5])), hn::Set(dh32, static_cast<int32_t>(sc[4]))), acc);
        acc = hn::MulAdd(DotPos8xI8Acc(d32, q4, hn::LoadU(di8, q8 + 96), zero32),
                         hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[7])), hn::Set(dh32, static_cast<int32_t>(sc[6]))), acc);
      } else {
        for (int grp = 0; grp < 2; ++grp) {
          const auto s1 = hn::Set(d32, static_cast<int32_t>(sc[grp + 0]));
          const auto s2 = hn::Set(d32, static_cast<int32_t>(sc[grp + 2]));
          const auto s3 = hn::Set(d32, static_cast<int32_t>(sc[grp + 4]));
          const auto s4 = hn::Set(d32, static_cast<int32_t>(sc[grp + 6]));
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

            acc = hn::MulAdd(DotPos8xI8Acc(d32, q1, hn::LoadU(di8, q8 + idx), zero32), s1, acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q2, hn::LoadU(di8, q8 + 32 + idx), zero32), s2, acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q3, hn::LoadU(di8, q8 + 64 + idx), zero32), s3, acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q4, hn::LoadU(di8, q8 + 96 + idx), zero32), s4, acc);
          }
        }
      }
    }
    const int32_t isum = hn::ReduceSum(d32, acc) - 32 * c_bsum;
#else
    auto acc0 = hn::Zero(d32), acc1 = hn::Zero(d32);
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
#endif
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
#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  if (N8 == 32 || N8 == 16) {
    const auto zero32 = hn::Zero(d32);
    const hn::FixedTag<float, 2> df;
    const hn::FixedTag<int32_t, 2> di;
    const hn::FixedTag<uint16_t, 2> du;
    const hn::FixedTag<hwy::float16_t, 2> dh;
    auto total = hn::Zero(df);

    for (int b = 0; b < nb; ++b) {
      const float yd = y[b].d;
      // Fold the -32 offset into the dot lanes before the single reduction per row.
      const auto c0 = ScBsumLanes(d32, d16, r0[b].scales, y[b].bsums);
      const auto c1 = ScBsumLanes(d32, d16, r1[b].scales, y[b].bsums);

      auto a0 = hn::Zero(d32);
      auto a1 = hn::Zero(d32);

      for (int half = 0; half < 2; ++half) {
        const int8_t* q8 = y[b].qs + half * 128;
        if (N8 == 32) {
          const hn::Half<decltype(d32)> dh32;
          const auto x0 = hn::LoadU(di8, q8 + 0);
          const auto x1 = hn::LoadU(di8, q8 + 32);
          const auto x2 = hn::LoadU(di8, q8 + 64);
          const auto x3 = hn::LoadU(di8, q8 + 96);

          auto dot_half = [&](const BlockQ6K& blk, auto& acc) {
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

            acc = hn::MulAdd(DotPos8xI8Acc(d32, q1, x0, zero32),
                             hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[1])), hn::Set(dh32, static_cast<int32_t>(sc[0]))), acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q2, x1, zero32),
                             hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[3])), hn::Set(dh32, static_cast<int32_t>(sc[2]))), acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q3, x2, zero32),
                             hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[5])), hn::Set(dh32, static_cast<int32_t>(sc[4]))), acc);
            acc = hn::MulAdd(DotPos8xI8Acc(d32, q4, x3, zero32),
                             hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(sc[7])), hn::Set(dh32, static_cast<int32_t>(sc[6]))), acc);
          };

          dot_half(r0[b], a0);
          dot_half(r1[b], a1);
        } else {
          for (int grp = 0; grp < 2; ++grp) {
            const size_t idx = static_cast<size_t>(grp) * 16;
            const auto x0 = hn::LoadU(di8, q8 + idx);
            const auto x1 = hn::LoadU(di8, q8 + 32 + idx);
            const auto x2 = hn::LoadU(di8, q8 + 64 + idx);
            const auto x3 = hn::LoadU(di8, q8 + 96 + idx);

            auto dot_grp = [&](const BlockQ6K& blk, auto& acc) {
              const uint8_t* ql = blk.ql + half * 64 + idx;
              const uint8_t* qh = blk.qh + half * 32 + idx;
              const int8_t* sc = blk.scales + half * 8;

              const auto ql0 = hn::LoadU(du8, ql);
              const auto ql1 = hn::LoadU(du8, ql + 32);
              const auto qhv = hn::LoadU(du8, qh);
              const auto q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::ShiftLeft<4>(qhv), v30));
              const auto q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::ShiftLeft<2>(qhv), v30));
              const auto q3 = hn::Or(hn::ShiftRight<4>(ql0), hn::And(qhv, v30));
              const auto q4 = hn::Or(hn::ShiftRight<4>(ql1), hn::And(hn::ShiftRight<2>(qhv), v30));

              acc = hn::MulAdd(DotPos8xI8Acc(d32, q1, x0, zero32), hn::Set(d32, static_cast<int32_t>(sc[grp + 0])), acc);
              acc = hn::MulAdd(DotPos8xI8Acc(d32, q2, x1, zero32), hn::Set(d32, static_cast<int32_t>(sc[grp + 2])), acc);
              acc = hn::MulAdd(DotPos8xI8Acc(d32, q3, x2, zero32), hn::Set(d32, static_cast<int32_t>(sc[grp + 4])), acc);
              acc = hn::MulAdd(DotPos8xI8Acc(d32, q4, x3, zero32), hn::Set(d32, static_cast<int32_t>(sc[grp + 6])), acc);
            };

            dot_grp(r0[b], a0);
            dot_grp(r1[b], a1);
          }
        }
      }

      const uint16_t scale_bits[] = {r0[b].d, r1[b].d};
      const int32_t dots[] = {hn::ReduceSum(d32, hn::Sub(a0, hn::ShiftLeft<5>(c0))),
                              hn::ReduceSum(d32, hn::Sub(a1, hn::ShiftLeft<5>(c1)))};
      const auto scales = hn::PromoteTo(df, hn::BitCast(dh, hn::LoadU(du, scale_bits)));
      total = hn::MulAdd(hn::Mul(hn::Set(df, yd), scales), hn::ConvertTo(df, hn::LoadU(di, dots)), total);
    }

    hn::StoreU(total, df, y_out);
    return;
  }
#endif
#endif
  y_out[0] = DotRow1Q6K(r0, y, nb);
  y_out[1] = DotRow1Q6K(r1, y, nb);
}

#if !HYMT_USE_DOT32 && HWY_TARGET != HWY_SCALAR
// 4-row microkernel for Q6_K on Pairwise16 (AVX2/SSE4):
// - Shares x0..x3 and y[b].bsums across 4 rows (2x reuse vs 2-row)
// - Loads all 16 int8 scales once via PromoteTo + TableLookupBytes (eliminates 16 scalar Combine/Set)
// - Fuses bsums subtraction (-32 * c) into int32 accumulators and reduces 4 rows at once via Hsum4I32x8
HWY_INLINE void DotRow4Q6K(const BlockQ6K* r0,
                           const BlockQ6K* r1,
                           const BlockQ6K* r2,
                           const BlockQ6K* r3,
                           const BlockQ8K* y,
                           int nb,
                           float* y_out) {
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  if (N8 != 32) {
    y_out[0] = DotRow1Q6K(r0, y, nb);
    y_out[1] = DotRow1Q6K(r1, y, nb);
    y_out[2] = DotRow1Q6K(r2, y, nb);
    y_out[3] = DotRow1Q6K(r3, y, nb);
    return;
  }

  const hn::Half<decltype(di8)> di8_half;
  const hn::Half<decltype(d32)> dh32;
  const hn::Rebind<float, decltype(dh32)> df4;
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  // Byte shuffle masks to broadcast (s[2k], s[2k+1]) int16 pairs into (lo128, hi128)
  HWY_ALIGN static constexpr uint8_t kScMask0[32] = {
      0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
      2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3};
  HWY_ALIGN static constexpr uint8_t kScMask1[32] = {
      4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
      6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7};
  HWY_ALIGN static constexpr uint8_t kScMask2[32] = {
      8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
      10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11};
  HWY_ALIGN static constexpr uint8_t kScMask3[32] = {
      12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
      14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
  const auto m0 = hn::Load(du8, kScMask0);
  const auto m1 = hn::Load(du8, kScMask1);
  const auto m2 = hn::Load(du8, kScMask2);
  const auto m3 = hn::Load(du8, kScMask3);

  auto vtot = hn::Zero(df4);

  for (int b = 0; b < nb; ++b) {
    const auto vbsums = hn::LoadU(d16, y[b].bsums);

    const auto sc0 = hn::PromoteTo(d16, hn::LoadU(di8_half, r0[b].scales));
    const auto sc1 = hn::PromoteTo(d16, hn::LoadU(di8_half, r1[b].scales));
    const auto sc2 = hn::PromoteTo(d16, hn::LoadU(di8_half, r2[b].scales));
    const auto sc3 = hn::PromoteTo(d16, hn::LoadU(di8_half, r3[b].scales));

    auto a0 = hn::Neg(hn::ShiftLeft<5>(hn::WidenMulPairwiseAdd(d32, sc0, vbsums)));
    auto a1 = hn::Neg(hn::ShiftLeft<5>(hn::WidenMulPairwiseAdd(d32, sc1, vbsums)));
    auto a2 = hn::Neg(hn::ShiftLeft<5>(hn::WidenMulPairwiseAdd(d32, sc2, vbsums)));
    auto a3 = hn::Neg(hn::ShiftLeft<5>(hn::WidenMulPairwiseAdd(d32, sc3, vbsums)));

    for (int half = 0; half < 2; ++half) {
      const int8_t* q8 = y[b].qs + half * 128;
      const auto x0 = hn::LoadU(di8, q8 + 0);
      const auto x1 = hn::LoadU(di8, q8 + 32);
      const auto x2 = hn::LoadU(di8, q8 + 64);
      const auto x3 = hn::LoadU(di8, q8 + 96);

      auto dot_half = [&](const BlockQ6K& blk, auto sc_all, auto& acc) {
        const uint8_t* ql = blk.ql + half * 64;
        const uint8_t* qh = blk.qh + half * 32;

        const auto sc_dup = hn::BitCast(
            du8, half == 0 ? hn::ConcatLowerLower(d16, sc_all, sc_all)
                           : hn::ConcatUpperUpper(d16, sc_all, sc_all));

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

        const auto p1 = hn::SatWidenMulPairwiseAdd(d16, q1, x0);
        const auto p2 = hn::SatWidenMulPairwiseAdd(d16, q2, x1);
        const auto p3 = hn::SatWidenMulPairwiseAdd(d16, q3, x2);
        const auto p4 = hn::SatWidenMulPairwiseAdd(d16, q4, x3);

        acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, p1, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m0))));
        acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, p2, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m1))));
        acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, p3, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m2))));
        acc = hn::Add(acc, hn::WidenMulPairwiseAdd(d32, p4, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m3))));
      };

      dot_half(r0[b], sc0, a0);
      dot_half(r1[b], sc1, a1);
      dot_half(r2[b], sc2, a2);
      dot_half(r3[b], sc3, a3);
    }

    const auto sums = hn::ConvertTo(df4, Hsum4I32x8(d32, a0, a1, a2, a3));
    const auto yd = hn::Set(df4, y[b].d);
    const auto vdw = Fp16x4ToFp32(df4, r0[b].d, r1[b].d, r2[b].d, r3[b].d);
    vtot = hn::MulAdd(hn::Mul(yd, vdw), sums, vtot);
  }

  hn::StoreU(vtot, df4, y_out);
}
#endif

void MatVecRowsQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                       const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQkK;
  const auto* y = static_cast<const BlockQ8K*>(q_input);
  size_t r = 0;
#if !HYMT_USE_DOT32 && HWY_TARGET != HWY_SCALAR
  for (; r + 4 <= num_rows; r += 4) {
    DotRow4Q6K(reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 0) * row_bytes),
               reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 1) * row_bytes),
               reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 2) * row_bytes),
               reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 3) * row_bytes),
               y, nb, y_out + r);
  }
#endif
  for (; r + 2 <= num_rows; r += 2) {
    DotRow2Q6K(reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 0) * row_bytes),
               reinterpret_cast<const BlockQ6K*>(rows_ptr + (r + 1) * row_bytes),
               y, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q6K(reinterpret_cast<const BlockQ6K*>(rows_ptr + r * row_bytes), y, nb);
  }
}

#if HWY_TARGET != HWY_SCALAR

template <class D32, class V32>
HWY_INLINE void ReduceSum4Q6KToAccF32(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3,
                                      V32 c0, V32 c1, V32 c2, V32 c3,
                                      float dx, const float* yd4, float* acc_out) {
  const hn::FixedTag<float, 4> df4;
  const auto isum4 = hn::Sub(Hsum4I32ToI32x4(d32, v0, v1, v2, v3),
                             hn::ShiftLeft<5>(Hsum4I32ToI32x4(d32, c0, c1, c2, c3)));
  hn::StoreU(hn::MulAdd(hn::Mul(hn::Set(df4, dx), hn::LoadU(df4, yd4)),
                        hn::ConvertTo(df4, isum4), hn::LoadU(df4, acc_out)),
             df4, acc_out);
}

HWY_NOINLINE void KernelQ6K_2xN(const uint8_t* HWY_RESTRICT uq0,
                                const uint8_t* HWY_RESTRICT uq1,
                                const int16_t* HWY_RESTRICT usc0,
                                const int16_t* HWY_RESTRICT usc1,
                                const BlockQ8K* HWY_RESTRICT b_acts,
                                float dx0, float dx1,
                                int n_len,
                                float* HWY_RESTRICT acc0,
                                float* HWY_RESTRICT acc1) {
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);
  const size_t N16 = hn::Lanes(d16);

  auto dot_sc = [&](const int16_t* usc, const int16_t* bsums) {
    auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, usc + i),
                                         hn::LoadU(d16, bsums + i), c0, c1);
    }
    return hn::Add(c0, c1);
  };

#if HYMT_USE_DOT32
  const auto zero32 = hn::Zero(d32);
  int t = 0;
  for (; t + 4 <= n_len; t += 4) {
    const BlockQ8K& y0 = b_acts[t + 0];
    const BlockQ8K& y1 = b_acts[t + 1];
    const BlockQ8K& y2 = b_acts[t + 2];
    const BlockQ8K& y3 = b_acts[t + 3];

    auto a00 = hn::Zero(d32), a01 = hn::Zero(d32), a02 = hn::Zero(d32), a03 = hn::Zero(d32);
    auto a10 = hn::Zero(d32), a11 = hn::Zero(d32), a12 = hn::Zero(d32), a13 = hn::Zero(d32);

    if (N8 == 32) {
      const hn::Half<decltype(d32)> dh32;
      for (int s = 0; s < 8; ++s) {
        const auto vsc0 = hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 1])), hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 0])));
        const auto vsc1 = hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(usc1[2 * s + 1])), hn::Set(dh32, static_cast<int32_t>(usc1[2 * s + 0])));
        const int off = s * 32;
        const auto vw0 = hn::LoadU(du8, uq0 + off);
        const auto vw1 = hn::LoadU(du8, uq1 + off);

        const auto vx0 = hn::LoadU(di8, y0.qs + off);
        a00 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx0, zero32), vsc0, a00);
        a10 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx0, zero32), vsc1, a10);

        const auto vx1 = hn::LoadU(di8, y1.qs + off);
        a01 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx1, zero32), vsc0, a01);
        a11 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx1, zero32), vsc1, a11);

        const auto vx2 = hn::LoadU(di8, y2.qs + off);
        a02 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx2, zero32), vsc0, a02);
        a12 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx2, zero32), vsc1, a12);

        const auto vx3 = hn::LoadU(di8, y3.qs + off);
        a03 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx3, zero32), vsc0, a03);
        a13 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx3, zero32), vsc1, a13);
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = hn::Set(d32, static_cast<int32_t>(usc0[g]));
        const auto vsc1 = hn::Set(d32, static_cast<int32_t>(usc1[g]));
        const int off = g * 16;
        for (size_t l = 0; l < 16; l += N8) {
          const auto vw0 = hn::LoadU(du8, uq0 + off + l);
          const auto vw1 = hn::LoadU(du8, uq1 + off + l);
          const auto vx0 = hn::LoadU(di8, y0.qs + off + l);
          a00 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx0, zero32), vsc0, a00);
          a10 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx0, zero32), vsc1, a10);
          const auto vx1 = hn::LoadU(di8, y1.qs + off + l);
          a01 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx1, zero32), vsc0, a01);
          a11 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx1, zero32), vsc1, a11);
          const auto vx2 = hn::LoadU(di8, y2.qs + off + l);
          a02 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx2, zero32), vsc0, a02);
          a12 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx2, zero32), vsc1, a12);
          const auto vx3 = hn::LoadU(di8, y3.qs + off + l);
          a03 = hn::MulAdd(DotPos8xI8Acc(d32, vw0, vx3, zero32), vsc0, a03);
          a13 = hn::MulAdd(DotPos8xI8Acc(d32, vw1, vx3, zero32), vsc1, a13);
        }
      }
    }

    HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
    ReduceSum4Q6KToAccF32(d32, a00, a01, a02, a03,
                          dot_sc(usc0, y0.bsums), dot_sc(usc0, y1.bsums),
                          dot_sc(usc0, y2.bsums), dot_sc(usc0, y3.bsums),
                          dx0, yd4, acc0 + t);
    ReduceSum4Q6KToAccF32(d32, a10, a11, a12, a13,
                          dot_sc(usc1, y0.bsums), dot_sc(usc1, y1.bsums),
                          dot_sc(usc1, y2.bsums), dot_sc(usc1, y3.bsums),
                          dx1, yd4, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const BlockQ8K& yt = b_acts[t];
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    if (N8 == 32) {
      const hn::Half<decltype(d32)> dh32;
      for (int s = 0; s < 8; ++s) {
        const auto vsc0 = hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 1])), hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 0])));
        const auto vsc1 = hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(usc1[2 * s + 1])), hn::Set(dh32, static_cast<int32_t>(usc1[2 * s + 0])));
        const int off = s * 32;
        const auto vx = hn::LoadU(di8, yt.qs + off);
        a0 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off), vx, zero32), vsc0, a0);
        a1 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + off), vx, zero32), vsc1, a1);
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = hn::Set(d32, static_cast<int32_t>(usc0[g]));
        const auto vsc1 = hn::Set(d32, static_cast<int32_t>(usc1[g]));
        const int off = g * 16;
        for (size_t l = 0; l < 16; l += N8) {
          const auto vx = hn::LoadU(di8, yt.qs + off + l);
          a0 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off + l), vx, zero32), vsc0, a0);
          a1 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + off + l), vx, zero32), vsc1, a1);
        }
      }
    }
    acc0[t] += dx0 * yt.d * static_cast<float>(hn::ReduceSum(d32, a0) - 32 * hn::ReduceSum(d32, dot_sc(usc0, yt.bsums)));
    acc1[t] += dx1 * yt.d * static_cast<float>(hn::ReduceSum(d32, a1) - 32 * hn::ReduceSum(d32, dot_sc(usc1, yt.bsums)));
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

    if (N8 == 32) {
      const hn::Half<decltype(d16)> dh16;
      for (int s = 0; s < 8; ++s) {
        const auto vsc0 = hn::Combine(d16, hn::Set(dh16, usc0[2 * s + 1]), hn::Set(dh16, usc0[2 * s + 0]));
        const auto vsc1 = hn::Combine(d16, hn::Set(dh16, usc1[2 * s + 1]), hn::Set(dh16, usc1[2 * s + 0]));
        const int off = s * 32;
        const auto vw0 = hn::LoadU(du8, uq0 + off);
        const auto vw1 = hn::LoadU(du8, uq1 + off);

        const auto vx0 = hn::LoadU(di8, y0.qs + off);
        a00 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx0), vsc0, a00, a00_1);
        a10 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx0), vsc1, a10, a10_1);

        const auto vx1 = hn::LoadU(di8, y1.qs + off);
        a01 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx1), vsc0, a01, a01_1);
        a11 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx1), vsc1, a11, a11_1);

        const auto vx2 = hn::LoadU(di8, y2.qs + off);
        a02 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx2), vsc0, a02, a02_1);
        a12 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx2), vsc1, a12, a12_1);

        const auto vx3 = hn::LoadU(di8, y3.qs + off);
        a03 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw0, vx3), vsc0, a03, a03_1);
        a13 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, vw1, vx3), vsc1, a13, a13_1);
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = hn::Set(d16, usc0[g]);
        const auto vsc1 = hn::Set(d16, usc1[g]);
        const int off = g * 16;
        for (size_t l = 0; l < 16; l += N8) {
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
    }

    HWY_ALIGN const float yd4[4] = {y0.d, y1.d, y2.d, y3.d};
    ReduceSum4Q6KToAccF32(d32, hn::Add(a00, a00_1), hn::Add(a01, a01_1),
                          hn::Add(a02, a02_1), hn::Add(a03, a03_1),
                          dot_sc(usc0, y0.bsums), dot_sc(usc0, y1.bsums),
                          dot_sc(usc0, y2.bsums), dot_sc(usc0, y3.bsums),
                          dx0, yd4, acc0 + t);
    ReduceSum4Q6KToAccF32(d32, hn::Add(a10, a10_1), hn::Add(a11, a11_1),
                          hn::Add(a12, a12_1), hn::Add(a13, a13_1),
                          dot_sc(usc1, y0.bsums), dot_sc(usc1, y1.bsums),
                          dot_sc(usc1, y2.bsums), dot_sc(usc1, y3.bsums),
                          dx1, yd4, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const BlockQ8K& yt = b_acts[t];
    auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
    auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
    if (N8 == 32) {
      const hn::Half<decltype(d16)> dh16;
      for (int s = 0; s < 8; ++s) {
        const auto vsc0 = hn::Combine(d16, hn::Set(dh16, usc0[2 * s + 1]), hn::Set(dh16, usc0[2 * s + 0]));
        const auto vsc1 = hn::Combine(d16, hn::Set(dh16, usc1[2 * s + 1]), hn::Set(dh16, usc1[2 * s + 0]));
        const int off = s * 32;
        const auto vx = hn::LoadU(di8, yt.qs + off);
        a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off), vx), vsc0, a0, a0_1);
        a1 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + off), vx), vsc1, a1, a1_1);
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = hn::Set(d16, usc0[g]);
        const auto vsc1 = hn::Set(d16, usc1[g]);
        const int off = g * 16;
        for (size_t l = 0; l < 16; l += N8) {
          const auto vx = hn::LoadU(di8, yt.qs + off + l);
          a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off + l), vx), vsc0, a0, a0_1);
          a1 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + off + l), vx), vsc1, a1, a1_1);
        }
      }
    }
    acc0[t] += dx0 * yt.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)) - 32 * hn::ReduceSum(d32, dot_sc(usc0, yt.bsums)));
    acc1[t] += dx1 * yt.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)) - 32 * hn::ReduceSum(d32, dot_sc(usc1, yt.bsums)));
  }
#endif
}

#endif  // HWY_TARGET != HWY_SCALAR

// L1-tiled 2D batched Q6_K GEMM (supports any batch >= 1 with block-major packed BlockQ8K[nb][batch]):
// - Unpacks ql/qh + scales for each pair of weight rows ONCE per block and reuses across up to 64 tokens
// - Isolated zero-spill 2x4 microkernel + vectorized 4-way horizontal reduction
void MatMulBatchQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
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
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  auto unpack_q6k = [&](const BlockQ6K& blk, uint8_t uq[256], int16_t usc[16]) {
    for (int i = 0; i < 16; ++i) usc[i] = static_cast<int16_t>(blk.scales[i]);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = blk.ql + half * 64;
      const uint8_t* qh = blk.qh + half * 32;
      uint8_t* dst = uq + half * 128;
      for (size_t l = 0; l < 32; l += N8) {
        const auto ql0 = hn::LoadU(du8, ql + l);
        const auto ql1 = hn::LoadU(du8, ql + 32 + l);
        const auto qhv = hn::LoadU(du8, qh + l);
        const auto ql0_16 = hn::BitCast(du16, ql0);
        const auto ql1_16 = hn::BitCast(du16, ql1);
        const auto qh_16 = hn::BitCast(du16, qhv);

        hn::StoreU(hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30)),
                   du8, dst + 0 + l);
        hn::StoreU(hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30)),
                   du8, dst + 32 + l);
        hn::StoreU(hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql0_16)), v0f), hn::And(qhv, v30)),
                   du8, dst + 64 + l);
        hn::StoreU(hn::Or(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(ql1_16)), v0f),
                          hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30)),
                   du8, dst + 96 + l);
      }
    }
  };

  auto dot_sc_bsums = [&](const int16_t* usc, const int16_t* bsums) -> int32_t {
    auto c0 = hn::Zero(d32), c1 = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c0 = hn::ReorderWidenMulAccumulate(d32, hn::LoadU(d16, usc + i),
                                         hn::LoadU(d16, bsums + i), c0, c1);
    }
    return hn::ReduceSum(d32, hn::Add(c0, c1));
  };

  HWY_ALIGN float acc[kMTile][kNTile];
  HWY_ALIGN uint8_t uq0[256];
  HWY_ALIGN uint8_t uq1[256];
  HWY_ALIGN int16_t usc0[16];
  HWY_ALIGN int16_t usc1[16];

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
              reinterpret_cast<const BlockQ6K*>(rows_ptr + (r0 + mr + 0) * row_bytes)[b];
          const auto& blk1 =
              reinterpret_cast<const BlockQ6K*>(rows_ptr + (r0 + mr + 1) * row_bytes)[b];
          unpack_q6k(blk0, uq0, usc0);
          unpack_q6k(blk1, uq1, usc1);
          KernelQ6K_2xN(uq0, uq1, usc0, usc1, b_acts,
                        Fp16ToFp32(blk0.d), Fp16ToFp32(blk1.d),
                        n_len, acc[mr + 0], acc[mr + 1]);
        }

        for (; mr < m_len; ++mr) {
          const auto& blk0 =
              reinterpret_cast<const BlockQ6K*>(rows_ptr + (r0 + mr) * row_bytes)[b];
          const float dx0 = Fp16ToFp32(blk0.d);
          unpack_q6k(blk0, uq0, usc0);

          for (int t = 0; t < n_len; ++t) {
            const BlockQ8K& yt = b_acts[t];
#if HYMT_USE_DOT32
            auto a0 = hn::Zero(d32);
            const auto zero32 = hn::Zero(d32);
            if (N8 == 32) {
              const hn::Half<decltype(d32)> dh32;
              for (int s = 0; s < 8; ++s) {
                const auto vsc0 = hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 1])), hn::Set(dh32, static_cast<int32_t>(usc0[2 * s + 0])));
                const int off = s * 32;
                a0 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off), hn::LoadU(di8, yt.qs + off), zero32), vsc0, a0);
              }
            } else {
              for (int g = 0; g < 16; ++g) {
                const auto vsc0 = hn::Set(d32, static_cast<int32_t>(usc0[g]));
                const int off = g * 16;
                for (size_t l = 0; l < 16; l += N8) {
                  a0 = hn::MulAdd(DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + off + l), hn::LoadU(di8, yt.qs + off + l), zero32), vsc0, a0);
                }
              }
            }
            acc[mr][t] += dx0 * yt.d * static_cast<float>(hn::ReduceSum(d32, a0) - 32 * dot_sc_bsums(usc0, yt.bsums));
#else
            auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
            if (N8 == 32) {
              const hn::Half<decltype(d16)> dh16;
              for (int s = 0; s < 8; ++s) {
                const auto vsc0 = hn::Combine(d16, hn::Set(dh16, usc0[2 * s + 1]), hn::Set(dh16, usc0[2 * s + 0]));
                const int off = s * 32;
                a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off), hn::LoadU(di8, yt.qs + off)), vsc0, a0, a0_1);
              }
            } else {
              for (int g = 0; g < 16; ++g) {
                const auto vsc0 = hn::Set(d16, usc0[g]);
                const int off = g * 16;
                for (size_t l = 0; l < 16; l += N8) {
                  a0 = hn::ReorderWidenMulAccumulate(d32, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + off + l), hn::LoadU(di8, yt.qs + off + l)), vsc0, a0, a0_1);
                }
              }
            }
            acc[mr][t] += dx0 * yt.d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)) - 32 * dot_sc_bsums(usc0, yt.bsums));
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
    const auto* x = reinterpret_cast<const BlockQ6K*>(rows_ptr + r * row_bytes);
    for (int t = 0; t < batch; ++t) {
      float sumf = 0.0f;
      for (int b = 0; b < nb; ++b) {
        const BlockQ8K& y = acts[static_cast<size_t>(b) * batch + t];
        const float d = y.d * Fp16ToFp32(x[b].d);
        const uint8_t* ql = x[b].ql;
        const uint8_t* qh = x[b].qh;
        const int8_t* sc = x[b].scales;
        const int8_t* q8 = y.qs;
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
