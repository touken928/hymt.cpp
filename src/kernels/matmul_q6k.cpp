#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q6k.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#include "kernels/common/simd_helpers-inl.h"
#include "kernels/common/matmul-inl.h"

#if HWY_TARGET != HWY_SCALAR

template <class D32, class D16>
HWY_INLINE auto ScBsumLanes(D32 d32, D16 d16, const int8_t* sc, const int16_t* bsums) {
  const hn::Rebind<int8_t, D16> di8;
  const size_t N16 = hn::Lanes(d16);
  auto c = hn::Zero(d32);
  for (size_t i = 0; i < 16; i += N16) {
    const auto vsc = hn::PromoteTo(d16, hn::LoadU(di8, sc + i));
    const auto vbs = hn::LoadU(d16, bsums + i);
    c = hn::Add(c, hn::WidenMulPairwiseAdd(d32, vsc, vbs));
  }
  return c;
}

// Unpack 4 x N8 6-bit Q6_K weights from (ql[0..32), ql[32..64), qh[0..32)).
template <class DU8, class VU8>
HWY_INLINE void UnpackQ6KQuad(DU8 du8, VU8 v0f, VU8 v30, const uint8_t* ql, const uint8_t* qh,
                              VU8& q1, VU8& q2, VU8& q3, VU8& q4) {
  const hn::Repartition<uint16_t, DU8> du16;
  const auto ql0 = hn::LoadU(du8, ql);
  const auto ql1 = hn::LoadU(du8, ql + 32);
  const auto qhv = hn::LoadU(du8, qh);
  const auto qh_16 = hn::BitCast(du16, qhv);
  q1 = hn::Or(hn::And(ql0, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<4>(qh_16)), v30));
  q2 = hn::Or(hn::And(ql1, v0f), hn::And(hn::BitCast(du8, hn::ShiftLeft<2>(qh_16)), v30));
  q3 = hn::Or(hn::ShiftRight<4>(ql0), hn::And(qhv, v30));
  q4 = hn::Or(hn::ShiftRight<4>(ql1), hn::And(hn::BitCast(du8, hn::ShiftRight<2>(qh_16)), v30));
}

template <class D32, class D16>
HWY_INLINE auto ScaleVecQ6K(D32 d32, D16 d16, int16_t s) {
#if HYMT_USE_DOT32
  (void)d16;
  return hn::Set(d32, static_cast<int32_t>(s));
#else
  (void)d32;
  return hn::Set(d16, s);
#endif
}

template <class D32, class D16>
HWY_INLINE auto ScalePairQ6K(D32 d32, D16 d16, int16_t lo, int16_t hi) {
#if HYMT_USE_DOT32
  (void)d16;
  const hn::Half<D32> dh32;
  return hn::Combine(d32, hn::Set(dh32, static_cast<int32_t>(hi)),
                     hn::Set(dh32, static_cast<int32_t>(lo)));
#else
  (void)d32;
  const hn::Half<D16> dh16;
  return hn::Combine(d16, hn::Set(dh16, hi), hn::Set(dh16, lo));
#endif
}

template <class D32, class D16, class VU8, class VI8, class VSc, class V32>
HWY_INLINE V32 AccumQ6K(D32 d32, D16 d16, VU8 q, VI8 x, VSc vsc, V32 acc) {
#if HYMT_USE_DOT32
  (void)d16;
  return hn::MulAdd(DotPos8xI8Acc(d32, q, x, hn::Zero(d32)), vsc, acc);
#else
  return hn::Add(acc, hn::WidenMulPairwiseAdd(d32, hn::SatWidenMulPairwiseAdd(d16, q, x), vsc));
#endif
}

#endif  // HWY_TARGET != HWY_SCALAR

HWY_INLINE float DotRow1Q6K(const BlockQ6K* x, const BlockQ8K* y, int nb, size_t stride = 1) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const int32_t c_bsum = hn::ReduceSum(d32, ScBsumLanes(d32, d16, x[b].scales, y[b * stride].bsums));
    auto acc = hn::Zero(d32);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = x[b].ql + half * 64;
      const uint8_t* qh = x[b].qh + half * 32;
      const int8_t* sc = x[b].scales + half * 8;
      const int8_t* q8 = y[b * stride].qs + half * 128;

      if (N8 == 32) {
        hn::Vec<decltype(du8)> q1, q2, q3, q4;
        UnpackQ6KQuad(du8, v0f, v30, ql, qh, q1, q2, q3, q4);
        acc = AccumQ6K(d32, d16, q1, hn::LoadU(di8, q8 + 0), ScalePairQ6K(d32, d16, sc[0], sc[1]), acc);
        acc = AccumQ6K(d32, d16, q2, hn::LoadU(di8, q8 + 32), ScalePairQ6K(d32, d16, sc[2], sc[3]), acc);
        acc = AccumQ6K(d32, d16, q3, hn::LoadU(di8, q8 + 64), ScalePairQ6K(d32, d16, sc[4], sc[5]), acc);
        acc = AccumQ6K(d32, d16, q4, hn::LoadU(di8, q8 + 96), ScalePairQ6K(d32, d16, sc[6], sc[7]), acc);
      } else {
        for (int grp = 0; grp < 2; ++grp) {
          const auto s1 = ScaleVecQ6K(d32, d16, sc[grp + 0]);
          const auto s2 = ScaleVecQ6K(d32, d16, sc[grp + 2]);
          const auto s3 = ScaleVecQ6K(d32, d16, sc[grp + 4]);
          const auto s4 = ScaleVecQ6K(d32, d16, sc[grp + 6]);
          for (size_t l = 0; l < 16; l += N8) {
            const size_t idx = static_cast<size_t>(grp) * 16 + l;
            hn::Vec<decltype(du8)> q1, q2, q3, q4;
            UnpackQ6KQuad(du8, v0f, v30, ql + idx, qh + idx, q1, q2, q3, q4);
            acc = AccumQ6K(d32, d16, q1, hn::LoadU(di8, q8 + idx), s1, acc);
            acc = AccumQ6K(d32, d16, q2, hn::LoadU(di8, q8 + 32 + idx), s2, acc);
            acc = AccumQ6K(d32, d16, q3, hn::LoadU(di8, q8 + 64 + idx), s3, acc);
            acc = AccumQ6K(d32, d16, q4, hn::LoadU(di8, q8 + 96 + idx), s4, acc);
          }
        }
      }
    }
    const int32_t isum = hn::ReduceSum(d32, acc) - 32 * c_bsum;
    sumf += y[b * stride].d * Fp16ToFp32(x[b].d) * static_cast<float>(isum);
  }
  return sumf;
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float d = y[b * stride].d * Fp16ToFp32(x[b].d);
    const uint8_t* ql = x[b].ql;
    const uint8_t* qh = x[b].qh;
    const int8_t* sc = x[b].scales;
    const int8_t* q8 = y[b * stride].qs;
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

#if HWY_TARGET != HWY_SCALAR
// 4-row microkernel for Q6_K across both Dot32 (ARM NEON / SVE / AVX-512 VNNI)
// and Pairwise16 (AVX2 / AVX3): shares activation loads across 4 rows with vectorized
// 4-way reduction and Fp16x4ToFp32 scale conversion.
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
  const hn::FixedTag<float, 4> df4;
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

#if HYMT_USE_DOT32
  const size_t N8 = hn::Lanes(du8);
  if (N8 != 32 && N8 != 16) {
    y_out[0] = DotRow1Q6K(r0, y, nb);
    y_out[1] = DotRow1Q6K(r1, y, nb);
    y_out[2] = DotRow1Q6K(r2, y, nb);
    y_out[3] = DotRow1Q6K(r3, y, nb);
    return;
  }

  auto vtot = hn::Zero(df4);

  for (int b = 0; b < nb; ++b) {
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32);
    auto a3 = hn::Zero(d32);

    for (int half = 0; half < 2; ++half) {
      const int8_t* q8 = y[b].qs + half * 128;
      if (N8 == 32) {
        const auto x0 = hn::LoadU(di8, q8 + 0);
        const auto x1 = hn::LoadU(di8, q8 + 32);
        const auto x2 = hn::LoadU(di8, q8 + 64);
        const auto x3 = hn::LoadU(di8, q8 + 96);

        auto dot_half32 = [&](const BlockQ6K& blk, auto& acc) {
          const int8_t* sc = blk.scales + half * 8;
          hn::Vec<decltype(du8)> q1, q2, q3, q4;
          UnpackQ6KQuad(du8, v0f, v30, blk.ql + half * 64, blk.qh + half * 32, q1, q2, q3, q4);
          acc = AccumQ6K(d32, d16, q1, x0, ScalePairQ6K(d32, d16, sc[0], sc[1]), acc);
          acc = AccumQ6K(d32, d16, q2, x1, ScalePairQ6K(d32, d16, sc[2], sc[3]), acc);
          acc = AccumQ6K(d32, d16, q3, x2, ScalePairQ6K(d32, d16, sc[4], sc[5]), acc);
          acc = AccumQ6K(d32, d16, q4, x3, ScalePairQ6K(d32, d16, sc[6], sc[7]), acc);
        };

        dot_half32(r0[b], a0);
        dot_half32(r1[b], a1);
        dot_half32(r2[b], a2);
        dot_half32(r3[b], a3);
      } else {
        for (int grp = 0; grp < 2; ++grp) {
          const size_t idx = static_cast<size_t>(grp) * 16;
          const auto x0 = hn::LoadU(di8, q8 + idx);
          const auto x1 = hn::LoadU(di8, q8 + 32 + idx);
          const auto x2 = hn::LoadU(di8, q8 + 64 + idx);
          const auto x3 = hn::LoadU(di8, q8 + 96 + idx);

          auto dot_grp = [&](const BlockQ6K& blk, auto& acc) {
            const int8_t* sc = blk.scales + half * 8;
            hn::Vec<decltype(du8)> q1, q2, q3, q4;
            UnpackQ6KQuad(du8, v0f, v30, blk.ql + half * 64 + idx, blk.qh + half * 32 + idx,
                          q1, q2, q3, q4);
            acc = AccumQ6K(d32, d16, q1, x0, ScaleVecQ6K(d32, d16, sc[grp + 0]), acc);
            acc = AccumQ6K(d32, d16, q2, x1, ScaleVecQ6K(d32, d16, sc[grp + 2]), acc);
            acc = AccumQ6K(d32, d16, q3, x2, ScaleVecQ6K(d32, d16, sc[grp + 4]), acc);
            acc = AccumQ6K(d32, d16, q4, x3, ScaleVecQ6K(d32, d16, sc[grp + 6]), acc);
          };

          dot_grp(r0[b], a0);
          dot_grp(r1[b], a1);
          dot_grp(r2[b], a2);
          dot_grp(r3[b], a3);
        }
      }
    }

    const auto c0 = ScBsumLanes(d32, d16, r0[b].scales, y[b].bsums);
    const auto c1 = ScBsumLanes(d32, d16, r1[b].scales, y[b].bsums);
    const auto c2 = ScBsumLanes(d32, d16, r2[b].scales, y[b].bsums);
    const auto c3 = ScBsumLanes(d32, d16, r3[b].scales, y[b].bsums);
    const auto dots = hn::Sub(Hsum4I32ToI32x4(d32, a0, a1, a2, a3),
                              hn::ShiftLeft<5>(Hsum4I32ToI32x4(d32, c0, c1, c2, c3)));
    const auto yd = hn::Set(df4, y[b].d);
    const auto vdw = Fp16x4ToFp32(df4, r0[b].d, r1[b].d, r2[b].d, r3[b].d);
    vtot = hn::MulAdd(hn::Mul(yd, vdw), hn::ConvertTo(df4, dots), vtot);
  }

  hn::StoreU(vtot, df4, y_out);
#else
  if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(du8) == 32) {
    const hn::Half<decltype(di8)> di8_half;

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
          const auto sc_dup = hn::BitCast(
              du8, half == 0 ? hn::ConcatLowerLower(d16, sc_all, sc_all)
                             : hn::ConcatUpperUpper(d16, sc_all, sc_all));
          hn::Vec<decltype(du8)> q1, q2, q3, q4;
          UnpackQ6KQuad(du8, v0f, v30, blk.ql + half * 64, blk.qh + half * 32, q1, q2, q3, q4);
          acc = AccumQ6K(d32, d16, q1, x0, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m0)), acc);
          acc = AccumQ6K(d32, d16, q2, x1, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m1)), acc);
          acc = AccumQ6K(d32, d16, q3, x2, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m2)), acc);
          acc = AccumQ6K(d32, d16, q4, x3, hn::BitCast(d16, hn::TableLookupBytes(sc_dup, m3)), acc);
        };

        dot_half(r0[b], sc0, a0);
        dot_half(r1[b], sc1, a1);
        dot_half(r2[b], sc2, a2);
        dot_half(r3[b], sc3, a3);
      }

      const auto sums = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, a0, a1, a2, a3));
      const auto yd = hn::Set(df4, y[b].d);
      const auto vdw = Fp16x4ToFp32(df4, r0[b].d, r1[b].d, r2[b].d, r3[b].d);
      vtot = hn::MulAdd(hn::Mul(yd, vdw), sums, vtot);
    }

    hn::StoreU(vtot, df4, y_out);
  } else {
    y_out[0] = DotRow1Q6K(r0, y, nb);
    y_out[1] = DotRow1Q6K(r1, y, nb);
    y_out[2] = DotRow1Q6K(r2, y, nb);
    y_out[3] = DotRow1Q6K(r3, y, nb);
  }
#endif
}
#else
constexpr auto DotRow4Q6K = nullptr;
#endif

void MatVecRowsQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                       const void* q_input, int cols, float* y_out) {
  MatVecRows<BlockQ6K, DotRow1Q6K, DotRow4Q6K>(
      rows_ptr, row_bytes, num_rows, static_cast<const BlockQ8K*>(q_input), cols / kQkK, y_out);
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
    auto c = hn::Zero(d32);
    for (size_t i = 0; i < 16; i += N16) {
      c = hn::Add(c, hn::WidenMulPairwiseAdd(d32, hn::LoadU(d16, usc + i),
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

    auto accum_2x4 = [&](size_t off, auto vsc0, auto vsc1) {
      const auto vw0 = hn::LoadU(du8, uq0 + off);
      const auto vw1 = hn::LoadU(du8, uq1 + off);
      const auto vx0 = hn::LoadU(di8, y0.qs + off);
      a00 = AccumQ6K(d32, d16, vw0, vx0, vsc0, a00);
      a10 = AccumQ6K(d32, d16, vw1, vx0, vsc1, a10);
      const auto vx1 = hn::LoadU(di8, y1.qs + off);
      a01 = AccumQ6K(d32, d16, vw0, vx1, vsc0, a01);
      a11 = AccumQ6K(d32, d16, vw1, vx1, vsc1, a11);
      const auto vx2 = hn::LoadU(di8, y2.qs + off);
      a02 = AccumQ6K(d32, d16, vw0, vx2, vsc0, a02);
      a12 = AccumQ6K(d32, d16, vw1, vx2, vsc1, a12);
      const auto vx3 = hn::LoadU(di8, y3.qs + off);
      a03 = AccumQ6K(d32, d16, vw0, vx3, vsc0, a03);
      a13 = AccumQ6K(d32, d16, vw1, vx3, vsc1, a13);
    };

    if (N8 == 32) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (int s = 0; s < 8; ++s) {
        accum_2x4(static_cast<size_t>(s) * 32,
                  ScalePairQ6K(d32, d16, usc0[2 * s], usc0[2 * s + 1]),
                  ScalePairQ6K(d32, d16, usc1[2 * s], usc1[2 * s + 1]));
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = ScaleVecQ6K(d32, d16, usc0[g]);
        const auto vsc1 = ScaleVecQ6K(d32, d16, usc1[g]);
        for (size_t l = 0; l < 16; l += N8) {
          accum_2x4(static_cast<size_t>(g) * 16 + l, vsc0, vsc1);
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
    auto accum_2x1 = [&](size_t off, auto vsc0, auto vsc1) {
      const auto vx = hn::LoadU(di8, yt.qs + off);
      a0 = AccumQ6K(d32, d16, hn::LoadU(du8, uq0 + off), vx, vsc0, a0);
      a1 = AccumQ6K(d32, d16, hn::LoadU(du8, uq1 + off), vx, vsc1, a1);
    };
    if (N8 == 32) {
      for (int s = 0; s < 8; ++s) {
        accum_2x1(static_cast<size_t>(s) * 32,
                  ScalePairQ6K(d32, d16, usc0[2 * s], usc0[2 * s + 1]),
                  ScalePairQ6K(d32, d16, usc1[2 * s], usc1[2 * s + 1]));
      }
    } else {
      for (int g = 0; g < 16; ++g) {
        const auto vsc0 = ScaleVecQ6K(d32, d16, usc0[g]);
        const auto vsc1 = ScaleVecQ6K(d32, d16, usc1[g]);
        for (size_t l = 0; l < 16; l += N8) {
          accum_2x1(static_cast<size_t>(g) * 16 + l, vsc0, vsc1);
        }
      }
    }
    acc0[t] += dx0 * yt.d * static_cast<float>(hn::ReduceSum(d32, a0) - 32 * hn::ReduceSum(d32, dot_sc(usc0, yt.bsums)));
    acc1[t] += dx1 * yt.d * static_cast<float>(hn::ReduceSum(d32, a1) - 32 * hn::ReduceSum(d32, dot_sc(usc1, yt.bsums)));
  }
}

#endif  // HWY_TARGET != HWY_SCALAR

// L1-tiled 2D batched Q6_K GEMM (supports any batch >= 1 with block-major packed BlockQ8K[nb][batch]):
// - Unpacks ql/qh + scales for each 16-row strip ONCE per block across up to 256 tokens
// - Streams activations in L1D-resident 32-token strips through zero-spill 2x4 microkernel
void MatMulBatchQ6KImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const uint8_t* q_inputs, int batch,
                        int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQkK;
  const auto* acts = reinterpret_cast<const BlockQ8K*>(q_inputs);
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 8> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const size_t N8 = hn::Lanes(du8);
  const auto v0f = hn::Set(du8, static_cast<uint8_t>(0x0F));
  const auto v30 = hn::Set(du8, static_cast<uint8_t>(0x30));

  auto unpack_q6k = [&](const BlockQ6K& blk, uint8_t uq[256], int16_t usc[16]) {
    for (int i = 0; i < 16; ++i) usc[i] = static_cast<int16_t>(blk.scales[i]);
    for (int half = 0; half < 2; ++half) {
      const uint8_t* ql = blk.ql + half * 64;
      const uint8_t* qh = blk.qh + half * 32;
      uint8_t* dst = uq + half * 128;
      for (size_t l = 0; l < 32; l += N8) {
        hn::Vec<decltype(du8)> q1, q2, q3, q4;
        UnpackQ6KQuad(du8, v0f, v30, ql + l, qh + l, q1, q2, q3, q4);
        hn::StoreU(q1, du8, dst + 0 + l);
        hn::StoreU(q2, du8, dst + 32 + l);
        hn::StoreU(q3, du8, dst + 64 + l);
        hn::StoreU(q4, du8, dst + 96 + l);
      }
    }
  };

  HWY_ALIGN uint8_t uq[kRowTile][256];
  HWY_ALIGN int16_t usc[kRowTile][16];
  HWY_ALIGN float dx[kRowTile];

  auto tile = [&](auto weight, const BlockQ8K* input, size_t m, int n, auto& acc) {
    for (size_t r = 0; r < m; ++r) {
      const auto& blk = weight(r);
      dx[r] = Fp16ToFp32(blk.d);
      unpack_q6k(blk, uq[r], usc[r]);
    }
    // Reuse each unpacked block across the full token tile.
    constexpr int kSub = 32;
    for (int t = 0; t < n; t += kSub) {
      const int len = std::min(kSub, n - t);
      for (size_t r = 0; r < m; r += 2) {
        KernelQ6K_2xN(uq[r], uq[r + 1], usc[r], usc[r + 1], input + t,
                      dx[r], dx[r + 1], len, acc[r] + t, acc[r + 1] + t);
      }
    }
  };
#else
  constexpr auto tile = nullptr;
#endif
  PackedMatMul<BlockQ6K, DotRow1Q6K>(rows_ptr, row_bytes, num_rows, acts, batch, nb,
                                      y_out, y_stride, tile);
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
                    const uint8_t* q_inputs, int batch,
                    int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ6KImpl)(rows_ptr, row_bytes, num_rows,
                                           q_inputs, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
