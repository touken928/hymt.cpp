#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q2_0c.cpp"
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

#if HWY_TARGET != HWY_SCALAR && !HYMT_USE_DOT32
template <class D16, class V16>
HWY_INLINE int32_t ReduceQ2Dot(D16, V16 acc) {
  const hn::Repartition<int32_t, D16> d32;
  return hn::ReduceSum(d32, hn::SumsOf2(acc));
}
#endif

// Pure 8-bit quantized dot product:
// - Dot32 branch (ARM DotProd/SVE, x86 VNNI): single-instruction 8b x 8b -> i32 (sdot / vpdpbusd)
// - Pairwise16 branch (x86 SSE4/AVX2 without VNNI): u8 x i8 -> i16 (vpmaddubsw)
// Algebraic identity: sum((2*q - 3) * x) = 2 * sum(q * x) - 3 * sum(x), with q in {0, 1, 2, 3}.
template <class Row>
HWY_INLINE float DotRow1Q2_0C(Row w_blocks, const ActQ2_0C* x_blocks, int nb,
                              size_t stride = 1) {
#if HWY_TARGET != HWY_SCALAR
#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<uint8_t, decltype(d32)> du8;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const hn::Repartition<uint16_t, decltype(d32)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  float total = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float dw = Fp16ToFp32(w_blocks[b].d);
    const uint8_t* qs = w_blocks[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock) * stride;

    float bsum = 0.0f;
    for (int sb = 0; sb < 2; ++sb) {
      const uint8_t* qptr = qs + sb * 64;
      auto acc = hn::Zero(d32);
      for (size_t i = 0; i < 64; i += N8) {
        const auto vq = hn::LoadU(du8, qptr + i);
        const auto vq16 = hn::BitCast(du16, vq);
        const auto q0 = hn::And(vq, v03);
        const auto q1 = hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03);
        const auto q2 = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03);
        const auto q3 = hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03);

        acc = DotPos8xI8Acc(d32, q0, hn::LoadU(di8, xb[sb * stride].qs0 + i), acc);
        acc = DotPos8xI8Acc(d32, q1, hn::LoadU(di8, xb[sb * stride].qs1 + i), acc);
        acc = DotPos8xI8Acc(d32, q2, hn::LoadU(di8, xb[sb * stride].qs2 + i), acc);
        acc = DotPos8xI8Acc(d32, q3, hn::LoadU(di8, xb[sb * stride].qs3 + i), acc);
      }
      const int32_t isum = 2 * hn::ReduceSum(d32, acc) - 3 * xb[sb * stride].sum;
      bsum += xb[sb * stride].d * static_cast<float>(isum);
    }
    total += dw * bsum;
  }
  return total;
#else
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  float total = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float dw = Fp16ToFp32(w_blocks[b].d);
    const uint8_t* qs = w_blocks[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock) * stride;

    float bsum = 0.0f;
    for (int sb = 0; sb < 2; ++sb) {
      const uint8_t* qptr = qs + sb * 64;
      auto acc = hn::Zero(d16);
      for (size_t i = 0; i < 64; i += N8) {
        const auto vq = hn::LoadU(du8, qptr + i);
        const auto vq16 = hn::BitCast(du16, vq);
        const auto q0 = hn::And(vq, v03);
        const auto q1 = hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03);
        const auto q2 = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03);
        const auto q3 = hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03);

        const auto p0 = hn::SatWidenMulPairwiseAdd(d16, q0, hn::LoadU(di8, xb[sb * stride].qs0 + i));
        const auto p1 = hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, xb[sb * stride].qs1 + i));
        const auto p2 = hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, xb[sb * stride].qs2 + i));
        const auto p3 = hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, xb[sb * stride].qs3 + i));
        acc = hn::Add(acc, hn::Add(hn::Add(p0, p1), hn::Add(p2, p3)));
      }
      const int32_t isum = 2 * ReduceQ2Dot(d16, acc) - 3 * xb[sb * stride].sum;
      bsum += xb[sb * stride].d * static_cast<float>(isum);
    }
    total += dw * bsum;
  }
  return total;
#endif
#else
  float total = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float dw = Fp16ToFp32(w_blocks[b].d);
    const uint8_t* qs = w_blocks[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock) * stride;
    float bsum = 0.0f;
    for (int sb = 0; sb < 2; ++sb) {
      const uint8_t* qptr = qs + sb * 64;
      int32_t s = 0;
      for (int i = 0; i < 64; ++i) {
        const uint8_t q = qptr[i];
        s += static_cast<int32_t>((q >> 0) & 3) * xb[sb * stride].qs0[i] +
             static_cast<int32_t>((q >> 2) & 3) * xb[sb * stride].qs1[i] +
             static_cast<int32_t>((q >> 4) & 3) * xb[sb * stride].qs2[i] +
             static_cast<int32_t>((q >> 6) & 3) * xb[sb * stride].qs3[i];
      }
      bsum += xb[sb * stride].d * static_cast<float>(2 * s - 3 * xb[sb * stride].sum);
    }
    total += dw * bsum;
  }
  return total;
#endif
}

#if HWY_TARGET != HWY_SCALAR
// Four rows share each activation load. Dot32 leaves the middle two
// fields at 4x and 16x scale until reduction. Pairwise16 splits nibbles
// to keep the intermediate sums within int16 range.
template <class Scales, class Quants>
HWY_INLINE void DotFourQ2(Scales scales_at, Quants quants_at,
                          const ActQ2_0C* x_blocks, int nb, float* y_out) {
#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<uint8_t, decltype(d32)> du8;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));
  const auto v0c = hn::Set(du8, static_cast<uint8_t>(12));

  const hn::FixedTag<float, 4> df;
  const hn::FixedTag<int32_t, 4> di4;
  auto total = hn::Zero(df);

  for (int b = 0; b < nb; ++b) {
    const auto scales = scales_at(df, b);

    const uint8_t* qs0 = quants_at(b, 0);
    const uint8_t* qs1 = quants_at(b, 1);
    const uint8_t* qs2 = quants_at(b, 2);
    const uint8_t* qs3 = quants_at(b, 3);
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

    auto block = hn::Zero(df);

    for (int sb = 0; sb < 2; ++sb) {
      const int off = sb * 64;
      const float xd = xb[sb].d;
      const int32_t xsum3 = 3 * xb[sb].sum;

      auto acc0 = hn::Zero(d32);
      auto acc1 = hn::Zero(d32);
      auto acc2 = hn::Zero(d32);
      auto acc3 = hn::Zero(d32);

      auto scaled0 = hn::Zero(d32);
      auto scaled1 = hn::Zero(d32);
      auto scaled2 = hn::Zero(d32);
      auto scaled3 = hn::Zero(d32);

      auto high0 = hn::Zero(d32), high1 = hn::Zero(d32);
      auto high2 = hn::Zero(d32), high3 = hn::Zero(d32);
      const auto v30 = hn::Set(du8, static_cast<uint8_t>(48));
      for (size_t i = 0; i < 64; i += N8) {
        const auto x0 = hn::LoadU(di8, xb[sb].qs0 + i);
        const auto x1 = hn::LoadU(di8, xb[sb].qs1 + i);
        const auto x2 = hn::LoadU(di8, xb[sb].qs2 + i);
        const auto x3 = hn::LoadU(di8, xb[sb].qs3 + i);

        auto dot_row = [&](const uint8_t* qp, auto& unscaled, auto& scaled, auto& high) {
          const auto p = hn::LoadU(du8, qp);
          const auto upper = hn::ShiftRight<6>(p);
          unscaled = DotPos8xI8Acc(d32, hn::And(p, v03), x0, unscaled);
          scaled = DotPos8xI8Acc(d32, hn::And(p, v0c), x1, scaled);
          high = DotPos8xI8Acc(d32, hn::And(p, v30), x2, high);
          unscaled = DotPos8xI8Acc(d32, upper, x3, unscaled);
        };

        dot_row(qs0 + off + i, acc0, scaled0, high0);
        dot_row(qs1 + off + i, acc1, scaled1, high1);
        dot_row(qs2 + off + i, acc2, scaled2, high2);
        dot_row(qs3 + off + i, acc3, scaled3, high3);
      }
      acc0 = hn::Add(acc0, hn::Add(hn::ShiftRight<2>(scaled0), hn::ShiftRight<4>(high0)));
      acc1 = hn::Add(acc1, hn::Add(hn::ShiftRight<2>(scaled1), hn::ShiftRight<4>(high1)));
      acc2 = hn::Add(acc2, hn::Add(hn::ShiftRight<2>(scaled2), hn::ShiftRight<4>(high2)));
      acc3 = hn::Add(acc3, hn::Add(hn::ShiftRight<2>(scaled3), hn::ShiftRight<4>(high3)));

      const auto sums = Hsum4I32ToI32x4(d32, acc0, acc1, acc2, acc3);
      const auto dot = hn::Sub(hn::ShiftLeft<1>(sums), hn::Set(di4, xsum3));
      block = hn::MulAdd(hn::Set(df, xd), hn::ConvertTo(df, dot), block);
    }

    total = hn::MulAdd(scales, block, total);
  }

  hn::StoreU(total, df, y_out);
#else
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<int32_t, decltype(d16)> d32;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const hn::FixedTag<float, 4> df4;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));
  const auto v0c = hn::Set(du8, static_cast<uint8_t>(12));

  auto vtot = hn::Zero(df4);

  for (int b = 0; b < nb; ++b) {
    const uint8_t* qs0 = quants_at(b, 0);
    const uint8_t* qs1 = quants_at(b, 1);
    const uint8_t* qs2 = quants_at(b, 2);
    const uint8_t* qs3 = quants_at(b, 3);
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

    auto vbs = hn::Zero(df4);

    for (int sb = 0; sb < 2; ++sb) {
      const int off = sb * 64;
      const float xd = xb[sb].d;
      const int32_t xsum3 = 3 * xb[sb].sum;

      auto acc0 = hn::Zero(d16);
      auto acc1 = hn::Zero(d16);
      auto acc2 = hn::Zero(d16);
      auto acc3 = hn::Zero(d16);

      auto scaled0 = hn::Zero(d16);
      auto scaled1 = hn::Zero(d16);
      auto scaled2 = hn::Zero(d16);
      auto scaled3 = hn::Zero(d16);

      for (size_t i = 0; i < 64; i += N8) {
        const auto x0 = hn::LoadU(di8, xb[sb].qs0 + i);
        const auto x1 = hn::LoadU(di8, xb[sb].qs1 + i);
        const auto x2 = hn::LoadU(di8, xb[sb].qs2 + i);
        const auto x3 = hn::LoadU(di8, xb[sb].qs3 + i);

        auto dot_row = [&](const uint8_t* qp, auto& unscaled, auto& scaled) {
          const auto p = hn::LoadU(du8, qp);
          const auto upper = hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, p)));
          const auto p0 = hn::SatWidenMulPairwiseAdd(d16, hn::And(p, v03), x0);
          const auto p1 = hn::SatWidenMulPairwiseAdd(d16, hn::And(p, v0c), x1);
          const auto p2 = hn::SatWidenMulPairwiseAdd(d16, hn::And(upper, v03), x2);
          const auto p3 = hn::SatWidenMulPairwiseAdd(d16, hn::And(upper, v0c), x3);
          unscaled = hn::Add(unscaled, hn::Add(p0, p2));
          scaled = hn::Add(scaled, hn::Add(p1, p3));
        };

        dot_row(qs0 + off + i, acc0, scaled0);
        dot_row(qs1 + off + i, acc1, scaled1);
        dot_row(qs2 + off + i, acc2, scaled2);
        dot_row(qs3 + off + i, acc3, scaled3);
      }
      acc0 = hn::Add(acc0, hn::ShiftRight<2>(scaled0));
      acc1 = hn::Add(acc1, hn::ShiftRight<2>(scaled1));
      acc2 = hn::Add(acc2, hn::ShiftRight<2>(scaled2));
      acc3 = hn::Add(acc3, hn::ShiftRight<2>(scaled3));

      // Each scaled lane fits in 16 bits, but the full sub-block sum may not.
      const hn::FixedTag<int32_t, 4> di4;
      const auto sums = [&] {
        if constexpr (hn::MaxLanes(d16) >= 16) {
          return Hsum4I16ToI32x4(d16, acc0, acc1, acc2, acc3);
        } else {
          return Hsum4I32ToI32x4(d32, hn::SumsOf2(acc0), hn::SumsOf2(acc1),
                                  hn::SumsOf2(acc2), hn::SumsOf2(acc3));
        }
      }();
      const auto isum = hn::Sub(hn::ShiftLeft<1>(sums), hn::Set(di4, xsum3));
      vbs = hn::MulAdd(hn::Set(df4, xd), hn::ConvertTo(df4, isum), vbs);
    }

    vtot = hn::MulAdd(scales_at(df4, b), vbs, vtot);
  }

  hn::StoreU(vtot, df4, y_out);
#endif
}

HWY_INLINE void DotRow4Q2_0C(const BlockQ2_0C* w0,
                             const BlockQ2_0C* w1,
                             const BlockQ2_0C* w2,
                             const BlockQ2_0C* w3,
                             const ActQ2_0C* x_blocks,
                             int nb,
                             float* y_out) {
  const BlockQ2_0C* rows[] = {w0, w1, w2, w3};
  DotFourQ2([&](auto df, int b) {
              return Fp16x4ToFp32(df, w0[b].d, w1[b].d, w2[b].d, w3[b].d);
            },
            [&](int b, int lane) { return rows[lane][b].qs; }, x_blocks, nb, y_out);
}
#else
constexpr auto DotRow4Q2_0C = nullptr;
#endif

void MatVecRowsQ2_0CImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                         const void* q_input, int cols, float* y_out) {
  MatVecRows<BlockQ2_0C, DotRow1Q2_0C<const BlockQ2_0C*>, DotRow4Q2_0C>(
      rows_ptr, row_bytes, num_rows, static_cast<const ActQ2_0C*>(q_input), cols / kQk2_0C, y_out);
}

#if HWY_TARGET != HWY_SCALAR

// Dot32 uses a 4x4 tile. Pairwise16 keeps a 4x2 tile to limit register pressure.
HWY_NOINLINE void KernelQ2_0C_4xN(const uint8_t* HWY_RESTRICT uq0,
                                  const uint8_t* HWY_RESTRICT uq1,
                                  const uint8_t* HWY_RESTRICT uq2,
                                  const uint8_t* HWY_RESTRICT uq3,
                                  const ActQ2_0C* HWY_RESTRICT sb_acts,
                                  const float* HWY_RESTRICT scale2,
                                  const float* HWY_RESTRICT bias3,
                                  const uint16_t* HWY_RESTRICT scale_bits,
                                  int n_len,
                                  float* HWY_RESTRICT acc_t_major,
                                  size_t acc_stride) {
  const hn::FixedTag<float, 4> df4;
  const auto vdw = Fp16x4ToFp32(df4, scale_bits);

#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<uint8_t, decltype(d32)> du8;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(du8);

  auto reduce_4rows = [&](auto a0, auto a1, auto a2, auto a3, int t) {
    float* dst = acc_t_major + static_cast<size_t>(t) * acc_stride;
    const auto fsums = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, a0, a1, a2, a3));
    const auto vsc = hn::Set(df4, scale2[t]);
    const auto vbi = hn::Set(df4, bias3[t]);
    hn::StoreU(hn::MulAdd(vdw, hn::MulSub(fsums, vsc, vbi), hn::LoadU(df4, dst)), df4, dst);
  };

  int t = 0;
  // Reuse each weight vector across four tokens and each activation
  // across four rows. Keep the accumulators independent until reduction.
  for (; t + 4 <= n_len; t += 4) {
    const auto* x0 = reinterpret_cast<const int8_t*>(sb_acts + t);
    const auto* x1 = reinterpret_cast<const int8_t*>(sb_acts + t + 1);
    const auto* x2 = reinterpret_cast<const int8_t*>(sb_acts + t + 2);
    const auto* x3 = reinterpret_cast<const int8_t*>(sb_acts + t + 3);
    auto a00 = hn::Zero(d32), a10 = hn::Zero(d32), a20 = hn::Zero(d32), a30 = hn::Zero(d32);
    auto a01 = hn::Zero(d32), a11 = hn::Zero(d32), a21 = hn::Zero(d32), a31 = hn::Zero(d32);
    auto a02 = hn::Zero(d32), a12 = hn::Zero(d32), a22 = hn::Zero(d32), a32 = hn::Zero(d32);
    auto a03 = hn::Zero(d32), a13 = hn::Zero(d32), a23 = hn::Zero(d32), a33 = hn::Zero(d32);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx0 = hn::LoadU(di8, x0 + i);
      const auto vx1 = hn::LoadU(di8, x1 + i);
      const auto vx2 = hn::LoadU(di8, x2 + i);
      const auto vx3 = hn::LoadU(di8, x3 + i);
      auto dot = [&](const uint8_t* w, auto& a, auto& b, auto& c, auto& d) {
        const auto vw = hn::LoadU(du8, w + i);
        a = DotPos8xI8Acc(d32, vw, vx0, a);
        b = DotPos8xI8Acc(d32, vw, vx1, b);
        c = DotPos8xI8Acc(d32, vw, vx2, c);
        d = DotPos8xI8Acc(d32, vw, vx3, d);
      };
      dot(uq0, a00, a01, a02, a03);
      dot(uq1, a10, a11, a12, a13);
      dot(uq2, a20, a21, a22, a23);
      dot(uq3, a30, a31, a32, a33);
    }
    reduce_4rows(a00, a10, a20, a30, t);
    reduce_4rows(a01, a11, a21, a31, t + 1);
    reduce_4rows(a02, a12, a22, a32, t + 2);
    reduce_4rows(a03, a13, a23, a33, t + 3);
  }
  for (; t < n_len; ++t) {
    const int8_t* xp = sb_acts[t].qs0;
    auto a0 = hn::Zero(d32), a1 = hn::Zero(d32), a2 = hn::Zero(d32), a3 = hn::Zero(d32);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx = hn::LoadU(di8, xp + i);
      a0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + i), vx, a0);
      a1 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + i), vx, a1);
      a2 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq2 + i), vx, a2);
      a3 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq3 + i), vx, a3);
    }
    reduce_4rows(a0, a1, a2, a3, t);
  }
#else
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);

  auto reduce_4rows = [&](auto a0, auto a1, auto a2, auto a3, int t) {
    float* dst = acc_t_major + static_cast<size_t>(t) * acc_stride;
    if constexpr (hn::MaxLanes(d16) >= 16) {
      const auto fsums = hn::ConvertTo(df4, Hsum4I16ToI32x4(d16, a0, a1, a2, a3));
      const auto vsc = hn::Set(df4, scale2[t]);
      const auto vbi = hn::Set(df4, bias3[t]);
      hn::StoreU(hn::MulAdd(vdw, hn::MulSub(fsums, vsc, vbi), hn::LoadU(df4, dst)), df4, dst);
    } else {
      dst[0] += hn::ExtractLane(vdw, 0) * (static_cast<float>(ReduceQ2Dot(d16, a0)) * scale2[t] - bias3[t]);
      dst[1] += hn::ExtractLane(vdw, 1) * (static_cast<float>(ReduceQ2Dot(d16, a1)) * scale2[t] - bias3[t]);
      dst[2] += hn::ExtractLane(vdw, 2) * (static_cast<float>(ReduceQ2Dot(d16, a2)) * scale2[t] - bias3[t]);
      dst[3] += hn::ExtractLane(vdw, 3) * (static_cast<float>(ReduceQ2Dot(d16, a3)) * scale2[t] - bias3[t]);
    }
  };

  int t = 0;
  for (; t + 2 <= n_len; t += 2) {
    const int8_t* xp0 = sb_acts[t + 0].qs0;
    const int8_t* xp1 = sb_acts[t + 1].qs0;
    auto a00 = hn::Zero(d16), a10 = hn::Zero(d16), a20 = hn::Zero(d16), a30 = hn::Zero(d16);
    auto a01 = hn::Zero(d16), a11 = hn::Zero(d16), a21 = hn::Zero(d16), a31 = hn::Zero(d16);

#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx0 = hn::LoadU(di8, xp0 + i);
      const auto vx1 = hn::LoadU(di8, xp1 + i);
      const auto vw0 = hn::LoadU(du8, uq0 + i);
      a00 = hn::Add(a00, hn::SatWidenMulPairwiseAdd(d16, vw0, vx0));
      a01 = hn::Add(a01, hn::SatWidenMulPairwiseAdd(d16, vw0, vx1));
      const auto vw1 = hn::LoadU(du8, uq1 + i);
      a10 = hn::Add(a10, hn::SatWidenMulPairwiseAdd(d16, vw1, vx0));
      a11 = hn::Add(a11, hn::SatWidenMulPairwiseAdd(d16, vw1, vx1));
      const auto vw2 = hn::LoadU(du8, uq2 + i);
      a20 = hn::Add(a20, hn::SatWidenMulPairwiseAdd(d16, vw2, vx0));
      a21 = hn::Add(a21, hn::SatWidenMulPairwiseAdd(d16, vw2, vx1));
      const auto vw3 = hn::LoadU(du8, uq3 + i);
      a30 = hn::Add(a30, hn::SatWidenMulPairwiseAdd(d16, vw3, vx0));
      a31 = hn::Add(a31, hn::SatWidenMulPairwiseAdd(d16, vw3, vx1));
    }
    reduce_4rows(a00, a10, a20, a30, t + 0);
    reduce_4rows(a01, a11, a21, a31, t + 1);
  }
  for (; t < n_len; ++t) {
    const int8_t* xp = sb_acts[t].qs0;
    auto a0 = hn::Zero(d16), a1 = hn::Zero(d16), a2 = hn::Zero(d16), a3 = hn::Zero(d16);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx = hn::LoadU(di8, xp + i);
      a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + i), vx));
      a1 = hn::Add(a1, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + i), vx));
      a2 = hn::Add(a2, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq2 + i), vx));
      a3 = hn::Add(a3, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq3 + i), vx));
    }
    reduce_4rows(a0, a1, a2, a3, t);
  }
#endif
}

#endif  // HWY_TARGET != HWY_SCALAR

// Block-major activations share scales and bias across the row tile.
// Each 32-row strip is unpacked ONCE per sub-block across up to 256 tokens,
// then streamed through L1D-resident 32-token activation strips.
#if HWY_TARGET != HWY_SCALAR
template <class RowAt>
HWY_INLINE void BatchQ2(RowAt row_at, size_t num_rows, const ActQ2_0C* acts,
                        int batch, int nb, float* y_out, size_t y_stride) {
  constexpr size_t kMTile = 32;
  constexpr int kNTile = 256;
  constexpr int kNSub = 32;
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  auto unpack_sb = [&](const uint8_t* qptr, uint8_t* uq) {
    for (size_t i = 0; i < 64; i += N8) {
      const auto vq = hn::LoadU(du8, qptr + i);
      hn::StoreU(hn::And(vq, v03), du8, uq + i);
      hn::StoreU(hn::And(hn::ShiftRight<2>(vq), v03), du8, uq + 64 + i);
      hn::StoreU(hn::And(hn::ShiftRight<4>(vq), v03), du8, uq + 128 + i);
      hn::StoreU(hn::ShiftRight<6>(vq), du8, uq + 192 + i);
    }
  };

  HWY_ALIGN float acc[kNTile][kMTile];
  HWY_ALIGN uint8_t uq[kMTile][256];
  HWY_ALIGN uint16_t scale_bits[kMTile];
  HWY_ALIGN float scale2[kNSub];
  HWY_ALIGN float bias3[kNSub];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (int t = 0; t < n_len; ++t) {
        for (size_t mr = 0; mr < m_len; ++mr) acc[t][mr] = 0.0f;
      }

      for (int b = 0; b < nb; ++b) {
        for (int sb = 0; sb < 2; ++sb) {
          const ActQ2_0C* sb_acts_base =
              acts + static_cast<size_t>(b * 2 + sb) * static_cast<size_t>(batch) + t0;

          for (size_t mr = 0; mr < m_len; ++mr) {
            const auto& w = row_at(r0 + mr)[b];
            scale_bits[mr] = w.d;
            unpack_sb(w.qs + sb * 64, uq[mr]);
          }

          for (int ts = 0; ts < n_len; ts += kNSub) {
            const int sub_len = (n_len - ts < kNSub) ? (n_len - ts) : kNSub;
            const ActQ2_0C* sb_acts = sb_acts_base + ts;

            for (int t = 0; t < sub_len; ++t) {
              const float xd = sb_acts[t].d;
              scale2[t] = 2.0f * xd;
              bias3[t] = 3.0f * xd * static_cast<float>(sb_acts[t].sum);
            }

            size_t mr = 0;
            for (; mr + 4 <= m_len; mr += 4) {
              KernelQ2_0C_4xN(uq[mr + 0], uq[mr + 1], uq[mr + 2], uq[mr + 3],
                              sb_acts, scale2, bias3, &scale_bits[mr], sub_len,
                              &acc[ts][mr], kMTile);
            }

            for (; mr < m_len; ++mr) {
              const float dw0 = Fp16ToFp32(scale_bits[mr]);
              for (int t = 0; t < sub_len; ++t) {
#if HYMT_USE_DOT32
                const hn::CappedTag<int32_t, 16> d32;
                auto a0 = hn::Zero(d32);
                for (size_t i = 0; i < 256; i += N8) {
                  a0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq[mr] + i),
                                     hn::LoadU(di8, sb_acts[t].qs0 + i), a0);
                }
                const int32_t dot = hn::ReduceSum(d32, a0);
#else
                auto a0 = hn::Zero(d16);
                for (size_t i = 0; i < 256; i += N8) {
                  a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq[mr] + i),
                                                              hn::LoadU(di8, sb_acts[t].qs0 + i)));
                }
                const int32_t dot = ReduceQ2Dot(d16, a0);
#endif
                acc[ts + t][mr] += dw0 * (static_cast<float>(dot) * scale2[t] - bias3[t]);
              }
            }
          }
        }
      }

      for (int t = 0; t < n_len; ++t) {
        float* yt = y_out + static_cast<size_t>(t0 + t) * y_stride + r0;
        for (size_t mr = 0; mr < m_len; ++mr) {
          yt[mr] = acc[t][mr];
        }
      }
    }
  }
}
#endif

void MatMulBatchQ2_0CImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                          const uint8_t* q_inputs, int batch,
                          int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQk2_0C;
  const auto* acts = reinterpret_cast<const ActQ2_0C*>(q_inputs);
#if HWY_TARGET != HWY_SCALAR
  BatchQ2([&](size_t r) { return reinterpret_cast<const BlockQ2_0C*>(rows_ptr + r * row_bytes); },
          num_rows, acts, batch, nb, y_out, y_stride);
#else
  PackedRows<BlockQ2_0C, DotRow1Q2_0C<const BlockQ2_0C*>>(
      rows_ptr, row_bytes, num_rows, acts, batch, nb, y_out, y_stride);
#endif
}

void ProjectCoarseQ2Impl(const CoarseQ2& w, size_t begin, size_t end, const void* input,
                         int batch, float* out, size_t stride) {
  const auto* acts = static_cast<const ActQ2_0C*>(input);
  size_t r = begin;
#if HWY_TARGET != HWY_SCALAR
  if (batch > 1) {
    BatchQ2([&](size_t i) { return w[begin + i]; }, end - begin, acts,
            batch, w.blocks, out, stride);
    return;
  }
  for (; r < end && r % 4; ++r)
    out[r - begin] = DotRow1Q2_0C(w[r], acts, w.blocks);
  for (; r + 4 <= end; r += 4) {
    const Q2Quad* group = w.groups + (r / 4) * w.blocks;
    DotFourQ2([&](auto df, int b) { return Fp16x4ToFp32(df, group[b].d); },
              [&](int b, int lane) { return group[b].qs[lane]; },
              acts, w.blocks, out + (r - begin));
  }
#endif
  for (; r < end; ++r)
    for (int t = 0; t < batch; ++t)
      out[t * stride + (r - begin)] = DotRow1Q2_0C(w[r], acts + t, w.blocks, batch);
}

#undef HYMT_USE_DOT32

}  // namespace HWY_NAMESPACE
}  // namespace kernels
}  // namespace hymt
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hymt {
namespace kernels {

HWY_EXPORT(ProjectCoarseQ2Impl);
void ProjectCoarseQ2(const CoarseQ2& w, size_t begin, size_t end, const void* input,
                     int batch, float* out, size_t stride) {
  HWY_DYNAMIC_DISPATCH(ProjectCoarseQ2Impl)(w, begin, end, input, batch, out, stride);
}

HWY_EXPORT(MatVecRowsQ2_0CImpl);
HWY_EXPORT(MatMulBatchQ2_0CImpl);

void MatVecRowsQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ2_0CImpl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                      const uint8_t* q_inputs, int batch,
                      int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ2_0CImpl)(rows_ptr, row_bytes, num_rows,
                                             q_inputs, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
