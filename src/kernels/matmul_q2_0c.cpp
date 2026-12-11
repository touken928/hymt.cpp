#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q2_0c.cpp"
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
HWY_INLINE float DotRow1Q2_0C(const BlockQ2_0C* w_blocks, const ActQ2_0C* x_blocks, int nb) {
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
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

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

        acc = DotPos8xI8Acc(d32, q0, hn::LoadU(di8, xb[sb].qs0 + i), acc);
        acc = DotPos8xI8Acc(d32, q1, hn::LoadU(di8, xb[sb].qs1 + i), acc);
        acc = DotPos8xI8Acc(d32, q2, hn::LoadU(di8, xb[sb].qs2 + i), acc);
        acc = DotPos8xI8Acc(d32, q3, hn::LoadU(di8, xb[sb].qs3 + i), acc);
      }
      const int32_t isum = 2 * hn::ReduceSum(d32, acc) - 3 * xb[sb].sum;
      bsum += xb[sb].d * static_cast<float>(isum);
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
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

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

        const auto p0 = hn::SatWidenMulPairwiseAdd(d16, q0, hn::LoadU(di8, xb[sb].qs0 + i));
        const auto p1 = hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, xb[sb].qs1 + i));
        const auto p2 = hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, xb[sb].qs2 + i));
        const auto p3 = hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, xb[sb].qs3 + i));
        acc = hn::Add(acc, hn::Add(hn::Add(p0, p1), hn::Add(p2, p3)));
      }
      const int32_t isum = 2 * ReduceQ2Dot(d16, acc) - 3 * xb[sb].sum;
      bsum += xb[sb].d * static_cast<float>(isum);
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
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);
    float bsum = 0.0f;
    for (int sb = 0; sb < 2; ++sb) {
      const uint8_t* qptr = qs + sb * 64;
      int32_t s = 0;
      for (int i = 0; i < 64; ++i) {
        const uint8_t q = qptr[i];
        s += static_cast<int32_t>((q >> 0) & 3) * xb[sb].qs0[i] +
             static_cast<int32_t>((q >> 2) & 3) * xb[sb].qs1[i] +
             static_cast<int32_t>((q >> 4) & 3) * xb[sb].qs2[i] +
             static_cast<int32_t>((q >> 6) & 3) * xb[sb].qs3[i];
      }
      bsum += xb[sb].d * static_cast<float>(2 * s - 3 * xb[sb].sum);
    }
    total += dw * bsum;
  }
  return total;
#endif
}

// Four rows share each activation load. Split each packed byte into nibbles
// once. Within a nibble, accumulate bits 2–3 at their original scale (4*q)
// and divide that accumulator by four after the dot loop.
HWY_INLINE void DotRow4Q2_0C(const BlockQ2_0C* w0,
                             const BlockQ2_0C* w1,
                             const BlockQ2_0C* w2,
                             const BlockQ2_0C* w3,
                             const ActQ2_0C* x_blocks,
                             int nb,
                             float* y_out) {
#if HWY_TARGET != HWY_SCALAR
#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<uint8_t, decltype(d32)> du8;
  const hn::Repartition<int8_t, decltype(d32)> di8;
#if !(HWY_TARGET & HWY_ALL_NEON) || !HWY_ARCH_ARM_A64
  const hn::Repartition<uint16_t, decltype(d32)> du16;
#endif
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));
  const auto v0c = hn::Set(du8, static_cast<uint8_t>(12));

#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
  const hn::Rebind<float, decltype(d32)> df;
  const hn::Rebind<hwy::float16_t, decltype(d32)> df16;
  const hn::Rebind<uint16_t, decltype(d32)> du16_scales;
  auto total = hn::Zero(df);
#else
  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#endif

  for (int b = 0; b < nb; ++b) {
#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
    const uint16_t scale_bits[] = {w0[b].d, w1[b].d, w2[b].d, w3[b].d};
    const auto scales = hn::PromoteTo(df, hn::BitCast(df16, hn::LoadU(du16_scales, scale_bits)));
#else
    const float dw0 = Fp16ToFp32(w0[b].d);
    const float dw1 = Fp16ToFp32(w1[b].d);
    const float dw2 = Fp16ToFp32(w2[b].d);
    const float dw3 = Fp16ToFp32(w3[b].d);
#endif

    const uint8_t* qs0 = w0[b].qs;
    const uint8_t* qs1 = w1[b].qs;
    const uint8_t* qs2 = w2[b].qs;
    const uint8_t* qs3 = w3[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
    auto block = hn::Zero(df);
#else
    float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;
#endif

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

      for (size_t i = 0; i < 64; i += N8) {
        const auto x0 = hn::LoadU(di8, xb[sb].qs0 + i);
        const auto x1 = hn::LoadU(di8, xb[sb].qs1 + i);
        const auto x2 = hn::LoadU(di8, xb[sb].qs2 + i);
        const auto x3 = hn::LoadU(di8, xb[sb].qs3 + i);

        auto dot_row = [&](const uint8_t* qp, auto& unscaled, auto& scaled) {
          const auto p = hn::LoadU(du8, qp);
#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
          const auto upper = hn::ShiftRight<4>(p);
#else
          const auto upper = hn::BitCast(du8, hn::ShiftRight<4>(hn::BitCast(du16, p)));
#endif
          unscaled = DotPos8xI8Acc(d32, hn::And(p, v03), x0, unscaled);
          scaled = DotPos8xI8Acc(d32, hn::And(p, v0c), x1, scaled);
          unscaled = DotPos8xI8Acc(d32, hn::And(upper, v03), x2, unscaled);
          scaled = DotPos8xI8Acc(d32, hn::And(upper, v0c), x3, scaled);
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

#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
      const hn::Vec<decltype(d32)> sums{
          vpaddq_s32(vpaddq_s32(acc0.raw, acc1.raw), vpaddq_s32(acc2.raw, acc3.raw))};
      const auto dot = hn::Sub(hn::ShiftLeft<1>(sums), hn::Set(d32, xsum3));
      block = hn::MulAdd(hn::Set(df, xd), hn::ConvertTo(df, dot), block);
#else
      bs0 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc0) - xsum3);
      bs1 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc1) - xsum3);
      bs2 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc2) - xsum3);
      bs3 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc3) - xsum3);
#endif
    }

#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
    total = hn::MulAdd(scales, block, total);
#else
    tot0 += dw0 * bs0;
    tot1 += dw1 * bs1;
    tot2 += dw2 * bs2;
    tot3 += dw3 * bs3;
#endif
  }

#if (HWY_TARGET & HWY_ALL_NEON) && HWY_ARCH_ARM_A64
  hn::StoreU(total, df, y_out);
#else
  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#endif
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
    const uint8_t* qs0 = w0[b].qs;
    const uint8_t* qs1 = w1[b].qs;
    const uint8_t* qs2 = w2[b].qs;
    const uint8_t* qs3 = w3[b].qs;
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

    vtot = hn::MulAdd(Fp16x4ToFp32(df4, w0[b].d, w1[b].d, w2[b].d, w3[b].d), vbs, vtot);
  }

  hn::StoreU(vtot, df4, y_out);
#endif
#else
  y_out[0] = DotRow1Q2_0C(w0, x_blocks, nb);
  y_out[1] = DotRow1Q2_0C(w1, x_blocks, nb);
  y_out[2] = DotRow1Q2_0C(w2, x_blocks, nb);
  y_out[3] = DotRow1Q2_0C(w3, x_blocks, nb);
#endif
}

void MatVecRowsQ2_0CImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                         const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQk2_0C;
  const auto* x_blocks = static_cast<const ActQ2_0C*>(q_input);
  size_t r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    DotRow4Q2_0C(reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r + 0) * row_bytes),
                 reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r + 1) * row_bytes),
                 reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r + 2) * row_bytes),
                 reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r + 3) * row_bytes),
                 x_blocks, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q2_0C(reinterpret_cast<const BlockQ2_0C*>(rows_ptr + r * row_bytes),
                            x_blocks, nb);
  }
}

#if HWY_TARGET != HWY_SCALAR

// Vectorized 4-way horizontal reduction: 4 x int32[N32] -> 4 x float accumulate.
template <class D32, class V32>
HWY_INLINE void ReduceSum4I32ToAccF32(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3,
                                      float dw, const float* scale2, const float* bias3,
                                      float* acc_out) {
  const hn::FixedTag<float, 4> df4;
  const auto fsums = hn::ConvertTo(df4, Hsum4I32ToI32x4(d32, v0, v1, v2, v3));
  const auto vsc = hn::LoadU(df4, scale2);
  const auto vbi = hn::LoadU(df4, bias3);
  hn::StoreU(hn::MulAdd(hn::Set(df4, dw), hn::MulSub(fsums, vsc, vbi), hn::LoadU(df4, acc_out)),
             df4, acc_out);
}

#if !HYMT_USE_DOT32
// Vectorized 4-way horizontal reduction for int16 accumulators (Pairwise16 branch).
template <class D16, class V16>
HWY_INLINE void ReduceSum4I16ToAccF32(D16 d16, V16 a0, V16 a1, V16 a2, V16 a3,
                                      float dw, const float* scale2, const float* bias3,
                                      float* acc_out) {
  const hn::Repartition<int32_t, D16> d32;
  if constexpr (hn::MaxLanes(d16) >= 16) {
    const hn::FixedTag<float, 4> df4;
    const auto fsums = hn::ConvertTo(df4, Hsum4I16ToI32x4(d16, a0, a1, a2, a3));
    const auto vsc = hn::LoadU(df4, scale2);
    const auto vbi = hn::LoadU(df4, bias3);
    hn::StoreU(hn::MulAdd(hn::Set(df4, dw), hn::MulSub(fsums, vsc, vbi), hn::LoadU(df4, acc_out)),
               df4, acc_out);
  } else {
    const auto ones16 = hn::Set(d16, static_cast<int16_t>(1));
    const auto v0 = hn::WidenMulPairwiseAdd(d32, a0, ones16);
    const auto v1 = hn::WidenMulPairwiseAdd(d32, a1, ones16);
    const auto v2 = hn::WidenMulPairwiseAdd(d32, a2, ones16);
    const auto v3 = hn::WidenMulPairwiseAdd(d32, a3, ones16);
    ReduceSum4I32ToAccF32(d32, v0, v1, v2, v3, dw, scale2, bias3, acc_out);
  }
}
#endif

// Isolated zero-spill 4x2 microkernel for Q2_0C (supports both Dot32 and Pairwise16).
HWY_NOINLINE void KernelQ2_0C_4xN(const uint8_t* HWY_RESTRICT uq0,
                                  const uint8_t* HWY_RESTRICT uq1,
                                  const uint8_t* HWY_RESTRICT uq2,
                                  const uint8_t* HWY_RESTRICT uq3,
                                  const ActQ2_0C* HWY_RESTRICT sb_acts,
                                  const float* HWY_RESTRICT scale2,
                                  const float* HWY_RESTRICT bias3,
                                  const float* HWY_RESTRICT dw4,
                                  int n_len,
                                  float* HWY_RESTRICT acc_t_major,
                                  size_t acc_stride) {
  const hn::FixedTag<float, 4> df4;
  const auto vdw = hn::LoadU(df4, dw4);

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
  for (; t + 2 <= n_len; t += 2) {
    const int8_t* xp0 = sb_acts[t + 0].qs0;
    const int8_t* xp1 = sb_acts[t + 1].qs0;
    auto a00 = hn::Zero(d32), a10 = hn::Zero(d32), a20 = hn::Zero(d32), a30 = hn::Zero(d32);
    auto a01 = hn::Zero(d32), a11 = hn::Zero(d32), a21 = hn::Zero(d32), a31 = hn::Zero(d32);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx0 = hn::LoadU(di8, xp0 + i);
      const auto vx1 = hn::LoadU(di8, xp1 + i);
      const auto vw0 = hn::LoadU(du8, uq0 + i);
      a00 = DotPos8xI8Acc(d32, vw0, vx0, a00);
      a01 = DotPos8xI8Acc(d32, vw0, vx1, a01);
      const auto vw1 = hn::LoadU(du8, uq1 + i);
      a10 = DotPos8xI8Acc(d32, vw1, vx0, a10);
      a11 = DotPos8xI8Acc(d32, vw1, vx1, a11);
      const auto vw2 = hn::LoadU(du8, uq2 + i);
      a20 = DotPos8xI8Acc(d32, vw2, vx0, a20);
      a21 = DotPos8xI8Acc(d32, vw2, vx1, a21);
      const auto vw3 = hn::LoadU(du8, uq3 + i);
      a30 = DotPos8xI8Acc(d32, vw3, vx0, a30);
      a31 = DotPos8xI8Acc(d32, vw3, vx1, a31);
    }
    reduce_4rows(a00, a10, a20, a30, t + 0);
    reduce_4rows(a01, a11, a21, a31, t + 1);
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
      dst[0] += dw4[0] * (static_cast<float>(ReduceQ2Dot(d16, a0)) * scale2[t] - bias3[t]);
      dst[1] += dw4[1] * (static_cast<float>(ReduceQ2Dot(d16, a1)) * scale2[t] - bias3[t]);
      dst[2] += dw4[2] * (static_cast<float>(ReduceQ2Dot(d16, a2)) * scale2[t] - bias3[t]);
      dst[3] += dw4[3] * (static_cast<float>(ReduceQ2Dot(d16, a3)) * scale2[t] - bias3[t]);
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

// L1-tiled 2D batched Q2_0C GEMM (supports any batch >= 1 with block-major packed ActQ2_0C[num_sb][batch]):
// - Unpacks each pair of weight rows ONCE per subblock and reuses across all tokens in the tile (up to 64x reuse!)
// - Activations for one subblock (~18 KB for batch=64) stay 100% resident in L1D across kMTile=8 rows
// - Isolated zero-spill 2x4 microkernel + vectorized 4-way horizontal reduction
void MatMulBatchQ2_0CImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                          const uint8_t* q_inputs, size_t /*q_stride*/, int batch,
                          int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQk2_0C;
  const auto* acts = reinterpret_cast<const ActQ2_0C*>(q_inputs);
  constexpr size_t kMTile = 16;
  constexpr int kNTile = 64;

#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  auto unpack_sb = [&](const uint8_t* qptr, uint8_t* uq) {
    for (size_t i = 0; i < 64; i += N8) {
      const auto vq = hn::LoadU(du8, qptr + i);
      const auto vq16 = hn::BitCast(du16, vq);
      hn::StoreU(hn::And(vq, v03), du8, uq + 0 + i);
      hn::StoreU(hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03), du8, uq + 64 + i);
      hn::StoreU(hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03), du8, uq + 128 + i);
      hn::StoreU(hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03), du8, uq + 192 + i);
    }
  };

  HWY_ALIGN float acc[kNTile][kMTile];
  HWY_ALIGN float scale2[kNTile];
  HWY_ALIGN float bias3[kNTile];
  HWY_ALIGN uint8_t uq[4][256];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (int t = 0; t < n_len; ++t) {
        for (size_t mr = 0; mr < m_len; ++mr) acc[t][mr] = 0.0f;
      }

      for (int b = 0; b < nb; ++b) {
        for (int sb = 0; sb < 2; ++sb) {
          const ActQ2_0C* sb_acts =
              acts + static_cast<size_t>(b * 2 + sb) * static_cast<size_t>(batch) + t0;
          for (int t = 0; t < n_len; ++t) {
            const float xd = sb_acts[t].d;
            scale2[t] = 2.0f * xd;
            bias3[t] = 3.0f * xd * static_cast<float>(sb_acts[t].sum);
          }

          size_t mr = 0;
          for (; mr + 4 <= m_len; mr += 4) {
            HWY_ALIGN float dw4[4];
            for (int r = 0; r < 4; ++r) {
              const auto* w =
                  reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r0 + mr + r) * row_bytes) + b;
              dw4[r] = Fp16ToFp32(w->d);
              unpack_sb(w->qs + sb * 64, uq[r]);
            }
            KernelQ2_0C_4xN(uq[0], uq[1], uq[2], uq[3], sb_acts, scale2, bias3, dw4, n_len,
                            &acc[0][mr], kMTile);
          }

          for (; mr < m_len; ++mr) {
            const auto* w0 =
                reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r0 + mr) * row_bytes) + b;
            const float dw0 = Fp16ToFp32(w0->d);
            unpack_sb(w0->qs + sb * 64, uq[0]);

#if HYMT_USE_DOT32
            const hn::CappedTag<int32_t, 16> d32;
            int t = 0;
            for (; t + 4 <= n_len; t += 4) {
              auto a0 = hn::Zero(d32), a1 = hn::Zero(d32), a2 = hn::Zero(d32), a3 = hn::Zero(d32);
              for (size_t i = 0; i < 256; i += N8) {
                const auto vw = hn::LoadU(du8, uq[0] + i);
                a0 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 0].qs0 + i), a0);
                a1 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 1].qs0 + i), a1);
                a2 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 2].qs0 + i), a2);
                a3 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 3].qs0 + i), a3);
              }
              HWY_ALIGN float tmp[4] = {acc[t + 0][mr], acc[t + 1][mr], acc[t + 2][mr], acc[t + 3][mr]};
              ReduceSum4I32ToAccF32(d32, a0, a1, a2, a3, dw0, scale2 + t, bias3 + t, tmp);
              acc[t + 0][mr] = tmp[0]; acc[t + 1][mr] = tmp[1];
              acc[t + 2][mr] = tmp[2]; acc[t + 3][mr] = tmp[3];
            }
            for (; t < n_len; ++t) {
              auto a0 = hn::Zero(d32);
              for (size_t i = 0; i < 256; i += N8) {
                a0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq[0] + i),
                                   hn::LoadU(di8, sb_acts[t].qs0 + i), a0);
              }
              acc[t][mr] += dw0 * (static_cast<float>(hn::ReduceSum(d32, a0)) * scale2[t] - bias3[t]);
            }
#else
            int t = 0;
            for (; t + 4 <= n_len; t += 4) {
              auto a0 = hn::Zero(d16), a1 = hn::Zero(d16), a2 = hn::Zero(d16), a3 = hn::Zero(d16);
              for (size_t i = 0; i < 256; i += N8) {
                const auto vw = hn::LoadU(du8, uq[0] + i);
                a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 0].qs0 + i)));
                a1 = hn::Add(a1, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 1].qs0 + i)));
                a2 = hn::Add(a2, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 2].qs0 + i)));
                a3 = hn::Add(a3, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 3].qs0 + i)));
              }
              HWY_ALIGN float tmp[4] = {acc[t + 0][mr], acc[t + 1][mr], acc[t + 2][mr], acc[t + 3][mr]};
              ReduceSum4I16ToAccF32(d16, a0, a1, a2, a3, dw0, scale2 + t, bias3 + t, tmp);
              acc[t + 0][mr] = tmp[0]; acc[t + 1][mr] = tmp[1];
              acc[t + 2][mr] = tmp[2]; acc[t + 3][mr] = tmp[3];
            }
            for (; t < n_len; ++t) {
              auto a0 = hn::Zero(d16);
              for (size_t i = 0; i < 256; i += N8) {
                a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq[0] + i),
                                                            hn::LoadU(di8, sb_acts[t].qs0 + i)));
              }
              acc[t][mr] += dw0 * (static_cast<float>(ReduceQ2Dot(d16, a0)) * scale2[t] - bias3[t]);
            }
#endif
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
#else
  for (size_t r = 0; r < num_rows; ++r) {
    const auto* wb = reinterpret_cast<const BlockQ2_0C*>(rows_ptr + r * row_bytes);
    for (int t = 0; t < batch; ++t) {
      float total = 0.0f;
      for (int b = 0; b < nb; ++b) {
        const float dw = Fp16ToFp32(wb[b].d);
        float bsum = 0.0f;
        for (int sb = 0; sb < 2; ++sb) {
          const uint8_t* qptr = wb[b].qs + sb * 64;
          const ActQ2_0C& tk = acts[static_cast<size_t>(b * 2 + sb) * batch + t];
          int32_t s = 0;
          for (int i = 0; i < 64; ++i) {
            const uint8_t q = qptr[i];
            s += static_cast<int32_t>((q >> 0) & 3) * tk.qs0[i] +
                 static_cast<int32_t>((q >> 2) & 3) * tk.qs1[i] +
                 static_cast<int32_t>((q >> 4) & 3) * tk.qs2[i] +
                 static_cast<int32_t>((q >> 6) & 3) * tk.qs3[i];
          }
          bsum += tk.d * static_cast<float>(2 * s - 3 * tk.sum);
        }
        total += dw * bsum;
      }
      y_out[static_cast<size_t>(t) * y_stride + r] = total;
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

HWY_EXPORT(MatVecRowsQ2_0CImpl);
HWY_EXPORT(MatMulBatchQ2_0CImpl);

void MatVecRowsQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ2_0CImpl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                      const uint8_t* q_inputs, size_t q_stride, int batch,
                      int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ2_0CImpl)(rows_ptr, row_bytes, num_rows,
                                             q_inputs, q_stride, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
