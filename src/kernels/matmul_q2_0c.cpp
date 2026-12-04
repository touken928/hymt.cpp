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

#if HWY_TARGET != HWY_SCALAR
#if !HWY_ARCH_X86 || (HWY_TARGET <= HWY_AVX3_DL)
#define HYMT_USE_DOT32 1
#else
#define HYMT_USE_DOT32 0
#endif

#if HYMT_USE_DOT32
// Non-negative quantized weights (0..63) x signed int8 activations -> int32 accumulate:
// - x86 VNNI: uint8 x int8 -> single vpdpbusd
// - ARM / SVE / others: int8 x int8 -> single sdot (vdotq_s32)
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
      const int32_t isum = 2 * static_cast<int32_t>(hn::ReduceSum(d16, acc)) - 3 * xb[sb].sum;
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

// 4-row microkernel using vpmaddubsw (SatWidenMulPairwiseAdd):
// 4 accumulators (acc0..acc3) + 4 activation regs (x0..x3) + 1 mask + 2 temps = 11 regs (< 16 on AVX2!).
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
  const hn::Repartition<uint16_t, decltype(d32)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

  for (int b = 0; b < nb; ++b) {
    const float dw0 = Fp16ToFp32(w0[b].d);
    const float dw1 = Fp16ToFp32(w1[b].d);
    const float dw2 = Fp16ToFp32(w2[b].d);
    const float dw3 = Fp16ToFp32(w3[b].d);

    const uint8_t* qs0 = w0[b].qs;
    const uint8_t* qs1 = w1[b].qs;
    const uint8_t* qs2 = w2[b].qs;
    const uint8_t* qs3 = w3[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

    float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;

    for (int sb = 0; sb < 2; ++sb) {
      const int off = sb * 64;
      const float xd = xb[sb].d;
      const int32_t xsum3 = 3 * xb[sb].sum;

      auto acc0 = hn::Zero(d32);
      auto acc1 = hn::Zero(d32);
      auto acc2 = hn::Zero(d32);
      auto acc3 = hn::Zero(d32);

      for (size_t i = 0; i < 64; i += N8) {
        const auto x0 = hn::LoadU(di8, xb[sb].qs0 + i);
        const auto x1 = hn::LoadU(di8, xb[sb].qs1 + i);
        const auto x2 = hn::LoadU(di8, xb[sb].qs2 + i);
        const auto x3 = hn::LoadU(di8, xb[sb].qs3 + i);

        auto dot_row = [&](const uint8_t* qp, auto& acc) {
          const auto vq = hn::LoadU(du8, qp);
          const auto vq16 = hn::BitCast(du16, vq);
          acc = DotPos8xI8Acc(d32, hn::And(vq, v03), x0, acc);
          acc = DotPos8xI8Acc(d32, hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03), x1, acc);
          acc = DotPos8xI8Acc(d32, hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03), x2, acc);
          acc = DotPos8xI8Acc(d32, hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03), x3, acc);
        };

        dot_row(qs0 + off + i, acc0);
        dot_row(qs1 + off + i, acc1);
        dot_row(qs2 + off + i, acc2);
        dot_row(qs3 + off + i, acc3);
      }

      bs0 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc0) - xsum3);
      bs1 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc1) - xsum3);
      bs2 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc2) - xsum3);
      bs3 += xd * static_cast<float>(2 * hn::ReduceSum(d32, acc3) - xsum3);
    }

    tot0 += dw0 * bs0;
    tot1 += dw1 * bs1;
    tot2 += dw2 * bs2;
    tot3 += dw3 * bs3;
  }

  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#else
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const hn::Repartition<uint16_t, decltype(d16)> du16;
  const size_t N8 = hn::Lanes(du8);
  const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

  for (int b = 0; b < nb; ++b) {
    const float dw0 = Fp16ToFp32(w0[b].d);
    const float dw1 = Fp16ToFp32(w1[b].d);
    const float dw2 = Fp16ToFp32(w2[b].d);
    const float dw3 = Fp16ToFp32(w3[b].d);

    const uint8_t* qs0 = w0[b].qs;
    const uint8_t* qs1 = w1[b].qs;
    const uint8_t* qs2 = w2[b].qs;
    const uint8_t* qs3 = w3[b].qs;
    const ActQ2_0C* xb = x_blocks + b * (kQk2_0C / kActQ2_0CBlock);

    float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;

    for (int sb = 0; sb < 2; ++sb) {
      const int off = sb * 64;
      const float xd = xb[sb].d;
      const int32_t xsum3 = 3 * xb[sb].sum;

      auto acc0 = hn::Zero(d16);
      auto acc1 = hn::Zero(d16);
      auto acc2 = hn::Zero(d16);
      auto acc3 = hn::Zero(d16);

      for (size_t i = 0; i < 64; i += N8) {
        const auto x0 = hn::LoadU(di8, xb[sb].qs0 + i);
        const auto x1 = hn::LoadU(di8, xb[sb].qs1 + i);
        const auto x2 = hn::LoadU(di8, xb[sb].qs2 + i);
        const auto x3 = hn::LoadU(di8, xb[sb].qs3 + i);

        auto dot_row = [&](const uint8_t* qp, auto& acc) {
          const auto vq = hn::LoadU(du8, qp);
          const auto vq16 = hn::BitCast(du16, vq);
          const auto p0 = hn::SatWidenMulPairwiseAdd(d16, hn::And(vq, v03), x0);
          const auto p1 = hn::SatWidenMulPairwiseAdd(d16, hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03), x1);
          const auto p2 = hn::SatWidenMulPairwiseAdd(d16, hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03), x2);
          const auto p3 = hn::SatWidenMulPairwiseAdd(d16, hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03), x3);
          acc = hn::Add(acc, hn::Add(hn::Add(p0, p1), hn::Add(p2, p3)));
        };

        dot_row(qs0 + off + i, acc0);
        dot_row(qs1 + off + i, acc1);
        dot_row(qs2 + off + i, acc2);
        dot_row(qs3 + off + i, acc3);
      }

      bs0 += xd * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, acc0)) - xsum3);
      bs1 += xd * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, acc1)) - xsum3);
      bs2 += xd * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, acc2)) - xsum3);
      bs3 += xd * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, acc3)) - xsum3);
    }

    tot0 += dw0 * bs0;
    tot1 += dw1 * bs1;
    tot2 += dw2 * bs2;
    tot3 += dw3 * bs3;
  }

  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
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
  const size_t N32 = hn::Lanes(d32);
  if (N32 == 4) {
    const hn::Repartition<int64_t, D32> d64;
    const hn::Rebind<float, D32> df;
    const auto t0 = hn::Add(hn::InterleaveLower(d32, v0, v1), hn::InterleaveUpper(d32, v0, v1));
    const auto t1 = hn::Add(hn::InterleaveLower(d32, v2, v3), hn::InterleaveUpper(d32, v2, v3));
    const auto t0_64 = hn::BitCast(d64, t0);
    const auto t1_64 = hn::BitCast(d64, t1);
    const auto sums4 = hn::Add(
        hn::BitCast(d32, hn::InterleaveLower(d64, t0_64, t1_64)),
        hn::BitCast(d32, hn::InterleaveUpper(d64, t0_64, t1_64)));
    const auto fsums = hn::ConvertTo(df, sums4);
    const auto vsc = hn::LoadU(df, scale2);
    const auto vbi = hn::LoadU(df, bias3);
    const auto vdw = hn::Set(df, dw);
    const auto vacc = hn::LoadU(df, acc_out);
    hn::StoreU(hn::MulAdd(vdw, hn::MulSub(fsums, vsc, vbi), vacc), df, acc_out);
  } else if (N32 == 8) {
    const hn::Repartition<int64_t, D32> d64;
    const hn::Half<D32> dh32;
    const hn::Rebind<float, decltype(dh32)> dhf;
    const auto t0 = hn::Add(hn::InterleaveLower(d32, v0, v1), hn::InterleaveUpper(d32, v0, v1));
    const auto t1 = hn::Add(hn::InterleaveLower(d32, v2, v3), hn::InterleaveUpper(d32, v2, v3));
    const auto t0_64 = hn::BitCast(d64, t0);
    const auto t1_64 = hn::BitCast(d64, t1);
    const auto s8 = hn::Add(
        hn::BitCast(d32, hn::InterleaveLower(d64, t0_64, t1_64)),
        hn::BitCast(d32, hn::InterleaveUpper(d64, t0_64, t1_64)));
    const auto sums4 = hn::Add(hn::LowerHalf(dh32, s8), hn::UpperHalf(dh32, s8));
    const auto fsums = hn::ConvertTo(dhf, sums4);
    const auto vsc = hn::LoadU(dhf, scale2);
    const auto vbi = hn::LoadU(dhf, bias3);
    const auto vdw = hn::Set(dhf, dw);
    const auto vacc = hn::LoadU(dhf, acc_out);
    hn::StoreU(hn::MulAdd(vdw, hn::MulSub(fsums, vsc, vbi), vacc), dhf, acc_out);
  } else {
    acc_out[0] += dw * (static_cast<float>(hn::ReduceSum(d32, v0)) * scale2[0] - bias3[0]);
    acc_out[1] += dw * (static_cast<float>(hn::ReduceSum(d32, v1)) * scale2[1] - bias3[1]);
    acc_out[2] += dw * (static_cast<float>(hn::ReduceSum(d32, v2)) * scale2[2] - bias3[2]);
    acc_out[3] += dw * (static_cast<float>(hn::ReduceSum(d32, v3)) * scale2[3] - bias3[3]);
  }
}

#if !HYMT_USE_DOT32
// Vectorized 4-way horizontal reduction for int16 accumulators (Pairwise16 branch).
template <class D16, class V16>
HWY_INLINE void ReduceSum4I16ToAccF32(D16 d16, V16 a0, V16 a1, V16 a2, V16 a3,
                                      float dw, const float* scale2, const float* bias3,
                                      float* acc_out) {
  const hn::Repartition<int32_t, D16> d32;
  const auto ones16 = hn::Set(d16, static_cast<int16_t>(1));
  auto z = hn::Zero(d32);
  auto z0 = z, z1 = z, z2 = z, z3 = z;
  const auto v0 = hn::Add(hn::ReorderWidenMulAccumulate(d32, a0, ones16, z, z0), z0);
  const auto v1 = hn::Add(hn::ReorderWidenMulAccumulate(d32, a1, ones16, z, z1), z1);
  const auto v2 = hn::Add(hn::ReorderWidenMulAccumulate(d32, a2, ones16, z, z2), z2);
  const auto v3 = hn::Add(hn::ReorderWidenMulAccumulate(d32, a3, ones16, z, z3), z3);
  ReduceSum4I32ToAccF32(d32, v0, v1, v2, v3, dw, scale2, bias3, acc_out);
}
#endif

// Isolated zero-spill 2x4 microkernel for Q2_0C: prevents SROA hoisting of uq0/uq1 into registers.
HWY_NOINLINE void KernelQ2_0C_2xN(const uint8_t* HWY_RESTRICT uq0,
                                  const uint8_t* HWY_RESTRICT uq1,
                                  const ActQ2_0C* HWY_RESTRICT sb_acts,
                                  const float* HWY_RESTRICT scale2,
                                  const float* HWY_RESTRICT bias3,
                                  float dw0,
                                  float dw1,
                                  int n_len,
                                  float* HWY_RESTRICT acc0,
                                  float* HWY_RESTRICT acc1) {
#if HYMT_USE_DOT32
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<uint8_t, decltype(d32)> du8;
  const hn::Repartition<int8_t, decltype(d32)> di8;
  const size_t N8 = hn::Lanes(du8);

  int t = 0;
  for (; t + 4 <= n_len; t += 4) {
    const ActQ2_0C& k0 = sb_acts[t + 0];
    const ActQ2_0C& k1 = sb_acts[t + 1];
    const ActQ2_0C& k2 = sb_acts[t + 2];
    const ActQ2_0C& k3 = sb_acts[t + 3];

    auto a00 = hn::Zero(d32), a01 = hn::Zero(d32), a02 = hn::Zero(d32), a03 = hn::Zero(d32);
    auto a10 = hn::Zero(d32), a11 = hn::Zero(d32), a12 = hn::Zero(d32), a13 = hn::Zero(d32);

    const int8_t* xp0 = k0.qs0;
    const int8_t* xp1 = k1.qs0;
    const int8_t* xp2 = k2.qs0;
    const int8_t* xp3 = k3.qs0;

#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx0 = hn::LoadU(di8, xp0 + i);
      const auto vx1 = hn::LoadU(di8, xp1 + i);
      const auto vx2 = hn::LoadU(di8, xp2 + i);
      const auto vx3 = hn::LoadU(di8, xp3 + i);

      const auto vw0 = hn::LoadU(du8, uq0 + i);
      a00 = DotPos8xI8Acc(d32, vw0, vx0, a00);
      a01 = DotPos8xI8Acc(d32, vw0, vx1, a01);
      a02 = DotPos8xI8Acc(d32, vw0, vx2, a02);
      a03 = DotPos8xI8Acc(d32, vw0, vx3, a03);

      const auto vw1 = hn::LoadU(du8, uq1 + i);
      a10 = DotPos8xI8Acc(d32, vw1, vx0, a10);
      a11 = DotPos8xI8Acc(d32, vw1, vx1, a11);
      a12 = DotPos8xI8Acc(d32, vw1, vx2, a12);
      a13 = DotPos8xI8Acc(d32, vw1, vx3, a13);
    }

    ReduceSum4I32ToAccF32(d32, a00, a01, a02, a03, dw0, scale2 + t, bias3 + t, acc0 + t);
    ReduceSum4I32ToAccF32(d32, a10, a11, a12, a13, dw1, scale2 + t, bias3 + t, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const int8_t* xp = sb_acts[t].qs0;
    auto a0 = hn::Zero(d32);
    auto a1 = hn::Zero(d32);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx = hn::LoadU(di8, xp + i);
      a0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + i), vx, a0);
      a1 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq1 + i), vx, a1);
    }
    acc0[t] += dw0 * (static_cast<float>(hn::ReduceSum(d32, a0)) * scale2[t] - bias3[t]);
    acc1[t] += dw1 * (static_cast<float>(hn::ReduceSum(d32, a1)) * scale2[t] - bias3[t]);
  }
#else
  const hn::CappedTag<int16_t, 32> d16;
  const hn::Repartition<uint8_t, decltype(d16)> du8;
  const hn::Repartition<int8_t, decltype(d16)> di8;
  const size_t N8 = hn::Lanes(du8);

  int t = 0;
  for (; t + 4 <= n_len; t += 4) {
    const ActQ2_0C& k0 = sb_acts[t + 0];
    const ActQ2_0C& k1 = sb_acts[t + 1];
    const ActQ2_0C& k2 = sb_acts[t + 2];
    const ActQ2_0C& k3 = sb_acts[t + 3];

    auto a00 = hn::Zero(d16), a01 = hn::Zero(d16), a02 = hn::Zero(d16), a03 = hn::Zero(d16);
    auto a10 = hn::Zero(d16), a11 = hn::Zero(d16), a12 = hn::Zero(d16), a13 = hn::Zero(d16);

    const int8_t* xp0 = k0.qs0;
    const int8_t* xp1 = k1.qs0;
    const int8_t* xp2 = k2.qs0;
    const int8_t* xp3 = k3.qs0;

    // All 4 bit-planes are laid out contiguously in ActQ2_0C (qs0..qs3 = 256 contiguous bytes)
    // and in uq0/uq1 (256 contiguous bytes)! Single tight loop with zero register spilling.
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#endif
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx0 = hn::LoadU(di8, xp0 + i);
      const auto vx1 = hn::LoadU(di8, xp1 + i);
      const auto vx2 = hn::LoadU(di8, xp2 + i);
      const auto vx3 = hn::LoadU(di8, xp3 + i);

      const auto vw0 = hn::LoadU(du8, uq0 + i);
      a00 = hn::Add(a00, hn::SatWidenMulPairwiseAdd(d16, vw0, vx0));
      a01 = hn::Add(a01, hn::SatWidenMulPairwiseAdd(d16, vw0, vx1));
      a02 = hn::Add(a02, hn::SatWidenMulPairwiseAdd(d16, vw0, vx2));
      a03 = hn::Add(a03, hn::SatWidenMulPairwiseAdd(d16, vw0, vx3));

      const auto vw1 = hn::LoadU(du8, uq1 + i);
      a10 = hn::Add(a10, hn::SatWidenMulPairwiseAdd(d16, vw1, vx0));
      a11 = hn::Add(a11, hn::SatWidenMulPairwiseAdd(d16, vw1, vx1));
      a12 = hn::Add(a12, hn::SatWidenMulPairwiseAdd(d16, vw1, vx2));
      a13 = hn::Add(a13, hn::SatWidenMulPairwiseAdd(d16, vw1, vx3));
    }

    ReduceSum4I16ToAccF32(d16, a00, a01, a02, a03, dw0, scale2 + t, bias3 + t, acc0 + t);
    ReduceSum4I16ToAccF32(d16, a10, a11, a12, a13, dw1, scale2 + t, bias3 + t, acc1 + t);
  }

  for (; t < n_len; ++t) {
    const int8_t* xp = sb_acts[t].qs0;
    auto a0 = hn::Zero(d16);
    auto a1 = hn::Zero(d16);
    for (size_t i = 0; i < 256; i += N8) {
      const auto vx = hn::LoadU(di8, xp + i);
      a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + i), vx));
      a1 = hn::Add(a1, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq1 + i), vx));
    }
    acc0[t] += dw0 * (static_cast<float>(hn::ReduceSum(d16, a0)) * scale2[t] - bias3[t]);
    acc1[t] += dw1 * (static_cast<float>(hn::ReduceSum(d16, a1)) * scale2[t] - bias3[t]);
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
  constexpr int kNTile = 32;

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

  HWY_ALIGN float acc[kMTile][kNTile];
  HWY_ALIGN float scale2[kNTile];
  HWY_ALIGN float bias3[kNTile];
  HWY_ALIGN uint8_t uq0[256];
  HWY_ALIGN uint8_t uq1[256];

  for (size_t r0 = 0; r0 < num_rows; r0 += kMTile) {
    const size_t m_len = (num_rows - r0 < kMTile) ? (num_rows - r0) : kMTile;

    for (int t0 = 0; t0 < batch; t0 += kNTile) {
      const int n_len = (batch - t0 < kNTile) ? (batch - t0) : kNTile;

      for (size_t mr = 0; mr < m_len; ++mr) {
        for (int t = 0; t < n_len; ++t) acc[mr][t] = 0.0f;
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
          for (; mr + 2 <= m_len; mr += 2) {
            const auto* w0 =
                reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r0 + mr + 0) * row_bytes) + b;
            const auto* w1 =
                reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r0 + mr + 1) * row_bytes) + b;
            unpack_sb(w0->qs + sb * 64, uq0);
            unpack_sb(w1->qs + sb * 64, uq1);
            KernelQ2_0C_2xN(uq0, uq1, sb_acts, scale2, bias3,
                            Fp16ToFp32(w0->d), Fp16ToFp32(w1->d),
                            n_len, acc[mr + 0], acc[mr + 1]);
          }

          for (; mr < m_len; ++mr) {
            const auto* w0 =
                reinterpret_cast<const BlockQ2_0C*>(rows_ptr + (r0 + mr) * row_bytes) + b;
            const float dw0 = Fp16ToFp32(w0->d);
            unpack_sb(w0->qs + sb * 64, uq0);

#if HYMT_USE_DOT32
            const hn::CappedTag<int32_t, 16> d32;
            int t = 0;
            for (; t + 4 <= n_len; t += 4) {
              auto a0 = hn::Zero(d32), a1 = hn::Zero(d32), a2 = hn::Zero(d32), a3 = hn::Zero(d32);
              for (size_t i = 0; i < 256; i += N8) {
                const auto vw = hn::LoadU(du8, uq0 + i);
                a0 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 0].qs0 + i), a0);
                a1 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 1].qs0 + i), a1);
                a2 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 2].qs0 + i), a2);
                a3 = DotPos8xI8Acc(d32, vw, hn::LoadU(di8, sb_acts[t + 3].qs0 + i), a3);
              }
              ReduceSum4I32ToAccF32(d32, a0, a1, a2, a3, dw0, scale2 + t, bias3 + t, acc[mr] + t);
            }
            for (; t < n_len; ++t) {
              auto a0 = hn::Zero(d32);
              for (size_t i = 0; i < 256; i += N8) {
                a0 = DotPos8xI8Acc(d32, hn::LoadU(du8, uq0 + i),
                                   hn::LoadU(di8, sb_acts[t].qs0 + i), a0);
              }
              acc[mr][t] += dw0 * (static_cast<float>(hn::ReduceSum(d32, a0)) * scale2[t] - bias3[t]);
            }
#else
            int t = 0;
            for (; t + 4 <= n_len; t += 4) {
              auto a0 = hn::Zero(d16), a1 = hn::Zero(d16), a2 = hn::Zero(d16), a3 = hn::Zero(d16);
              for (size_t i = 0; i < 256; i += N8) {
                const auto vw = hn::LoadU(du8, uq0 + i);
                a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 0].qs0 + i)));
                a1 = hn::Add(a1, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 1].qs0 + i)));
                a2 = hn::Add(a2, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 2].qs0 + i)));
                a3 = hn::Add(a3, hn::SatWidenMulPairwiseAdd(d16, vw, hn::LoadU(di8, sb_acts[t + 3].qs0 + i)));
              }
              ReduceSum4I16ToAccF32(d16, a0, a1, a2, a3, dw0, scale2 + t, bias3 + t, acc[mr] + t);
            }
            for (; t < n_len; ++t) {
              auto a0 = hn::Zero(d16);
              for (size_t i = 0; i < 256; i += N8) {
                a0 = hn::Add(a0, hn::SatWidenMulPairwiseAdd(d16, hn::LoadU(du8, uq0 + i),
                                                            hn::LoadU(di8, sb_acts[t].qs0 + i)));
              }
              acc[mr][t] += dw0 * (static_cast<float>(hn::ReduceSum(d16, a0)) * scale2[t] - bias3[t]);
            }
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
