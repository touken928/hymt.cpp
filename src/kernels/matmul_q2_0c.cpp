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

// Pure 8-bit u8 x i8 -> i16 SIMD dot product (vpmaddubsw on x86, optimal NEON/SVE/RVV on ARM/RISC-V).
// Algebraic identity: sum((2*q - 3) * x) = 2 * sum(q * x) - 3 * sum(x), with q in {0, 1, 2, 3}.
// Overflow proof: each SatWidenMulPairwiseAdd lane <= 2 * 3 * 127 = 762.
// Summed over 4 bit-planes x 2 passes (64 bytes = 256 weights) <= 8 * 762 = 6,096 << 32,767 (int16_t).
// Result: ZERO PromoteTo, ZERO overflow, 32 MACs/instruction on AVX2, 2 ReduceSums per 512 weights!
HWY_INLINE float DotRow1Q2_0C(const BlockQ2_0C* w_blocks, const ActQ2_0C* x_blocks, int nb) {
#if HWY_TARGET != HWY_SCALAR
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

// Batched Q2_0C GEMM (batch == 4 or 8): unpacks each weight block ONCE across tokens!
void MatMulBatchQ2_0CImpl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                          const uint8_t* q_inputs, size_t q_stride, int batch,
                          int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQk2_0C;
#if HWY_TARGET != HWY_SCALAR
  if (batch == 4 || batch == 8) {
    const hn::CappedTag<int16_t, 32> d16;
    const hn::Repartition<uint8_t, decltype(d16)> du8;
    const hn::Repartition<int8_t, decltype(d16)> di8;
    const hn::Repartition<uint16_t, decltype(d16)> du16;
    const size_t N8 = hn::Lanes(du8);
    const auto v03 = hn::Set(du8, static_cast<uint8_t>(3));

    for (size_t r = 0; r < num_rows; ++r) {
      const auto* wb = reinterpret_cast<const BlockQ2_0C*>(rows_ptr + r * row_bytes);
      for (int base = 0; base < batch; base += 4) {
        const auto* x0_all = reinterpret_cast<const ActQ2_0C*>(q_inputs + (base + 0) * q_stride);
        const auto* x1_all = reinterpret_cast<const ActQ2_0C*>(q_inputs + (base + 1) * q_stride);
        const auto* x2_all = reinterpret_cast<const ActQ2_0C*>(q_inputs + (base + 2) * q_stride);
        const auto* x3_all = reinterpret_cast<const ActQ2_0C*>(q_inputs + (base + 3) * q_stride);

        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

        for (int b = 0; b < nb; ++b) {
          const float dw = Fp16ToFp32(wb[b].d);
          const uint8_t* qs = wb[b].qs;
          const int sb_base = b * (kQk2_0C / kActQ2_0CBlock);
          float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;

          for (int sb = 0; sb < 2; ++sb) {
            const uint8_t* qptr = qs + sb * 64;
            const ActQ2_0C& t0 = x0_all[sb_base + sb];
            const ActQ2_0C& t1 = x1_all[sb_base + sb];
            const ActQ2_0C& t2 = x2_all[sb_base + sb];
            const ActQ2_0C& t3 = x3_all[sb_base + sb];

            auto a0 = hn::Zero(d16);
            auto a1 = hn::Zero(d16);
            auto a2 = hn::Zero(d16);
            auto a3 = hn::Zero(d16);

            for (size_t i = 0; i < 64; i += N8) {
              const auto vq = hn::LoadU(du8, qptr + i);
              const auto vq16 = hn::BitCast(du16, vq);
              const auto q0 = hn::And(vq, v03);
              const auto q1 = hn::And(hn::BitCast(du8, hn::ShiftRight<2>(vq16)), v03);
              const auto q2 = hn::And(hn::BitCast(du8, hn::ShiftRight<4>(vq16)), v03);
              const auto q3 = hn::And(hn::BitCast(du8, hn::ShiftRight<6>(vq16)), v03);

              auto dot_tok = [&](const ActQ2_0C& tk, auto& acc) {
                const auto p0 = hn::SatWidenMulPairwiseAdd(d16, q0, hn::LoadU(di8, tk.qs0 + i));
                const auto p1 = hn::SatWidenMulPairwiseAdd(d16, q1, hn::LoadU(di8, tk.qs1 + i));
                const auto p2 = hn::SatWidenMulPairwiseAdd(d16, q2, hn::LoadU(di8, tk.qs2 + i));
                const auto p3 = hn::SatWidenMulPairwiseAdd(d16, q3, hn::LoadU(di8, tk.qs3 + i));
                acc = hn::Add(acc, hn::Add(hn::Add(p0, p1), hn::Add(p2, p3)));
              };

              dot_tok(t0, a0);
              dot_tok(t1, a1);
              dot_tok(t2, a2);
              dot_tok(t3, a3);
            }

            bs0 += t0.d * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, a0)) - 3 * t0.sum);
            bs1 += t1.d * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, a1)) - 3 * t1.sum);
            bs2 += t2.d * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, a2)) - 3 * t2.sum);
            bs3 += t3.d * static_cast<float>(2 * static_cast<int32_t>(hn::ReduceSum(d16, a3)) - 3 * t3.sum);
          }

          tot0 += dw * bs0;
          tot1 += dw * bs1;
          tot2 += dw * bs2;
          tot3 += dw * bs3;
        }

        y_out[(base + 0) * y_stride + r] = tot0;
        y_out[(base + 1) * y_stride + r] = tot1;
        y_out[(base + 2) * y_stride + r] = tot2;
        y_out[(base + 3) * y_stride + r] = tot3;
      }
    }
    return;
  }
#endif
  for (int t = 0; t < batch; ++t) {
    MatVecRowsQ2_0CImpl(rows_ptr, row_bytes, num_rows,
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
