#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/matmul_q8_0.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#include "kernels/kernels.h"

#include <cstdint>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Widening int16->int32 MAC (vpmaddwd on x86, smlal on ARM64) for Q8_0:
// Direct signed PromoteTo(int16) + ReorderWidenMulAccumulate avoids branch/sign-transfer overhead.
HWY_INLINE float DotRow1Q8_0(const BlockQ8_0* x, const ActQ8_0* y, int nb) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);

  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    auto acc0 = hn::Zero(d32), acc1 = hn::Zero(d32);
    for (size_t i = 0; i < kQk8_0; i += N16) {
      const auto vx = hn::PromoteTo(d16, hn::LoadU(di8, x[b].qs + i));
      const auto vy = hn::PromoteTo(d16, hn::LoadU(di8, y[b].qs + i));
      acc0 = hn::ReorderWidenMulAccumulate(d32, vx, vy, acc0, acc1);
    }
    sumf += Fp16ToFp32(x[b].d) * y[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(acc0, acc1)));
  }
  return sumf;
#else
  float sumf = 0.0f;
  for (int b = 0; b < nb; ++b) {
    int32_t isum = 0;
    for (int i = 0; i < kQk8_0; ++i) {
      isum += static_cast<int32_t>(x[b].qs[i]) * static_cast<int32_t>(y[b].qs[i]);
    }
    sumf += Fp16ToFp32(x[b].d) * y[b].d * static_cast<float>(isum);
  }
  return sumf;
#endif
}

HWY_INLINE void DotRow4Q8_0(const BlockQ8_0* r0,
                            const BlockQ8_0* r1,
                            const BlockQ8_0* r2,
                            const BlockQ8_0* r3,
                            const ActQ8_0* y,
                            int nb,
                            float* y_out) {
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int32_t, 16> d32;
  const hn::Repartition<int16_t, decltype(d32)> d16;
  const hn::Rebind<int8_t, decltype(d16)> di8;
  const size_t N16 = hn::Lanes(d16);

  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const float yd = y[b].d;
    auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
    auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
    auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
    auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);

    for (size_t i = 0; i < kQk8_0; i += N16) {
      const auto vy = hn::PromoteTo(d16, hn::LoadU(di8, y[b].qs + i));
      a0 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r0[b].qs + i)), vy, a0, a0_1);
      a1 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r1[b].qs + i)), vy, a1, a1_1);
      a2 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r2[b].qs + i)), vy, a2, a2_1);
      a3 = hn::ReorderWidenMulAccumulate(d32, hn::PromoteTo(d16, hn::LoadU(di8, r3[b].qs + i)), vy, a3, a3_1);
    }

    tot0 += Fp16ToFp32(r0[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
    tot1 += Fp16ToFp32(r1[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)));
    tot2 += Fp16ToFp32(r2[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1)));
    tot3 += Fp16ToFp32(r3[b].d) * yd * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1)));
  }
  y_out[0] = tot0;
  y_out[1] = tot1;
  y_out[2] = tot2;
  y_out[3] = tot3;
#else
  y_out[0] = DotRow1Q8_0(r0, y, nb);
  y_out[1] = DotRow1Q8_0(r1, y, nb);
  y_out[2] = DotRow1Q8_0(r2, y, nb);
  y_out[3] = DotRow1Q8_0(r3, y, nb);
#endif
}

void MatVecRowsQ8_0Impl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                        const void* q_input, int cols, float* y_out) {
  const int nb = cols / kQk8_0;
  const auto* y = static_cast<const ActQ8_0*>(q_input);
  size_t r = 0;
  for (; r + 4 <= num_rows; r += 4) {
    DotRow4Q8_0(reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 0) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 1) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 2) * row_bytes),
                reinterpret_cast<const BlockQ8_0*>(rows_ptr + (r + 3) * row_bytes),
                y, nb, y_out + r);
  }
  for (; r < num_rows; ++r) {
    y_out[r] = DotRow1Q8_0(reinterpret_cast<const BlockQ8_0*>(rows_ptr + r * row_bytes), y, nb);
  }
}

void MatMulBatchQ8_0Impl(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                         const uint8_t* q_inputs, size_t q_stride, int batch,
                         int cols, float* y_out, size_t y_stride) {
  const int nb = cols / kQk8_0;
#if HWY_TARGET != HWY_SCALAR
  if (batch == 4 || batch == 8) {
    const hn::CappedTag<int32_t, 16> d32;
    const hn::Repartition<int16_t, decltype(d32)> d16;
    const hn::Rebind<int8_t, decltype(d16)> di8;
    const size_t N16 = hn::Lanes(d16);

    for (int base = 0; base < batch; base += 4) {
      const auto* y0 = reinterpret_cast<const ActQ8_0*>(q_inputs + (base + 0) * q_stride);
      const auto* y1 = reinterpret_cast<const ActQ8_0*>(q_inputs + (base + 1) * q_stride);
      const auto* y2 = reinterpret_cast<const ActQ8_0*>(q_inputs + (base + 2) * q_stride);
      const auto* y3 = reinterpret_cast<const ActQ8_0*>(q_inputs + (base + 3) * q_stride);

      for (size_t r = 0; r < num_rows; ++r) {
        const auto* x = reinterpret_cast<const BlockQ8_0*>(rows_ptr + r * row_bytes);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int b = 0; b < nb; ++b) {
          const float dx = Fp16ToFp32(x[b].d);
          auto a0 = hn::Zero(d32), a0_1 = hn::Zero(d32);
          auto a1 = hn::Zero(d32), a1_1 = hn::Zero(d32);
          auto a2 = hn::Zero(d32), a2_1 = hn::Zero(d32);
          auto a3 = hn::Zero(d32), a3_1 = hn::Zero(d32);
          for (size_t i = 0; i < kQk8_0; i += N16) {
            const auto vx = hn::PromoteTo(d16, hn::LoadU(di8, x[b].qs + i));
            a0 = hn::ReorderWidenMulAccumulate(d32, vx, hn::PromoteTo(d16, hn::LoadU(di8, y0[b].qs + i)), a0, a0_1);
            a1 = hn::ReorderWidenMulAccumulate(d32, vx, hn::PromoteTo(d16, hn::LoadU(di8, y1[b].qs + i)), a1, a1_1);
            a2 = hn::ReorderWidenMulAccumulate(d32, vx, hn::PromoteTo(d16, hn::LoadU(di8, y2[b].qs + i)), a2, a2_1);
            a3 = hn::ReorderWidenMulAccumulate(d32, vx, hn::PromoteTo(d16, hn::LoadU(di8, y3[b].qs + i)), a3, a3_1);
          }
          t0 += dx * y0[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a0, a0_1)));
          t1 += dx * y1[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a1, a1_1)));
          t2 += dx * y2[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a2, a2_1)));
          t3 += dx * y3[b].d * static_cast<float>(hn::ReduceSum(d32, hn::Add(a3, a3_1)));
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
    MatVecRowsQ8_0Impl(rows_ptr, row_bytes, num_rows,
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

HWY_EXPORT(MatVecRowsQ8_0Impl);
HWY_EXPORT(MatMulBatchQ8_0Impl);

void MatVecRowsQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const void* q_input, int cols, float* y_out) {
  HWY_DYNAMIC_DISPATCH(MatVecRowsQ8_0Impl)(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
}

void MatMulBatchQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const uint8_t* q_inputs, size_t q_stride, int batch,
                     int cols, float* y_out, size_t y_stride) {
  HWY_DYNAMIC_DISPATCH(MatMulBatchQ8_0Impl)(rows_ptr, row_bytes, num_rows,
                                            q_inputs, q_stride, batch, cols, y_out, y_stride);
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
