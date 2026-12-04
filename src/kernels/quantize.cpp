#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels/quantize.cpp"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

#include "hwy/highway.h"

#include "kernels/kernels.h"

#include <cmath>
#include <cstdint>
#include <cstring>

HWY_BEFORE_NAMESPACE();
namespace hymt {
namespace kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void QuantizeRowActQ8_0Impl(const float* x, ActQ8_0* out, int k, size_t block_stride) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  const int nb = k / kQk8_0;

  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * kQk8_0;
    ActQ8_0& dst = out[static_cast<size_t>(b) * block_stride];
    auto vmax = hn::Zero(df);
    int i = 0;
    for (; i + static_cast<int>(N) <= kQk8_0; i += static_cast<int>(N)) {
      vmax = hn::Max(vmax, hn::Abs(hn::LoadU(df, xb + i)));
    }
    float amax = hn::ReduceMax(df, vmax);
    for (; i < kQk8_0; ++i) {
      float av = std::fabs(xb[i]);
      if (av > amax) amax = av;
    }

    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst.d = d;

    const auto vid = hn::Set(df, id);
    i = 0;
    for (; i + static_cast<int>(N) <= kQk8_0; i += static_cast<int>(N)) {
      const auto v = hn::NearestInt(hn::Mul(hn::LoadU(df, xb + i), vid));
      hn::StoreU(hn::DemoteTo(di8, v), di8, dst.qs + i);
    }
    for (; i < kQk8_0; ++i) {
      int32_t q = static_cast<int32_t>(std::lrintf(xb[i] * id));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst.qs[i] = static_cast<int8_t>(q);
    }
  }
}

void QuantizeRowActQ2_0CImpl(const float* x, ActQ2_0C* out, int k, size_t block_stride) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  const int nb = k / kActQ2_0CBlock;
  HWY_ALIGN int8_t tmp[kActQ2_0CBlock];

  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * kActQ2_0CBlock;
    ActQ2_0C& dst = out[static_cast<size_t>(b) * block_stride];
    auto vmax = hn::Zero(df);
    int i = 0;
    for (; i + static_cast<int>(N) <= kActQ2_0CBlock; i += static_cast<int>(N)) {
      vmax = hn::Max(vmax, hn::Abs(hn::LoadU(df, xb + i)));
    }
    float amax = hn::ReduceMax(df, vmax);
    for (; i < kActQ2_0CBlock; ++i) {
      float av = std::fabs(xb[i]);
      if (av > amax) amax = av;
    }

    const float d = amax / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst.d = d;

    const auto vid = hn::Set(df, id);
    i = 0;
    for (; i + static_cast<int>(N) <= kActQ2_0CBlock; i += static_cast<int>(N)) {
      const auto v = hn::NearestInt(hn::Mul(hn::LoadU(df, xb + i), vid));
      hn::StoreU(hn::DemoteTo(di8, v), di8, tmp + i);
    }
    for (; i < kActQ2_0CBlock; ++i) {
      int32_t q = static_cast<int32_t>(std::lrintf(xb[i] * id));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      tmp[i] = static_cast<int8_t>(q);
    }

    // Deinterleave into 4 x 64-byte groups matching Q2_0C packed byte bit lanes,
    // and precompute sum(qs) once for the whole matmul.
    int32_t sum = 0;
    for (int j = 0; j < kActQ2_0CBlock / 4; ++j) {
      const int8_t a0 = tmp[4 * j + 0];
      const int8_t a1 = tmp[4 * j + 1];
      const int8_t a2 = tmp[4 * j + 2];
      const int8_t a3 = tmp[4 * j + 3];
      dst.qs0[j] = a0;
      dst.qs1[j] = a1;
      dst.qs2[j] = a2;
      dst.qs3[j] = a3;
      sum += static_cast<int32_t>(a0) + a1 + a2 + a3;
    }
    dst.sum = sum;
  }
}

void QuantizeRowQ8KImpl(const float* x, BlockQ8K* out, int k, size_t block_stride) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int32_t, decltype(df)> di32;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  const int nb = k / kQkK;

  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * kQkK;
    BlockQ8K& dst = out[static_cast<size_t>(b) * block_stride];
    // SIMD max-abs + signed max value search (matches GGML quantize_row_q8_K)
    auto vmax_abs = hn::Zero(df);
    int i = 0;
    for (; i + static_cast<int>(N) <= kQkK; i += static_cast<int>(N)) {
      vmax_abs = hn::Max(vmax_abs, hn::Abs(hn::LoadU(df, xb + i)));
    }
    float amax = hn::ReduceMax(df, vmax_abs);
    if (amax == 0.0f) {
      dst.d = 0.0f;
      std::memset(dst.qs, 0, sizeof(dst.qs));
      std::memset(dst.bsums, 0, sizeof(dst.bsums));
      continue;
    }
    float max_val = amax;
    for (int j = 0; j < kQkK; ++j) {
      if (std::fabs(xb[j]) == amax) {
        max_val = xb[j];
        break;
      }
    }

    const float iscale = -127.0f / max_val;
    dst.d = 1.0f / iscale;
    const auto viscale = hn::Set(df, iscale);
    const auto vmin_v = hn::Set(df, -128.0f);
    const auto vmax_v = hn::Set(df, 127.0f);

    i = 0;
    for (; i + static_cast<int>(N) <= kQkK; i += static_cast<int>(N)) {
      const auto scaled = hn::Clamp(hn::Round(hn::Mul(hn::LoadU(df, xb + i), viscale)),
                                    vmin_v, vmax_v);
      const auto vi32 = hn::ConvertTo(di32, scaled);
      hn::StoreU(hn::DemoteTo(di8, vi32), di8, dst.qs + i);
    }
    for (; i < kQkK; ++i) {
      int32_t v = static_cast<int32_t>(std::lrintf(xb[i] * iscale));
      if (v > 127) v = 127;
      if (v < -128) v = -128;
      dst.qs[i] = static_cast<int8_t>(v);
    }

    for (int j = 0; j < kQkK / 16; ++j) {
      const int8_t* qj = dst.qs + j * 16;
      int sum = 0;
      for (int l = 0; l < 16; ++l) sum += qj[l];
      dst.bsums[j] = static_cast<int16_t>(sum);
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace kernels
}  // namespace hymt
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hymt {
namespace kernels {

HWY_EXPORT(QuantizeRowActQ8_0Impl);
HWY_EXPORT(QuantizeRowActQ2_0CImpl);
HWY_EXPORT(QuantizeRowQ8KImpl);

size_t QuantizedInputBytes(GgmlType weight_type, int cols) {
  switch (weight_type) {
    case GgmlType::Q2_0C:
      return static_cast<size_t>(cols / kActQ2_0CBlock) * sizeof(ActQ2_0C);
    case GgmlType::Q8_0:
      return static_cast<size_t>(cols / kQk8_0) * sizeof(ActQ8_0);
    case GgmlType::Q4_K:
    case GgmlType::Q6_K:
      return static_cast<size_t>(cols / kQkK) * sizeof(BlockQ8K);
    case GgmlType::F32:
    case GgmlType::F16:
    default:
      return static_cast<size_t>(cols) * sizeof(float);
  }
}

void QuantizeInputFor(GgmlType weight_type, const float* x, int cols, void* q_scratch) {
  switch (weight_type) {
    case GgmlType::Q2_0C:
      HWY_DYNAMIC_DISPATCH(QuantizeRowActQ2_0CImpl)(x, static_cast<ActQ2_0C*>(q_scratch), cols, 1);
      break;
    case GgmlType::Q8_0:
      HWY_DYNAMIC_DISPATCH(QuantizeRowActQ8_0Impl)(x, static_cast<ActQ8_0*>(q_scratch), cols, 1);
      break;
    case GgmlType::Q4_K:
    case GgmlType::Q6_K:
      HWY_DYNAMIC_DISPATCH(QuantizeRowQ8KImpl)(x, static_cast<BlockQ8K*>(q_scratch), cols, 1);
      break;
    case GgmlType::F32:
    case GgmlType::F16:
      std::memcpy(q_scratch, x, static_cast<size_t>(cols) * sizeof(float));
      break;
    default:
      break;
  }
}

void QuantizeInputPacked(GgmlType weight_type, const float* x, int cols,
                         uint8_t* q_buf, size_t q_stride, int tok_idx, int batch) {
  const size_t stride_blocks = static_cast<size_t>(batch);
  switch (weight_type) {
    case GgmlType::Q2_0C: {
      auto* dst = reinterpret_cast<ActQ2_0C*>(q_buf) + tok_idx;
      HWY_DYNAMIC_DISPATCH(QuantizeRowActQ2_0CImpl)(x, dst, cols, stride_blocks);
      break;
    }
    case GgmlType::Q8_0: {
      auto* dst = reinterpret_cast<ActQ8_0*>(q_buf) + tok_idx;
      HWY_DYNAMIC_DISPATCH(QuantizeRowActQ8_0Impl)(x, dst, cols, stride_blocks);
      break;
    }
    case GgmlType::Q4_K:
    case GgmlType::Q6_K: {
      auto* dst = reinterpret_cast<BlockQ8K*>(q_buf) + tok_idx;
      HWY_DYNAMIC_DISPATCH(QuantizeRowQ8KImpl)(x, dst, cols, stride_blocks);
      break;
    }
    case GgmlType::F32:
    case GgmlType::F16:
      std::memcpy(q_buf + static_cast<size_t>(tok_idx) * q_stride, x,
                  static_cast<size_t>(cols) * sizeof(float));
      break;
    default:
      break;
  }
}

namespace {

inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

}  // namespace

void DequantizeRow(GgmlType type, const uint8_t* row_ptr, float* out, int cols) {
  switch (type) {
    case GgmlType::F32:
      std::memcpy(out, row_ptr, static_cast<size_t>(cols) * sizeof(float));
      return;
    case GgmlType::F16: {
      const auto* src = reinterpret_cast<const uint16_t*>(row_ptr);
      for (int i = 0; i < cols; ++i) out[i] = Fp16ToFp32(src[i]);
      return;
    }
    case GgmlType::Q8_0: {
      const int nb = cols / kQk8_0;
      const auto* x = reinterpret_cast<const BlockQ8_0*>(row_ptr);
      for (int b = 0; b < nb; ++b) {
        const float d = Fp16ToFp32(x[b].d);
        for (int j = 0; j < kQk8_0; ++j) {
          out[b * kQk8_0 + j] = d * static_cast<float>(x[b].qs[j]);
        }
      }
      return;
    }
    case GgmlType::Q2_0C: {
      const int nb = cols / kQk2_0C;
      const auto* x = reinterpret_cast<const BlockQ2_0C*>(row_ptr);
      for (int b = 0; b < nb; ++b) {
        const float d = Fp16ToFp32(x[b].d);
        const uint8_t* qs = x[b].qs;
        float* dst = out + b * kQk2_0C;
        for (int j = 0; j < kQk2_0C / 4; ++j) {
          const uint8_t byte = qs[j];
          dst[4 * j + 0] = d * static_cast<float>(2 * ((byte >> 0) & 3) - 3);
          dst[4 * j + 1] = d * static_cast<float>(2 * ((byte >> 2) & 3) - 3);
          dst[4 * j + 2] = d * static_cast<float>(2 * ((byte >> 4) & 3) - 3);
          dst[4 * j + 3] = d * static_cast<float>(2 * ((byte >> 6) & 3) - 3);
        }
      }
      return;
    }
    case GgmlType::Q4_K: {
      const int nb = cols / kQkK;
      const auto* x = reinterpret_cast<const BlockQ4K*>(row_ptr);
      for (int b = 0; b < nb; ++b) {
        const uint8_t* q = x[b].qs;
        const float d = Fp16ToFp32(x[b].d);
        const float min = Fp16ToFp32(x[b].dmin);
        float* y = out + b * kQkK;
        int is = 0;
        uint8_t sc = 0, m = 0;
        for (int j = 0; j < kQkK; j += 64) {
          GetScaleMinK4(is + 0, x[b].scales, sc, m);
          const float d1 = d * sc, m1 = min * m;
          GetScaleMinK4(is + 1, x[b].scales, sc, m);
          const float d2 = d * sc, m2 = min * m;
          for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0xF) - m1;
          for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
          q += 32;
          is += 2;
        }
      }
      return;
    }
    case GgmlType::Q6_K: {
      const int nb = cols / kQkK;
      const auto* x = reinterpret_cast<const BlockQ6K*>(row_ptr);
      for (int b = 0; b < nb; ++b) {
        const float d = Fp16ToFp32(x[b].d);
        const uint8_t* ql = x[b].ql;
        const uint8_t* qh = x[b].qh;
        const int8_t* sc = x[b].scales;
        float* y = out + b * kQkK;
        for (int n = 0; n < kQkK; n += 128) {
          for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
          }
          y += 128;
          ql += 64;
          qh += 32;
          sc += 8;
        }
      }
      return;
    }
    default:
      std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
      return;
  }
}

void DispatchMatVecRows(GgmlType weight_type,
                        const uint8_t* rows_ptr,
                        size_t row_bytes,
                        size_t num_rows,
                        const void* q_input,
                        int cols,
                        float* y_out) {
  switch (weight_type) {
    case GgmlType::Q2_0C:
      MatVecRowsQ2_0C(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
      break;
    case GgmlType::Q4_K:
      MatVecRowsQ4K(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
      break;
    case GgmlType::Q6_K:
      MatVecRowsQ6K(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
      break;
    case GgmlType::Q8_0:
      MatVecRowsQ8_0(rows_ptr, row_bytes, num_rows, q_input, cols, y_out);
      break;
    case GgmlType::F32:
      for (size_t r = 0; r < num_rows; ++r) {
        y_out[r] = DotF32(reinterpret_cast<const float*>(rows_ptr + r * row_bytes),
                          static_cast<const float*>(q_input), cols);
      }
      break;
    case GgmlType::F16:
      for (size_t r = 0; r < num_rows; ++r) {
        y_out[r] = DotF32F16(static_cast<const float*>(q_input),
                             reinterpret_cast<const uint16_t*>(rows_ptr + r * row_bytes), cols);
      }
      break;
    default:
      std::memset(y_out, 0, num_rows * sizeof(float));
      break;
  }
}

void DispatchMatMulBatch(GgmlType weight_type,
                         const uint8_t* rows_ptr,
                         size_t row_bytes,
                         size_t num_rows,
                         const uint8_t* q_inputs,
                         size_t q_stride,
                         int batch,
                         int cols,
                         float* y_out,
                         size_t y_stride) {
  if (batch == 1) {
    DispatchMatVecRows(weight_type, rows_ptr, row_bytes, num_rows, q_inputs, cols, y_out);
    return;
  }
  switch (weight_type) {
    case GgmlType::Q2_0C:
      MatMulBatchQ2_0C(rows_ptr, row_bytes, num_rows, q_inputs, q_stride, batch, cols, y_out, y_stride);
      break;
    case GgmlType::Q4_K:
      MatMulBatchQ4K(rows_ptr, row_bytes, num_rows, q_inputs, q_stride, batch, cols, y_out, y_stride);
      break;
    case GgmlType::Q6_K:
      MatMulBatchQ6K(rows_ptr, row_bytes, num_rows, q_inputs, q_stride, batch, cols, y_out, y_stride);
      break;
    case GgmlType::Q8_0:
      MatMulBatchQ8_0(rows_ptr, row_bytes, num_rows, q_inputs, q_stride, batch, cols, y_out, y_stride);
      break;
    default:
      for (int t = 0; t < batch; ++t) {
        DispatchMatVecRows(weight_type, rows_ptr, row_bytes, num_rows,
                           q_inputs + static_cast<size_t>(t) * q_stride,
                           cols, y_out + static_cast<size_t>(t) * y_stride);
      }
      break;
  }
}

}  // namespace kernels
}  // namespace hymt
#endif  // HWY_ONCE
