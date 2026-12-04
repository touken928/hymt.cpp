#include "kernels/kernels.h"

#include <cstring>

namespace hymt {
namespace kernels {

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
