#pragma once

// Plain C++ kernel declarations (NO hwy/highway.h included here to keep build times fast).

#include "gguf/tensor_types.h"

#include <cstdint>

namespace hymt {
namespace kernels {

// Returns the runtime-dispatched Highway SIMD target name (e.g., "AVX2", "AVX3", "NEON").
const char* ActiveSimdTargetName();

// Elementwise & attention primitives
void RmsNorm(float* out, const float* x, const float* weight, int n, float eps);
void ComputeRopeCosSin(float* cos_out, float* sin_out, int head_dim, int pos, float freq_base);
void ApplyRopeNeoxPrecomputed(float* vec, const float* cos_tbl, const float* sin_tbl, int head_dim);
void ApplyRopeNeox(float* vec, int head_dim, int pos, float freq_base);
void SwiGLU(float* out, const float* gate, const float* up, int n);
void Softmax(float* x, int n);
void VecAdd(float* dst, const float* src, int n);
float DotF32(const float* a, const float* b, int n);
void AxpyF32(float* y, float a, const float* x, int n);
float DotF32F16(const float* a, const uint16_t* b, int n);
void AxpyF32F16(float* y, float a, const uint16_t* x, int n);
void ConvertF32ToF16(uint16_t* dst, const float* src, int n);

// Single-dispatch fused attention head kernels (eliminates per-step HWY dispatch overhead)
void AttentionHeadF16(const float* q, const uint16_t* k_base, const uint16_t* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf, float* out);
void AttentionHeadF32(const float* q, const float* k_base, const float* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf, float* out);
// 4-head GQA fused attention: shares K/V loads & FP16->FP32 conversions across 4 query heads!
void AttentionGqa4F16(const float* q4, const uint16_t* k_base, const uint16_t* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf4, float* out4);
void AttentionGqa4F32(const float* q4, const float* k_base, const float* v_base,
                      int seq_len, int head_dim, float scale, float* att_buf4, float* out4);

// Online activation quantization & row dequantization
size_t QuantizedInputBytes(GgmlType weight_type, int cols);
void QuantizeInputFor(GgmlType weight_type, const float* x, int cols, void* q_scratch);
// Block-major packed quantization for batched prefill: stores block `b` of token `tok_idx` at `[b * batch + tok_idx]`
void QuantizeInputPacked(GgmlType weight_type, const float* x, int cols,
                         uint8_t* q_buf, size_t q_stride, int tok_idx, int batch);
void DequantizeRow(GgmlType type, const uint8_t* row_ptr, float* out, int cols);

// Multi-row quantized MatVec kernels (4-row microkernels, single HWY dispatch per chunk)
void MatVecRowsQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const void* q_input, int cols, float* y_out);
void MatVecRowsQ4K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                   const void* q_input, int cols, float* y_out);
void MatVecRowsQ6K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                   const void* q_input, int cols, float* y_out);
void MatVecRowsQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const void* q_input, int cols, float* y_out);

// Unified multi-row matvec dispatcher (decode)
void DispatchMatVecRows(GgmlType weight_type,
                        const uint8_t* rows_ptr,
                        size_t row_bytes,
                        size_t num_rows,
                        const void* q_input,
                        int cols,
                        float* y_out);

// L1-tiled 2D batched MatMul kernels for prefill (block-major packed activations, arbitrary batch >= 1)
void MatMulBatchQ2_0C(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                      const uint8_t* q_inputs, size_t q_stride, int batch,
                      int cols, float* y_out, size_t y_stride);
void MatMulBatchQ4K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, size_t q_stride, int batch,
                    int cols, float* y_out, size_t y_stride);
void MatMulBatchQ6K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, size_t q_stride, int batch,
                    int cols, float* y_out, size_t y_stride);
void MatMulBatchQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const uint8_t* q_inputs, size_t q_stride, int batch,
                     int cols, float* y_out, size_t y_stride);

void DispatchMatMulBatch(GgmlType weight_type,
                         const uint8_t* rows_ptr,
                         size_t row_bytes,
                         size_t num_rows,
                         const uint8_t* q_inputs,
                         size_t q_stride,
                         int batch,
                         int cols,
                         float* y_out,
                         size_t y_stride);

}  // namespace kernels
}  // namespace hymt
