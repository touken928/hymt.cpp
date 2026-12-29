#pragma once

// Plain C++ kernel declarations (NO hwy/highway.h included here to keep build times fast).

#include "gguf/tensor_types.h"

#include <cstdint>

namespace hymt {
namespace kernels {

// Returns the runtime-dispatched Highway SIMD target name (e.g., "AVX2", "AVX3", "NEON").
const char* ActiveSimdTargetName();

// Elementwise & attention primitives
int ArgMax(const float* x, int n);
void RmsNorm(float* out, const float* x, const float* weight, int n, float eps);
void ComputeRopeCosSin(float* cos_out, float* sin_out, int head_dim, int pos, float freq_base);
void ApplyRopeNeoxPrecomputed(float* vec, const float* cos_tbl, const float* sin_tbl, int head_dim);
void SwiGLU(float* out, const float* gate, const float* up, int n);
// Overwrites one 256-element gate block with SwiGLU and packs it for Down.
void SwiGLUQ2(float* gate, const float* up, ActQ2_0C* dst);
void SwiGLUQ8K(float* gate, const float* up, BlockQ8K* dst);
void VecAdd(float* dst, const float* src, int n);
float DotF32(const float* a, const float* b, int n);
float DotF32F16(const float* a, const uint16_t* b, int n);
float QuantizeF32ToQ8(int8_t* dst, const float* src, int n);

// Single-dispatch fused Q8_0 attention kernels (INT8 Q*K^T dot product + L1-tiled P*V)
void AttentionHeadQ8(const float* q, const int8_t* k_base, const float* k_scales,
                     const int8_t* v_base, const float* v_scales,
                     int seq_len, int head_dim, float scale, float* att_buf, float* out);
void AttentionGqa4Q8(const float* q4, const int8_t* k_base, const float* k_scales,
                     const int8_t* v_base, const float* v_scales,
                     int seq_len, int head_dim, float scale, float* att_buf4, float* out4);
// Partial-range GQA4 Q8_0 attention for Split-K (FlashDecoding): writes unnormalized
// weighted V sums to `out4`, per-head max logits to `max4`, and exp sums to `sum4`.
void AttentionGqa4Q8Partial(const float* q4, const int8_t* k_base, const float* k_scales,
                            const int8_t* v_base, const float* v_scales,
                            int chunk_len, int head_dim, float scale, float* att_buf4,
                            float* out4, float* max4, float* sum4);
// Merges `num_splits` partial GQA4 results (each slot has stride `slot_floats`:
// [0..4*head_dim-1] out4, [+0..+3] max4, [+4..+7] sum4) into normalized `out4`.
void AttentionGqa4MergeSplits(const float* partials, size_t slot_floats,
                              int num_splits, int head_dim, float* out4);

// Online activation quantization & row dequantization
void QuantizeInputFor(GgmlType weight_type, const float* x, int cols, void* q_scratch);
// Block-major packed quantization for batched prefill: stores block `b` of token `tok_idx` at `[b * batch + tok_idx]`
void QuantizeInputPacked(GgmlType weight_type, const float* x, int cols,
                         uint8_t* q_buf, size_t q_stride, int tok_idx, int batch);
void DequantizeRow(GgmlType type, const uint8_t* row_ptr, float* out, int cols);

// Private coarse projection format. Rounds up to full 4-row quads.
struct Q2Quad {
  uint16_t d[4];
  uint8_t qs[4][kQk2_0C / 4];
};
static_assert(sizeof(Q2Quad) == 4 * sizeof(BlockQ2_0C));

struct CoarseQ2 {
  Q2Quad* groups;
  int blocks;

  // Address one logical row identically when packing, scoring isolated
  // tokens and unpacking batch tiles. Full SIMD groups use groups directly.
  struct Row {
    Q2Quad* group;
    size_t lane;
    struct Block {
      uint16_t& d;
      uint8_t* qs;
    };
    Block operator[](int b) const { return {group[b].d[lane], group[b].qs[lane]}; }
  };

  Row operator[](size_t r) const { return {groups + (r / 4) * blocks, r % 4}; }
};

// Scores [begin, end). Activations are contiguous for one token and
// block-major for a batch. Output starts at the first requested row.
void ProjectCoarseQ2(const CoarseQ2& w, size_t begin, size_t end, const void* input,
                     int batch, float* out, size_t stride);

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
                      const uint8_t* q_inputs, int batch,
                      int cols, float* y_out, size_t y_stride);
void MatMulBatchQ4K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, int batch,
                    int cols, float* y_out, size_t y_stride);
void MatMulBatchQ6K(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                    const uint8_t* q_inputs, int batch,
                    int cols, float* y_out, size_t y_stride);
void MatMulBatchQ8_0(const uint8_t* rows_ptr, size_t row_bytes, size_t num_rows,
                     const uint8_t* q_inputs, int batch,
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
