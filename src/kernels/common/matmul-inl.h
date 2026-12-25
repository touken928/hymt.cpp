// Included inside the Highway target namespace for each quantization format.
template <class Block, auto Dot1, auto Dot4, class Act>
HWY_INLINE void MatVecRows(const uint8_t* rows, size_t stride, size_t count,
                           const Act* input, int blocks, float* out) {
  auto row = [&](size_t r) { return reinterpret_cast<const Block*>(rows + r * stride); };
  size_t r = 0;
#if HWY_TARGET != HWY_SCALAR
  for (; r + 4 <= count; r += 4)
    Dot4(row(r), row(r + 1), row(r + 2), row(r + 3), input, blocks, out + r);
#endif
  for (; r < count; ++r) out[r] = Dot1(row(r), input, blocks, 1);
}

// Strided dot products cover both unpaired rows and scalar-only targets.
template <class Block, auto Dot1, class Act>
HWY_INLINE void PackedRows(const uint8_t* rows, size_t stride, size_t count,
                          const Act* input, int batch, int blocks,
                          float* out, size_t out_stride) {
  for (size_t r = 0; r < count; ++r) {
    const auto* w = reinterpret_cast<const Block*>(rows + r * stride);
    for (int t = 0; t < batch; ++t)
      out[static_cast<size_t>(t) * out_stride + r] = Dot1(w, input + t, blocks, batch);
  }
}

constexpr size_t kRowTile = 16;
constexpr int kTokenTile = 256;

// Packed activations are [block][token]. SIMD kernels accumulate pairs of rows
// in row-major order, then transpose once into the caller's token-major output.
template <class Block, auto Dot1, class Act, class Tile>
HWY_INLINE void PackedMatMul(const uint8_t* rows, size_t stride, size_t count,
                             const Act* input, int batch, int blocks,
                             float* out, size_t out_stride, Tile tile) {
  size_t r = 0;
#if HWY_TARGET != HWY_SCALAR
  HWY_ALIGN float acc[kRowTile][kTokenTile];
  const size_t paired = count & ~size_t{1};
  while (r < paired) {
    const size_t m = std::min(kRowTile, paired - r);
    for (int t = 0; t < batch; t += kTokenTile) {
      const int n = std::min(kTokenTile, batch - t);
      for (size_t i = 0; i < m; ++i) std::fill_n(acc[i], n, 0.f);
      for (int b = 0; b < blocks; ++b) {
        auto weight = [&](size_t i) -> const Block& {
          return reinterpret_cast<const Block*>(rows + (r + i) * stride)[b];
        };
        tile(weight, input + static_cast<size_t>(b) * batch + t, m, n, acc);
      }
      for (int j = 0; j < n; ++j)
        for (size_t i = 0; i < m; ++i)
          out[static_cast<size_t>(t + j) * out_stride + r + i] = acc[i][j];
    }
    r += m;
  }
#endif
  if (r < count)
    PackedRows<Block, Dot1>(rows + r * stride, stride, count - r, input, batch, blocks,
                            out + r, out_stride);
}
