// Shared target-specific Highway helpers for quantized MatMul kernels.
// Included inside `namespace hymt::kernels::HWY_NAMESPACE` (intentionally without
// #pragma once so hwy/foreach_target.h re-expands it for every SIMD target).

#if HWY_TARGET != HWY_SCALAR

#undef HYMT_USE_DOT32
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

// 4-way horizontal sum of 4 x int32[4] vectors -> 1 x int32[4].
template <class D32, class V32>
HWY_INLINE V32 Hsum4I32x4(D32 d32, V32 x0, V32 x1, V32 x2, V32 x3) {
  const hn::Repartition<int64_t, D32> d64;
  const auto t0 = hn::Add(hn::InterleaveLower(d32, x0, x1), hn::InterleaveUpper(d32, x0, x1));
  const auto t1 = hn::Add(hn::InterleaveLower(d32, x2, x3), hn::InterleaveUpper(d32, x2, x3));
  return hn::Add(
      hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
      hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
}

// 4-way horizontal sum of 4 x int32[8] vectors -> 1 x int32[4].
template <class D32, class V32>
HWY_INLINE hn::Vec<hn::Half<D32>> Hsum4I32x8(D32 d32, V32 x0, V32 x1, V32 x2, V32 x3) {
  const hn::Repartition<int64_t, D32> d64;
  const hn::Half<D32> dh32;
  const auto t0 = hn::Add(hn::InterleaveLower(d32, x0, x1), hn::InterleaveUpper(d32, x0, x1));
  const auto t1 = hn::Add(hn::InterleaveLower(d32, x2, x3), hn::InterleaveUpper(d32, x2, x3));
  const auto s8 = hn::Add(
      hn::BitCast(d32, hn::InterleaveLower(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))),
      hn::BitCast(d32, hn::InterleaveUpper(d64, hn::BitCast(d64, t0), hn::BitCast(d64, t1))));
  return hn::Add(hn::LowerHalf(dh32, s8), hn::UpperHalf(dh32, s8));
}

#endif  // HWY_TARGET != HWY_SCALAR
