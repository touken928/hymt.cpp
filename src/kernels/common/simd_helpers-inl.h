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

// Keep the Highway target attributes under clang-cl delayed template parsing.
template <class D32, class V32>
HWY_INLINE V32 AddPairsI32x4(D32 d32, V32 a, V32 b) {
  return hn::Add(hn::ConcatEven(d32, b, a), hn::ConcatOdd(d32, b, a));
}

// 4-way horizontal sum of 4 x int32[4] vectors -> 1 x int32[4].
template <class D32, class V32>
HWY_INLINE V32 Hsum4I32x4(D32 d32, V32 x0, V32 x1, V32 x2, V32 x3) {
  return AddPairsI32x4(d32, AddPairsI32x4(d32, x0, x1), AddPairsI32x4(d32, x2, x3));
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

// Sums int32 lanes of all 128-bit blocks together -> int32x4.
template <class D32, class V32>
HWY_INLINE hn::Vec<hn::FixedTag<int32_t, 4>> SumBlocksI32x4(D32 d32, V32 v) {
  if constexpr (hn::MaxLanes(d32) == 4) {
    return v;
  } else if constexpr (hn::MaxLanes(d32) == 8) {
    const hn::Half<D32> dh;
    return hn::Add(hn::LowerHalf(dh, v), hn::UpperHalf(dh, v));
  } else {
    const hn::Half<D32> dh;
    const hn::Half<decltype(dh)> dq;
    const auto h = hn::Add(hn::LowerHalf(dh, v), hn::UpperHalf(dh, v));
    return hn::Add(hn::LowerHalf(dq, h), hn::UpperHalf(dq, h));
  }
}

// 4-lane FP16 -> FP32 conversion (hardware vcvtph2ps/fcvtl when available, exact fallback otherwise).
template <class DF4>
HWY_INLINE hn::Vec<DF4> Fp16x4ToFp32(DF4 df4, const uint16_t* bits) {
  const hn::Rebind<hwy::float16_t, DF4> df16;
  const hn::Rebind<uint16_t, DF4> du16;
  return hn::PromoteTo(df4, hn::BitCast(df16, hn::LoadU(du16, bits)));
}

template <class DF4>
HWY_INLINE hn::Vec<DF4> Fp16x4ToFp32(DF4 df4, uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) {
  const uint16_t bits[4] = {h0, h1, h2, h3};
  return Fp16x4ToFp32(df4, bits);
}

// 4-way horizontal sum of 4 x int16[N16] accumulators (N16 >= 16, |lane| <= 8191) -> int32[4].
// Uses a 2-level int16 add-tree before a single vpmaddwd(1) to avoid multi-port contention.
template <class D16, class V16>
HWY_INLINE hn::Vec<hn::FixedTag<int32_t, 4>> Hsum4I16ToI32x4(D16 d16, V16 a0, V16 a1, V16 a2, V16 a3) {
  const hn::Repartition<int32_t, D16> d32;
  const hn::Repartition<int64_t, D16> d64;
  const auto b0 = hn::BitCast(d32, a0), b1 = hn::BitCast(d32, a1);
  const auto b2 = hn::BitCast(d32, a2), b3 = hn::BitCast(d32, a3);
  const auto t01 = hn::Add(hn::BitCast(d16, hn::InterleaveLower(d32, b0, b1)),
                           hn::BitCast(d16, hn::InterleaveUpper(d32, b0, b1)));
  const auto t23 = hn::Add(hn::BitCast(d16, hn::InterleaveLower(d32, b2, b3)),
                           hn::BitCast(d16, hn::InterleaveUpper(d32, b2, b3)));
  const auto u01 = hn::BitCast(d64, t01), u23 = hn::BitCast(d64, t23);
  const auto tr = hn::Add(hn::BitCast(d16, hn::InterleaveLower(d64, u01, u23)),
                          hn::BitCast(d16, hn::InterleaveUpper(d64, u01, u23)));
  return SumBlocksI32x4(d32, hn::WidenMulPairwiseAdd(d32, tr, hn::Set(d16, static_cast<int16_t>(1))));
}

// 4-way horizontal sum of 4 x int32[N32] vectors -> int32[4].
template <class D32, class V32>
HWY_INLINE hn::Vec<hn::FixedTag<int32_t, 4>> Hsum4I32ToI32x4(D32 d32, V32 v0, V32 v1, V32 v2, V32 v3) {
  const hn::FixedTag<int32_t, 4> di4;
  if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(d32) == 4) {
    return Hsum4I32x4(d32, v0, v1, v2, v3);
  } else if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(d32) == 8) {
    return Hsum4I32x8(d32, v0, v1, v2, v3);
  } else if constexpr (!HWY_HAVE_SCALABLE && hn::MaxLanes(d32) == 16) {
    const hn::Half<D32> dh;
    return Hsum4I32x8(dh,
                      hn::Add(hn::LowerHalf(dh, v0), hn::UpperHalf(dh, v0)),
                      hn::Add(hn::LowerHalf(dh, v1), hn::UpperHalf(dh, v1)),
                      hn::Add(hn::LowerHalf(dh, v2), hn::UpperHalf(dh, v2)),
                      hn::Add(hn::LowerHalf(dh, v3), hn::UpperHalf(dh, v3)));
  } else {
    HWY_ALIGN int32_t tmp[4] = {
        hn::ReduceSum(d32, v0),
        hn::ReduceSum(d32, v1),
        hn::ReduceSum(d32, v2),
        hn::ReduceSum(d32, v3),
    };
    return hn::Load(di4, tmp);
  }
}

#endif  // HWY_TARGET != HWY_SCALAR
