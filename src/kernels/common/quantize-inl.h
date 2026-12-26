// Included in each Highway target namespace. Fused SwiGLU supplies its own extrema.
HWY_INLINE float MaxAbs(const float* src, size_t un) {
  const hn::ScalableTag<float> df;
  const size_t N = hn::Lanes(df);
  auto vmax = hn::Zero(df);
  size_t i = 0;
  for (; i + N <= un; i += N) {
    vmax = hn::Max(vmax, hn::Abs(hn::LoadU(df, src + i)));
  }
  float max_abs = hn::ReduceMax(df, vmax);
  for (; i < un; ++i) {
    const float a = std::fabs(src[i]);
    if (a > max_abs) max_abs = a;
  }

  return max_abs;
}

HWY_INLINE float QuantizeSymmetric(int8_t* dst, const float* src, size_t un, float max_abs) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  const float scale = max_abs / 127.0f;
  const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
  const auto vinv = hn::Set(df, inv_scale);
  size_t i = 0;
  for (; i + N <= un; i += N) {
    const auto q32 = hn::NearestInt(hn::Mul(hn::LoadU(df, src + i), vinv));
    hn::StoreU(hn::DemoteTo(di8, q32), di8, dst + i);
  }
  for (; i < un; ++i) {
    int v = static_cast<int>(std::lrintf(src[i] * inv_scale));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    dst[i] = static_cast<int8_t>(v);
  }
  return scale;
}

HWY_INLINE void PackQ2Activation(const float* xb, float amax, ActQ2_0C& dst) {
  HWY_ALIGN int8_t tmp[kActQ2_0CBlock];
  dst.d = QuantizeSymmetric(tmp, xb, kActQ2_0CBlock, amax);

  // Deinterleave into 4 x 64-byte groups matching Q2_0C packed byte bit lanes,
  // and precompute sum(qs) once for the whole matmul.
  size_t j = 0;
  int32_t sum = 0;
#if HWY_TARGET != HWY_SCALAR
  const hn::CappedTag<int8_t, kActQ2_0CBlock / 4> d8;
  const hn::Repartition<uint8_t, decltype(d8)> du8;
  const hn::Repartition<int16_t, decltype(d8)> d16;
  const hn::Repartition<int32_t, decltype(d8)> d32;
  const size_t N8 = hn::Lanes(d8);
  const auto ones_u8 = hn::Set(du8, static_cast<uint8_t>(1));
  const auto ones_i16 = hn::Set(d16, static_cast<int16_t>(1));
  auto vsum16 = hn::Zero(d16);
  for (; j + N8 <= kActQ2_0CBlock / 4; j += N8) {
    hn::Vec<decltype(d8)> v0, v1, v2, v3;
    hn::LoadInterleaved4(d8, tmp + 4 * j, v0, v1, v2, v3);
    hn::StoreU(v0, d8, dst.qs0 + j);
    hn::StoreU(v1, d8, dst.qs1 + j);
    hn::StoreU(v2, d8, dst.qs2 + j);
    hn::StoreU(v3, d8, dst.qs3 + j);
    vsum16 = hn::Add(vsum16, hn::SatWidenMulPairwiseAdd(d16, ones_u8, v0));
    vsum16 = hn::Add(vsum16, hn::SatWidenMulPairwiseAdd(d16, ones_u8, v1));
    vsum16 = hn::Add(vsum16, hn::SatWidenMulPairwiseAdd(d16, ones_u8, v2));
    vsum16 = hn::Add(vsum16, hn::SatWidenMulPairwiseAdd(d16, ones_u8, v3));
  }
  sum = hn::ReduceSum(d32, hn::WidenMulPairwiseAdd(d32, vsum16, ones_i16));
#endif
  for (; j < kActQ2_0CBlock / 4; ++j) {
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

HWY_INLINE void PackQ8KActivation(const float* xb, float min_s, float max_s, BlockQ8K& dst) {
  const float neg_min = -min_s;
  const float amax = std::fmax(max_s, neg_min);
  if (amax == 0.0f) {
    dst.d = 0.0f;
    std::memset(dst.qs, 0, sizeof(dst.qs));
    std::memset(dst.bsums, 0, sizeof(dst.bsums));
    return;
  }

  float max_val;
  if (max_s > neg_min) {
    max_val = max_s;
  } else if (neg_min > max_s) {
    max_val = min_s;
  } else {
    // Exact tie between +amax and -amax: match GGML first-match sign scan.
    max_val = amax;
    for (int j = 0; j < kQkK; ++j) {
      if (std::fabs(xb[j]) == amax) {
        max_val = xb[j];
        break;
      }
    }
  }

  const hn::ScalableTag<float> df;
  const hn::Rebind<int32_t, decltype(df)> di32;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);

  const float iscale = -127.0f / max_val;
  dst.d = 1.0f / iscale;
  const auto viscale = hn::Set(df, iscale);
  const auto vmin_v = hn::Set(df, -128.0f);
  const auto vmax_v = hn::Set(df, 127.0f);

  int i = 0;
  for (; i + static_cast<int>(N) <= kQkK; i += static_cast<int>(N)) {
    const auto scaled =
        hn::Clamp(hn::Round(hn::Mul(hn::LoadU(df, xb + i), viscale)), vmin_v, vmax_v);
    hn::StoreU(hn::DemoteTo(di8, hn::ConvertTo(di32, scaled)), di8, dst.qs + i);
  }
  for (; i < kQkK; ++i) {
    int32_t v = static_cast<int32_t>(std::lrintf(xb[i] * iscale));
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    dst.qs[i] = static_cast<int8_t>(v);
  }

#if HWY_TARGET != HWY_SCALAR
  const hn::FixedTag<int8_t, 16> di8_16;
  const hn::FixedTag<uint8_t, 16> du8_16;
  const hn::FixedTag<int16_t, 8> di16_8;
  const hn::FixedTag<int32_t, 4> di32_4;
  const hn::FixedTag<int16_t, 4> di16_4;
  const auto ones_u8 = hn::Set(du8_16, static_cast<uint8_t>(1));
  const auto ones_i16 = hn::Set(di16_8, static_cast<int16_t>(1));
  auto sum16 = [&](const int8_t* p) {
    return hn::WidenMulPairwiseAdd(
        di32_4, hn::SatWidenMulPairwiseAdd(di16_8, ones_u8, hn::LoadU(di8_16, p)), ones_i16);
  };
  for (int j = 0; j < kQkK / 16; j += 4) {
    const auto s0 = sum16(dst.qs + (j + 0) * 16);
    const auto s1 = sum16(dst.qs + (j + 1) * 16);
    const auto s2 = sum16(dst.qs + (j + 2) * 16);
    const auto s3 = sum16(dst.qs + (j + 3) * 16);
    const auto p01 = hn::Add(hn::ConcatEven(di32_4, s1, s0), hn::ConcatOdd(di32_4, s1, s0));
    const auto p23 = hn::Add(hn::ConcatEven(di32_4, s3, s2), hn::ConcatOdd(di32_4, s3, s2));
    const auto sums = hn::Add(hn::ConcatEven(di32_4, p23, p01), hn::ConcatOdd(di32_4, p23, p01));
    hn::StoreU(hn::DemoteTo(di16_4, sums), di16_4, dst.bsums + j);
  }
#else
  for (int j = 0; j < kQkK / 16; ++j) {
    const int8_t* qj = dst.qs + j * 16;
    int sum = 0;
    for (int l = 0; l < 16; ++l) sum += qj[l];
    dst.bsums[j] = static_cast<int16_t>(sum);
  }
#endif
}
