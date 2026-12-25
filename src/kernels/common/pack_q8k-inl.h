// Included in each Highway target namespace. SwiGLU can supply the
// activation min/max directly and skip a separate scan of the block.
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
