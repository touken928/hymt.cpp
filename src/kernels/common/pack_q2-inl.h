// Included in each Highway target namespace. SwiGLU can supply the
// activation maximum directly and skip a separate scan of the block.
HWY_INLINE void PackQ2Activation(const float* xb, float amax, ActQ2_0C& dst) {
  const hn::ScalableTag<float> df;
  const hn::Rebind<int8_t, decltype(df)> di8;
  const size_t N = hn::Lanes(df);
  HWY_ALIGN int8_t tmp[kActQ2_0CBlock];
  const float d = amax / 127.0f;
  const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
  dst.d = d;

  const auto vid = hn::Set(df, id);
  int i = 0;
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
