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
