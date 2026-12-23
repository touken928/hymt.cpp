#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hymt {

// GGML tensor quantization / data type IDs (GGUF v3 compatible + custom Q2_0C / STQ1_0)
enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  BF16 = 30,
  Q2_0C = 45,   // Hy-MT 2-bit per-channel symmetric quantization (512 weights / 130 bytes; llama.cpp PR #19357)
  STQ1_0 = 41,  // Reserved for 1-bit / ternary extensions
};

inline const char* GgmlTypeName(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return "F32";
    case GgmlType::F16: return "F16";
    case GgmlType::Q4_0: return "Q4_0";
    case GgmlType::Q8_0: return "Q8_0";
    case GgmlType::Q4_K: return "Q4_K";
    case GgmlType::Q6_K: return "Q6_K";
    case GgmlType::Q8_K: return "Q8_K";
    case GgmlType::BF16: return "BF16";
    case GgmlType::Q2_0C: return "Q2_0C";
    case GgmlType::STQ1_0: return "STQ1_0";
    default: return "UNKNOWN";
  }
}

// IEEE 754 binary16 <-> binary32 scalar conversion helpers
inline float Fp16ToFp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

inline uint16_t Fp32ToFp16(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(uint32_t));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  } else if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

// Quantization block constants
constexpr int kQk8_0 = 32;
constexpr int kQkK = 256;
constexpr int kQk2_0C = 512;

#pragma pack(push, 1)

// Q8_0: 32 int8 weights + 1 fp16 scale = 34 bytes
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[kQk8_0];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 size mismatch");

// Q4_K: 256 4-bit weights = 144 bytes
struct BlockQ4K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[kQkK / 2];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K size mismatch");

inline void GetScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

// Q6_K: 256 6-bit weights = 210 bytes
struct BlockQ6K {
  uint8_t ql[kQkK / 2];
  uint8_t qh[kQkK / 4];
  int8_t scales[kQkK / 16];
  uint16_t d;
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K size mismatch");

// Q2_0C: 512 2-bit weights (LSB-first 4 per byte, levels {-3,-1,+1,+3}*d) + 1 fp16 scale = 130 bytes
struct BlockQ2_0C {
  uint16_t d;
  uint8_t qs[kQk2_0C / 4];
};
static_assert(sizeof(BlockQ2_0C) == 130, "BlockQ2_0C size mismatch");

#pragma pack(pop)

// Internal 64-byte cache-line-aligned activation structs (qs at offset 0 -> ZERO 64B split loads!)

// Q8_K activation block (used internally for Q4_K and Q6_K; padded to 320B = 5 exact cache lines)
struct alignas(64) BlockQ8K {
  int8_t qs[kQkK];            // offset 0..255 (4 exact 64B cache lines)
  int16_t bsums[kQkK / 16];   // offset 256..287 (32B aligned)
  float d;                    // offset 288..291
};
static_assert(sizeof(BlockQ8K) == 320, "BlockQ8K alignment mismatch");

struct alignas(64) ActQ8_0 {
  int8_t qs[kQk8_0];          // offset 0..31 (32B aligned)
  float d;                    // offset 32..35
};
static_assert(sizeof(ActQ8_0) == 64, "ActQ8_0 alignment mismatch");

// Pre-deinterleaved 256-element Q8 activation block for Q2_0C (matches Q8_K granularity):
// 256 weights = 64 packed bytes of Q2_0C -> 2 full 256-bit vpmaddubsw passes on AVX2!
// Overflow proof: max int16 lane = 2 passes * 4 bit-planes * (2 * 3 * 127) = 6,096 << 32,767!
// Precomputes `sum` so sum((2*q - 3)*x) = 2*sum(q*x) - 3*sum(x) (q in {0,1,2,3}).
constexpr int kActQ2_0CBlock = 256;
struct alignas(64) ActQ2_0C {
  int8_t qs0[64];  // offset 0..63   (indices 0, 4, 8, ..., 252)
  int8_t qs1[64];  // offset 64..127 (indices 1, 5, 9, ..., 253)
  int8_t qs2[64];  // offset 128..191 (indices 2, 6, 10, ..., 254)
  int8_t qs3[64];  // offset 192..255 (indices 3, 7, 11, ..., 255)
  float d;         // offset 256..259
  int32_t sum;     // offset 260..263
};
static_assert(sizeof(ActQ2_0C) == 320, "ActQ2_0C alignment mismatch");

inline size_t BlockSize(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return 1;
    case GgmlType::F16: return 1;
    case GgmlType::BF16: return 1;
    case GgmlType::Q8_0: return kQk8_0;
    case GgmlType::Q4_K: return kQkK;
    case GgmlType::Q6_K: return kQkK;
    case GgmlType::Q8_K: return kQkK;
    case GgmlType::Q2_0C: return kQk2_0C;
    default: return 0;
  }
}

inline size_t TypeSizeBytes(GgmlType t) {
  switch (t) {
    case GgmlType::F32: return sizeof(float);
    case GgmlType::F16: return sizeof(uint16_t);
    case GgmlType::BF16: return sizeof(uint16_t);
    case GgmlType::Q8_0: return sizeof(BlockQ8_0);
    case GgmlType::Q4_K: return sizeof(BlockQ4K);
    case GgmlType::Q6_K: return sizeof(BlockQ6K);
    case GgmlType::Q8_K: return sizeof(BlockQ8K);
    case GgmlType::Q2_0C: return sizeof(BlockQ2_0C);
    default: return 0;
  }
}

// Zero-copy read-only view into an mmapped tensor
struct TensorView {
  const uint8_t* data = nullptr;
  uint64_t cols = 0;       // Innermost dimension (ne[0])
  uint64_t rows = 1;       // Product of outer dimensions (ne[1] * ...)
  GgmlType type = GgmlType::F32;
  size_t row_bytes = 0;

  bool Valid() const { return data != nullptr && cols > 0; }

  const uint8_t* RowPtr(uint64_t row) const {
    return data + row * row_bytes;
  }

  const float* AsF32() const {
    return reinterpret_cast<const float*>(data);
  }
};

}  // namespace hymt
