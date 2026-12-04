#pragma once

#include "gguf/mmap_file.h"
#include "gguf/tensor_types.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hymt {

enum class GgufValueType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
};

// Lightweight metadata value referencing the mmapped GGUF file (zero-copy for strings/arrays)
struct GgufValue {
  GgufValueType type = GgufValueType::UINT32;
  GgufValueType array_elem_type = GgufValueType::UINT32;
  uint64_t u64 = 0;
  int64_t i64 = 0;
  double f64 = 0.0;
  bool b = false;
  std::string_view str;
  // For arrays: pointer into mmap right after (elem_type, count)
  const uint8_t* array_data = nullptr;
  uint64_t array_len = 0;
};

class GgufFile {
 public:
  bool Load(const std::string& path, std::string* out_error = nullptr);

  uint32_t version() const { return version_; }
  uint64_t tensor_count() const { return tensors_.size(); }
  uint64_t data_offset() const { return data_offset_; }

  bool HasKey(const std::string& key) const;
  std::string GetString(const std::string& key, const std::string& def = "") const;
  uint64_t GetUInt(const std::string& key, uint64_t def = 0) const;
  int64_t GetInt(const std::string& key, int64_t def = 0) const;
  float GetFloat(const std::string& key, float def = 0.0f) const;
  bool GetBool(const std::string& key, bool def = false) const;

  // Zero-copy string array extraction (returns string_views pointing into mmap)
  bool GetStringArray(const std::string& key, std::vector<std::string_view>& out) const;
  bool GetInt32Array(const std::string& key, std::vector<int32_t>& out) const;

  const TensorView* FindTensor(const std::string& name) const;
  const std::unordered_map<std::string, TensorView>& Tensors() const { return tensors_; }

 private:
  MmapFile mmap_;
  uint32_t version_ = 0;
  uint64_t data_offset_ = 0;
  std::unordered_map<std::string, GgufValue> kv_;
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace hymt
