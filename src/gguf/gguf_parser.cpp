#include "gguf/gguf_parser.h"

#include <cstring>

namespace hymt {

namespace {

class Cursor {
 public:
  Cursor(const uint8_t* data, size_t size) : data_(data), size_(size) {}

  size_t pos() const { return pos_; }
  size_t remaining() const { return pos_ <= size_ ? size_ - pos_ : 0; }

  template <typename T>
  bool Read(T& out) {
    if (remaining() < sizeof(T)) return false;
    std::memcpy(&out, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return true;
  }

  bool ReadStringView(std::string_view& out) {
    uint64_t len = 0;
    if (!Read(len)) return false;
    if (remaining() < len) return false;
    out = std::string_view(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len));
    pos_ += static_cast<size_t>(len);
    return true;
  }

  bool Skip(size_t n) {
    if (remaining() < n) return false;
    pos_ += n;
    return true;
  }

  const uint8_t* ptr() const { return data_ + pos_; }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_ = 0;
};

bool SkipValue(Cursor& cur, GgufValueType type) {
  switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::INT8:
    case GgufValueType::BOOL:
      return cur.Skip(1);
    case GgufValueType::UINT16:
    case GgufValueType::INT16:
      return cur.Skip(2);
    case GgufValueType::UINT32:
    case GgufValueType::INT32:
    case GgufValueType::FLOAT32:
      return cur.Skip(4);
    case GgufValueType::UINT64:
    case GgufValueType::INT64:
    case GgufValueType::FLOAT64:
      return cur.Skip(8);
    case GgufValueType::STRING: {
      std::string_view sv;
      return cur.ReadStringView(sv);
    }
    case GgufValueType::ARRAY: {
      uint32_t et = 0;
      uint64_t len = 0;
      if (!cur.Read(et) || !cur.Read(len)) return false;
      auto elem_type = static_cast<GgufValueType>(et);
      // Fast path for fixed-size arrays
      size_t elem_size = 0;
      switch (elem_type) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL: elem_size = 1; break;
        case GgufValueType::UINT16:
        case GgufValueType::INT16: elem_size = 2; break;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32: elem_size = 4; break;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64: elem_size = 8; break;
        default: break;
      }
      if (elem_size > 0) {
        return cur.Skip(static_cast<size_t>(len) * elem_size);
      }
      for (uint64_t i = 0; i < len; ++i) {
        if (!SkipValue(cur, elem_type)) return false;
      }
      return true;
    }
    default:
      return false;
  }
}

bool ReadValue(Cursor& cur, GgufValueType type, GgufValue& out) {
  out = GgufValue{};
  out.type = type;
  switch (type) {
    case GgufValueType::UINT8: { uint8_t v = 0; if (!cur.Read(v)) return false; out.u64 = v; out.i64 = v; return true; }
    case GgufValueType::INT8: { int8_t v = 0; if (!cur.Read(v)) return false; out.i64 = v; out.u64 = static_cast<uint64_t>(v); return true; }
    case GgufValueType::UINT16: { uint16_t v = 0; if (!cur.Read(v)) return false; out.u64 = v; out.i64 = v; return true; }
    case GgufValueType::INT16: { int16_t v = 0; if (!cur.Read(v)) return false; out.i64 = v; out.u64 = static_cast<uint64_t>(v); return true; }
    case GgufValueType::UINT32: { uint32_t v = 0; if (!cur.Read(v)) return false; out.u64 = v; out.i64 = v; return true; }
    case GgufValueType::INT32: { int32_t v = 0; if (!cur.Read(v)) return false; out.i64 = v; out.u64 = static_cast<uint64_t>(v); return true; }
    case GgufValueType::UINT64: { uint64_t v = 0; if (!cur.Read(v)) return false; out.u64 = v; out.i64 = static_cast<int64_t>(v); return true; }
    case GgufValueType::INT64: { int64_t v = 0; if (!cur.Read(v)) return false; out.i64 = v; out.u64 = static_cast<uint64_t>(v); return true; }
    case GgufValueType::FLOAT32: { float v = 0.0f; if (!cur.Read(v)) return false; out.f64 = v; return true; }
    case GgufValueType::FLOAT64: { double v = 0.0; if (!cur.Read(v)) return false; out.f64 = v; return true; }
    case GgufValueType::BOOL: { uint8_t v = 0; if (!cur.Read(v)) return false; out.b = (v != 0); return true; }
    case GgufValueType::STRING:
      return cur.ReadStringView(out.str);
    case GgufValueType::ARRAY: {
      uint32_t et = 0;
      uint64_t len = 0;
      if (!cur.Read(et) || !cur.Read(len)) return false;
      out.array_elem_type = static_cast<GgufValueType>(et);
      out.array_len = len;
      out.array_data = cur.ptr();
      // Advance cursor past array payload
      size_t elem_size = 0;
      switch (out.array_elem_type) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL: elem_size = 1; break;
        case GgufValueType::UINT16:
        case GgufValueType::INT16: elem_size = 2; break;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32: elem_size = 4; break;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64: elem_size = 8; break;
        default: break;
      }
      if (elem_size > 0) {
        return cur.Skip(static_cast<size_t>(len) * elem_size);
      }
      for (uint64_t i = 0; i < len; ++i) {
        if (!SkipValue(cur, out.array_elem_type)) return false;
      }
      return true;
    }
    default:
      return false;
  }
}

}  // namespace

bool GgufFile::Load(const std::string& path, std::string* out_error) {
  kv_.clear();
  tensors_.clear();
  if (!mmap_.Open(path, out_error)) {
    return false;
  }

  Cursor cur(mmap_.data(), mmap_.size());
  char magic[4] = {};
  if (!cur.Read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
    if (out_error) *out_error = "Invalid GGUF magic header";
    return false;
  }

  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!cur.Read(version_) || !cur.Read(n_tensors) || !cur.Read(n_kv)) {
    if (out_error) *out_error = "Truncated GGUF header";
    return false;
  }
  if (version_ < 2 || version_ > 3) {
    if (out_error) *out_error = "Unsupported GGUF version: " + std::to_string(version_);
    return false;
  }

  kv_.reserve(static_cast<size_t>(n_kv));
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string_view key;
    uint32_t vtype = 0;
    if (!cur.ReadStringView(key) || !cur.Read(vtype)) {
      if (out_error) *out_error = "Truncated GGUF metadata key/type";
      return false;
    }
    GgufValue val;
    if (!ReadValue(cur, static_cast<GgufValueType>(vtype), val)) {
      if (out_error) *out_error = "Failed to parse GGUF metadata value for key: " + std::string(key);
      return false;
    }
    kv_.emplace(std::string(key), val);
  }

  struct RawTensorDesc {
    std::string name;
    uint64_t cols = 0;
    uint64_t rows = 1;
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;
  };
  std::vector<RawTensorDesc> descs;
  descs.reserve(static_cast<size_t>(n_tensors));

  for (uint64_t i = 0; i < n_tensors; ++i) {
    std::string_view name;
    uint32_t ndims = 0;
    if (!cur.ReadStringView(name) || !cur.Read(ndims) || ndims == 0 || ndims > 4) {
      if (out_error) *out_error = "Invalid tensor header in GGUF";
      return false;
    }
    RawTensorDesc d;
    d.name = std::string(name);
    for (uint32_t dim = 0; dim < ndims; ++dim) {
      uint64_t ne = 0;
      if (!cur.Read(ne)) {
        if (out_error) *out_error = "Truncated tensor dimensions";
        return false;
      }
      if (dim == 0) {
        d.cols = ne;
      } else {
        d.rows *= ne;
      }
    }
    uint32_t ttype = 0;
    if (!cur.Read(ttype) || !cur.Read(d.offset)) {
      if (out_error) *out_error = "Truncated tensor type/offset";
      return false;
    }
    d.type = static_cast<GgmlType>(ttype);
    descs.push_back(std::move(d));
  }

  const uint64_t alignment = GetUInt("general.alignment", 32);
  const uint64_t pos = static_cast<uint64_t>(cur.pos());
  data_offset_ = (pos + alignment - 1) / alignment * alignment;
  if (data_offset_ > mmap_.size()) {
    if (out_error) *out_error = "GGUF data offset exceeds file size";
    return false;
  }

  tensors_.reserve(descs.size());
  for (const auto& d : descs) {
    const size_t blk = BlockSize(d.type);
    const size_t tsz = TypeSizeBytes(d.type);
    if (blk == 0 || tsz == 0 || (d.cols % blk) != 0) {
      if (out_error) {
        *out_error = "Unsupported tensor type (" + std::to_string(static_cast<uint32_t>(d.type)) +
                     ") or misaligned cols for tensor: " + d.name;
      }
      return false;
    }
    const size_t row_bytes = (static_cast<size_t>(d.cols) / blk) * tsz;
    const uint64_t byte_start = data_offset_ + d.offset;
    const uint64_t byte_end = byte_start + static_cast<uint64_t>(row_bytes) * d.rows;
    if (byte_end > mmap_.size()) {
      if (out_error) *out_error = "Tensor out of file bounds: " + d.name;
      return false;
    }
    TensorView tv;
    tv.data = mmap_.data() + byte_start;
    tv.cols = d.cols;
    tv.rows = d.rows;
    tv.type = d.type;
    tv.row_bytes = row_bytes;
    tensors_.emplace(d.name, tv);
  }
  return true;
}

bool GgufFile::HasKey(const std::string& key) const {
  return kv_.find(key) != kv_.end();
}

std::string GgufFile::GetString(const std::string& key, const std::string& def) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.type != GgufValueType::STRING) return def;
  return std::string(it->second.str);
}

uint64_t GgufFile::GetUInt(const std::string& key, uint64_t def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  return it->second.u64;
}

int64_t GgufFile::GetInt(const std::string& key, int64_t def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  return it->second.i64;
}

float GgufFile::GetFloat(const std::string& key, float def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  if (it->second.type == GgufValueType::FLOAT32 || it->second.type == GgufValueType::FLOAT64) {
    return static_cast<float>(it->second.f64);
  }
  return static_cast<float>(it->second.i64);
}

bool GgufFile::GetBool(const std::string& key, bool def) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.type != GgufValueType::BOOL) return def;
  return it->second.b;
}

bool GgufFile::GetStringArray(const std::string& key, std::vector<std::string_view>& out) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.type != GgufValueType::ARRAY ||
      it->second.array_elem_type != GgufValueType::STRING) {
    return false;
  }
  out.clear();
  out.reserve(static_cast<size_t>(it->second.array_len));
  const uint8_t* base = it->second.array_data;
  const size_t max_bytes = static_cast<size_t>((mmap_.data() + mmap_.size()) - base);
  Cursor cur(base, max_bytes);
  for (uint64_t i = 0; i < it->second.array_len; ++i) {
    std::string_view sv;
    if (!cur.ReadStringView(sv)) return false;
    out.push_back(sv);
  }
  return true;
}

bool GgufFile::GetInt32Array(const std::string& key, std::vector<int32_t>& out) const {
  auto it = kv_.find(key);
  if (it == kv_.end() || it->second.type != GgufValueType::ARRAY ||
      it->second.array_elem_type != GgufValueType::INT32) {
    return false;
  }
  out.resize(static_cast<size_t>(it->second.array_len));
  if (!out.empty()) {
    std::memcpy(out.data(), it->second.array_data, out.size() * sizeof(int32_t));
  }
  return true;
}

const TensorView* GgufFile::FindTensor(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

}  // namespace hymt
