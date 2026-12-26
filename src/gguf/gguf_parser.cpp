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

size_t FixedValueSize(GgufValueType type) {
  switch (type) {
    case GgufValueType::UINT8:
    case GgufValueType::INT8:
    case GgufValueType::BOOL: return 1;
    case GgufValueType::UINT16:
    case GgufValueType::INT16: return 2;
    case GgufValueType::UINT32:
    case GgufValueType::INT32:
    case GgufValueType::FLOAT32: return 4;
    case GgufValueType::UINT64:
    case GgufValueType::INT64:
    case GgufValueType::FLOAT64: return 8;
    default: return 0;
  }
}

bool SkipArrayPayload(Cursor& cur, GgufValueType type, uint64_t count) {
  if (const size_t width = FixedValueSize(type)) {
    return count <= cur.remaining() / width && cur.Skip(static_cast<size_t>(count) * width);
  }
  if (type != GgufValueType::STRING && type != GgufValueType::ARRAY) return false;
  for (uint64_t i = 0; i < count; ++i) {
    if (type == GgufValueType::STRING) {
      std::string_view ignored;
      if (!cur.ReadStringView(ignored)) return false;
    } else {
      uint32_t nested;
      uint64_t len;
      if (!cur.Read(nested) || !cur.Read(len) ||
          !SkipArrayPayload(cur, static_cast<GgufValueType>(nested), len)) return false;
    }
  }
  return true;
}

bool ReadValue(Cursor& cur, GgufValueType type, GgufValue& out) {
  out.type = type;
  auto integer = [&](auto value) {
    if (!cur.Read(value)) return false;
    out.u64 = static_cast<uint64_t>(value);
    out.i64 = static_cast<int64_t>(value);
    return true;
  };
  switch (type) {
    case GgufValueType::UINT8: return integer(uint8_t{});
    case GgufValueType::INT8: return integer(int8_t{});
    case GgufValueType::UINT16: return integer(uint16_t{});
    case GgufValueType::INT16: return integer(int16_t{});
    case GgufValueType::UINT32: return integer(uint32_t{});
    case GgufValueType::INT32: return integer(int32_t{});
    case GgufValueType::UINT64: return integer(uint64_t{});
    case GgufValueType::INT64: return integer(int64_t{});
    case GgufValueType::FLOAT32: {
      float value;
      if (!cur.Read(value)) return false;
      out.f64 = value;
      return true;
    }
    case GgufValueType::FLOAT64: return cur.Read(out.f64);
    case GgufValueType::BOOL: return cur.Skip(1);
    case GgufValueType::STRING:
      return cur.ReadStringView(out.str);
    case GgufValueType::ARRAY: {
      uint32_t et = 0;
      uint64_t len = 0;
      if (!cur.Read(et) || !cur.Read(len)) return false;
      out.array_elem_type = static_cast<GgufValueType>(et);
      out.array_len = len;
      out.array_data = cur.ptr();
      return SkipArrayPayload(cur, out.array_elem_type, len);
    }
    default:
      return false;
  }
}

}  // namespace

LoadError GgufFile::Load(const std::string& path, std::string& error) {
  kv_.clear();
  tensors_.clear();
  Unmap();
  if (!Map(path, error)) return LoadError::Io;

  Cursor cur(data_, size_);
  char magic[4] = {};
  if (!cur.Read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
    error = "Invalid GGUF magic header";
    return LoadError::CorruptModel;
  }

  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!cur.Read(version) || !cur.Read(n_tensors) || !cur.Read(n_kv)) {
    error = "Truncated GGUF header";
    return LoadError::CorruptModel;
  }
  if (version < 2 || version > 3) {
    error = "Unsupported GGUF version: " + std::to_string(version);
    return LoadError::Unsupported;
  }

  // A metadata entry needs at least a length, type and one value byte.
  if (n_kv > cur.remaining() / 13) {
    error = "Invalid GGUF metadata count";
    return LoadError::CorruptModel;
  }
  kv_.reserve(static_cast<size_t>(n_kv));
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string_view key;
    uint32_t vtype = 0;
    if (!cur.ReadStringView(key) || !cur.Read(vtype)) {
      error = "Truncated GGUF metadata key/type";
      return LoadError::CorruptModel;
    }
    GgufValue val;
    if (!ReadValue(cur, static_cast<GgufValueType>(vtype), val)) {
      error = "Failed to parse GGUF metadata value for key: " + std::string(key);
      return LoadError::CorruptModel;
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
  // Even an unnamed one-dimensional tensor needs 32 descriptor bytes.
  if (n_tensors > cur.remaining() / 32) {
    error = "Invalid GGUF tensor count";
    return LoadError::CorruptModel;
  }
  descs.reserve(static_cast<size_t>(n_tensors));

  for (uint64_t i = 0; i < n_tensors; ++i) {
    std::string_view name;
    uint32_t ndims = 0;
    if (!cur.ReadStringView(name) || !cur.Read(ndims) || ndims == 0 || ndims > 4) {
      error = "Invalid tensor header in GGUF";
      return LoadError::CorruptModel;
    }
    RawTensorDesc d;
    d.name = std::string(name);
    for (uint32_t dim = 0; dim < ndims; ++dim) {
      uint64_t ne = 0;
      if (!cur.Read(ne) || !ne || ne > SIZE_MAX / d.rows) {
        error = "Invalid or truncated tensor dimensions";
        return LoadError::CorruptModel;
      }
      if (dim == 0) {
        d.cols = ne;
      } else {
        d.rows *= ne;
      }
    }
    uint32_t ttype = 0;
    if (!cur.Read(ttype) || !cur.Read(d.offset)) {
      error = "Truncated tensor type/offset";
      return LoadError::CorruptModel;
    }
    // Temporary compatibility for legacy Hy-MT2 2-bit exports using Q2_0C type ID 40.
    d.type = (ttype == 40) ? GgmlType::Q2_0C : static_cast<GgmlType>(ttype);
    descs.push_back(std::move(d));
  }

  const uint64_t alignment = GetUInt("general.alignment", 32);
  const uint64_t pos = static_cast<uint64_t>(cur.pos());
  if (!alignment || alignment > UINT64_MAX - pos) {
    error = "Invalid GGUF alignment";
    return LoadError::CorruptModel;
  }
  const uint64_t data_offset = (pos + alignment - 1) / alignment * alignment;
  if (data_offset > size_) {
    error = "GGUF data offset exceeds file size";
    return LoadError::CorruptModel;
  }

  tensors_.reserve(descs.size());
  for (const auto& d : descs) {
    const auto format = FormatOf(d.type);
    if (!format.elements) {
      error = "Unsupported tensor type (" + std::to_string(static_cast<uint32_t>(d.type)) +
              ") for tensor: " + d.name;
      return LoadError::Unsupported;
    }
    if (d.cols % format.elements) {
      error = "Misaligned columns for tensor: " + d.name;
      return LoadError::CorruptModel;
    }
    const size_t available = size_ - static_cast<size_t>(data_offset);
    if (d.offset > available || d.cols / format.elements > (available - d.offset) / format.bytes / d.rows) {
      error = "Tensor out of file bounds: " + d.name;
      return LoadError::CorruptModel;
    }
    TensorView tv;
    tv.data = data_ + data_offset + d.offset;
    tv.cols = d.cols;
    tv.rows = d.rows;
    tv.type = d.type;
    tv.row_bytes = (static_cast<size_t>(d.cols) / format.elements) * format.bytes;
    tensors_.emplace(d.name, tv);
  }
  return LoadError::None;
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

float GgufFile::GetFloat(const std::string& key, float def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  if (it->second.type == GgufValueType::FLOAT32 || it->second.type == GgufValueType::FLOAT64) {
    return static_cast<float>(it->second.f64);
  }
  return static_cast<float>(it->second.i64);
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
  const size_t max_bytes = static_cast<size_t>((data_ + size_) - base);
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
