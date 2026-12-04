#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace hymt {

// Cross-platform read-only memory-mapped file (Win32 MapViewOfFile / POSIX mmap)
class MmapFile {
 public:
  MmapFile() = default;
  ~MmapFile();

  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;

  bool Open(const std::string& path, std::string* out_error = nullptr);
  void Close();

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  bool is_open() const { return data_ != nullptr; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace hymt
