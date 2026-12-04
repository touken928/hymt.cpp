#include "gguf/mmap_file.h"

#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hymt {

MmapFile::~MmapFile() { Close(); }

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_)
#ifdef _WIN32
      ,
      file_handle_(other.file_handle_),
      map_handle_(other.map_handle_)
#else
      ,
      fd_(other.fd_)
#endif
{
  other.data_ = nullptr;
  other.size_ = 0;
#ifdef _WIN32
  other.file_handle_ = nullptr;
  other.map_handle_ = nullptr;
#else
  other.fd_ = -1;
#endif
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this != &other) {
    Close();
    data_ = other.data_;
    size_ = other.size_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    map_handle_ = other.map_handle_;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

bool MmapFile::Open(const std::string& path, std::string* out_error) {
  Close();
#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) {
    if (out_error) *out_error = "Failed to convert path to UTF-16: " + path;
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);

  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    if (out_error) *out_error = "Failed to open file: " + path;
    return false;
  }

  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart <= 0) {
    CloseHandle(fh);
    if (out_error) *out_error = "Failed to get file size or empty file: " + path;
    return false;
  }

  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mh == nullptr) {
    CloseHandle(fh);
    if (out_error) *out_error = "CreateFileMappingW failed for: " + path;
    return false;
  }

  void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    CloseHandle(mh);
    CloseHandle(fh);
    if (out_error) *out_error = "MapViewOfFile failed for: " + path;
    return false;
  }

  file_handle_ = fh;
  map_handle_ = mh;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(fsize.QuadPart);
  return true;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (out_error) *out_error = "Failed to open file: " + path + " (" + std::strerror(errno) + ")";
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    if (out_error) *out_error = "Failed to stat file or empty file: " + path;
    return false;
  }
  void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (view == MAP_FAILED) {
    ::close(fd);
    if (out_error) *out_error = "mmap failed for: " + path + " (" + std::strerror(errno) + ")";
    return false;
  }
  ::madvise(view, static_cast<size_t>(st.st_size), MADV_WILLNEED);
  fd_ = fd;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(st.st_size);
  return true;
#endif
}

void MmapFile::Close() {
#ifdef _WIN32
  if (data_ != nullptr) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ != nullptr) {
    ::munmap(const_cast<uint8_t*>(data_), size_);
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

}  // namespace hymt
