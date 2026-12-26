#include "gguf/gguf_parser.h"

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

GgufFile::~GgufFile() { Unmap(); }

bool GgufFile::Map(const std::string& path, std::string& error) {
#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) {
    error = "Failed to convert path to UTF-16: " + path;
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);

  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    error = "Failed to open file: " + path;
    return false;
  }

  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart <= 0) {
    CloseHandle(fh);
    error = "Failed to get file size or empty file: " + path;
    return false;
  }

  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(fh);
  if (mh == nullptr) {
    error = "CreateFileMappingW failed for: " + path;
    return false;
  }

  void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(mh);
  if (view == nullptr) {
    error = "MapViewOfFile failed for: " + path;
    return false;
  }

  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(fsize.QuadPart);
  return true;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    error = "Failed to open file: " + path + " (" + std::strerror(errno) + ")";
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    error = "Failed to stat file or empty file: " + path;
    return false;
  }
  void* view = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  const int map_error = errno;
  ::close(fd);
  if (view == MAP_FAILED) {
    error = "mmap failed for: " + path + " (" + std::strerror(map_error) + ")";
    return false;
  }
  ::madvise(view, static_cast<size_t>(st.st_size), MADV_WILLNEED);
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(st.st_size);
  return true;
#endif
}

void GgufFile::Unmap() {
  if (!data_) return;
#ifdef _WIN32
  UnmapViewOfFile(data_);
#else
  ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
  data_ = nullptr;
  size_ = 0;
}

}  // namespace hymt
