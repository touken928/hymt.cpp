cmake_minimum_required(VERSION 3.16)
if(POLICY CMP0091)
  cmake_policy(SET CMP0091 NEW)
endif()
project(hymt_cpu VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Statically link MSVC CRT (/MT) so hymt_cli.exe runs standalone without vcruntime/msvcp DLLs
option(HYMT_STATIC_CRT "Statically link MSVC runtime library (/MT)" ON)
if(HYMT_STATIC_CRT AND (MSVC OR (WIN32 AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")))
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Configure Google Highway (only third-party dependency; compile only thread_pool/topology from contrib to skip 60+ unused vqsort TUs)
if(WIN32)
  # Windows always provides lock-free atomics (no libatomic); bypass Highway's C++11 <atomic> probe
  # which fails under Clang 20+ with MSVC 2022 STL (requires C++14+).
  set(ATOMICS_LOCK_FREE_INSTRUCTIONS 1 CACHE INTERNAL "Windows provides lock-free atomics")
endif()
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/highway EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_library(hwy_thread_pool STATIC
  third_party/highway/hwy/contrib/thread_pool/thread_pool.cc
  third_party/highway/hwy/contrib/thread_pool/topology.cc
)
target_link_libraries(hwy_thread_pool PUBLIC hwy Threads::Threads)
if(WIN32 AND NOT MSVC AND NOT CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
  target_link_libraries(hwy_thread_pool PUBLIC synchronization)
endif()

# Core library
add_library(hymt_core STATIC
  # Layer 1: GGUF loader & mmap
  src/gguf/mmap_file.cpp
  src/gguf/gguf_parser.cpp

  # Layer 2: BPE tokenizer
  src/tokenizer/bpe_tokenizer.cpp

  # Layer 5: Highway SIMD kernels (isolated compilation units)
  src/kernels/elementwise.cpp
  src/kernels/quantize.cpp
  src/kernels/matmul_q2_0c.cpp
  src/kernels/matmul_q4k.cpp
  src/kernels/matmul_q6k.cpp
  src/kernels/matmul_q8_0.cpp

  # Layer 3 & 4: Model runtime, KV cache, forward pass, sampler
  src/model/weights.cpp
  src/model/kv_cache.cpp
  src/model/forward.cpp
  src/model/sampler.cpp

  # Facade
  src/engine.cpp
)

target_include_directories(hymt_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(hymt_core
  PRIVATE
    hwy
    hwy_thread_pool
)

if(MSVC)
  target_compile_options(hymt_core PRIVATE /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
else()
  target_compile_options(hymt_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
  if(WIN32)
    target_compile_definitions(hymt_core PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
endif()

# CLI application
add_executable(hymt_cli apps/hymt_cli.cpp)
target_link_libraries(hymt_cli PRIVATE hymt_core)
if(MSVC)
  target_compile_options(hymt_cli PRIVATE /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
else()
  target_compile_options(hymt_cli PRIVATE -O3 -Wall -Wextra)
  if(WIN32)
    target_compile_definitions(hymt_cli PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
endif()

# HTTP/1.1 + JSON + SSE inference server (zero extra third-party dependencies)
add_executable(hymt_server apps/hymt_server.cpp)
target_link_libraries(hymt_server PRIVATE hymt_core Threads::Threads)
if(WIN32)
  target_link_libraries(hymt_server PRIVATE ws2_32)
endif()
if(MSVC)
  target_compile_options(hymt_server PRIVATE /O2 /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
else()
  target_compile_options(hymt_server PRIVATE -O3 -Wall -Wextra)
  if(WIN32)
    target_compile_definitions(hymt_server PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
endif()
