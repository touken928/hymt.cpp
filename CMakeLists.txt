cmake_minimum_required(VERSION 3.16)
project(hymt_cpu LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HYMT_STATIC_CRT "Statically link MSVC runtime library (/MT)" ON)
option(HYMT_BUILD_APPS "Build hymt_cli and hymt_server executables" ON)
option(HYMT_BUILD_SHARED "Build shared C ABI library (libhymt)" OFF)
option(HYMT_BUILD_PYTHON "Build Python bindings via nanobind" OFF)

if(HYMT_BUILD_PYTHON OR HYMT_BUILD_SHARED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(MSVC AND HYMT_STATIC_CRT)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Native targets only. Python callbacks translate exceptions inside the binding.
add_library(hymt_options INTERFACE)
if(MSVC)
  set(HYMT_NATIVE_FLAGS /GR- /EHs-c- /D_HAS_EXCEPTIONS=0)
  target_compile_options(hymt_options INTERFACE /W3 /utf-8)
else()
  set(HYMT_NATIVE_FLAGS -fno-exceptions -fno-rtti)
  target_compile_options(hymt_options INTERFACE -Wall -Wextra -Wno-unused-parameter)
endif()
target_compile_options(hymt_options INTERFACE ${HYMT_NATIVE_FLAGS})
if(WIN32)
  target_compile_definitions(hymt_options INTERFACE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

# Hide internal C++ / Highway symbols so shared C ABI exports only hymt_*.
if(HYMT_BUILD_SHARED AND NOT MSVC)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()

# Third-party: Google Highway (core + minimal thread_pool/topology)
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
target_compile_options(hwy PRIVATE ${HYMT_NATIVE_FLAGS})
target_compile_options(hwy_thread_pool PRIVATE ${HYMT_NATIVE_FLAGS})
if(MINGW)
  if(HWY_HAVE_WIN32_SYNCHRONIZATION_LIB)
    target_link_libraries(hwy_thread_pool PUBLIC synchronization)
  else()
    target_link_libraries(hwy_thread_pool PUBLIC api-ms-win-core-synch-l1-2-0)
  endif()
endif()

# Internal inference libraries (layered acyclic DAG, decoupled from public headers)
add_library(hymt_gguf STATIC
  src/gguf/mmap_file.cpp
  src/gguf/gguf_parser.cpp
)
target_include_directories(hymt_gguf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hymt_gguf PRIVATE hymt_options)

add_library(hymt_tokenizer STATIC
  src/tokenizer/bpe_tokenizer.cpp
  src/tokenizer/chat_template.cpp
  src/tokenizer/template_expr.cpp
)
target_link_libraries(hymt_tokenizer PUBLIC hymt_gguf PRIVATE hymt_options)

add_library(hymt_kernels STATIC
  src/kernels/dispatch.cpp
  src/kernels/elementwise.cpp
  src/kernels/quantize.cpp
  src/kernels/matmul_q2_0c.cpp
  src/kernels/matmul_q4k.cpp
  src/kernels/matmul_q6k.cpp
  src/kernels/matmul_q8_0.cpp
)
target_include_directories(hymt_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hymt_kernels PUBLIC hwy PRIVATE hymt_options)

add_library(hymt_model STATIC
  src/model/weights.cpp
  src/model/kv_cache.cpp
  src/model/forward.cpp
  src/model/lm_head.cpp
  src/model/sampler.cpp
)
target_include_directories(hymt_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hymt_model
  PUBLIC  hymt_gguf hymt_kernels hwy_thread_pool
  PRIVATE hymt_options
)

add_library(hymt_engine_internal STATIC
  src/engine/engine.cpp
  src/engine/request.cpp
  src/engine/translation.cpp
)
target_include_directories(hymt_engine_internal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hymt_engine_internal PRIVATE hymt_options hymt_model hymt_tokenizer)

# Public C ABI static library (sole binary boundary; C++ headers wrap hymt/hymt.h)
add_library(hymt_core STATIC
  src/c_api.cpp
)
target_include_directories(hymt_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hymt_core PRIVATE hymt_options hymt_engine_internal)

# Optional shared C ABI library (libhymt.so / libhymt.dylib / hymt.dll)
if(HYMT_BUILD_SHARED)
  add_library(hymt SHARED
    src/c_api.cpp
  )
  target_include_directories(hymt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(hymt
    PRIVATE HYMT_C_EXPORTS
    INTERFACE HYMT_C_SHARED
  )
  target_link_libraries(hymt PRIVATE hymt_options hymt_engine_internal)
  set_target_properties(hymt PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
  if(APPLE)
    set_target_properties(hymt PROPERTIES INSTALL_NAME_DIR "@rpath")
    target_link_options(hymt PRIVATE
      "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/cmake/hymt.exp"
    )
  elseif(UNIX)
    target_link_options(hymt PRIVATE
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/hymt.map"
      "-Wl,--exclude-libs,ALL"
    )
  endif()
else()
  add_library(hymt ALIAS hymt_core)
endif()

# CLI & HTTP server executables
if(HYMT_BUILD_APPS)
  add_executable(hymt_cli apps/hymt_cli.cpp)
  target_link_libraries(hymt_cli PRIVATE hymt_core hymt_options)

  add_executable(hymt_server apps/hymt_server.cpp)
  target_link_libraries(hymt_server PRIVATE hymt_core hymt_options Threads::Threads)
  if(WIN32)
    target_link_libraries(hymt_server PRIVATE ws2_32)
  endif()
endif()

# Python bindings (nanobind, cp312+ Stable ABI)
if(HYMT_BUILD_PYTHON)
  find_package(Python 3.12 REQUIRED
    COMPONENTS Interpreter Development.Module
    OPTIONAL_COMPONENTS Development.SABIModule
  )
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
  )
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_hymt STABLE_ABI NB_STATIC python/bindings.cpp)
  target_link_libraries(_hymt PRIVATE hymt_core)
  install(TARGETS _hymt LIBRARY DESTINATION hymt)
endif()

option(HYMT_BUILD_TESTS "Build kernel regression tests" OFF)
if(HYMT_BUILD_TESTS)
  enable_testing()
  foreach(kernel IN ITEMS q2 q4 q6 q8 decode)
    add_executable(hymt_test_${kernel} tests/${kernel}.cpp)
    target_link_libraries(hymt_test_${kernel} PRIVATE hymt_kernels hymt_options)
    add_test(NAME ${kernel} COMMAND hymt_test_${kernel})
  endforeach()

  foreach(test IN ITEMS lm_head forward attention)
    add_executable(hymt_test_${test} tests/${test}.cpp)
    target_link_libraries(hymt_test_${test} PRIVATE hymt_model hymt_options)
    add_test(NAME ${test} COMMAND hymt_test_${test})
  endforeach()

  add_executable(hymt_test_tokenizer tests/tokenizer.cpp)
  target_link_libraries(hymt_test_tokenizer PRIVATE hymt_tokenizer hymt_options)
  add_test(NAME tokenizer COMMAND hymt_test_tokenizer)

  add_executable(hymt_test_engine tests/engine.cpp)
  target_link_libraries(hymt_test_engine PRIVATE hymt_engine_internal hymt_model hymt_tokenizer hymt_options)
  add_test(NAME engine COMMAND hymt_test_engine)

  # Strict C99 ABI test compiled with a C compiler against the public C ABI target.
  add_executable(hymt_test_c_api tests/c_api.c)
  target_link_libraries(hymt_test_c_api PRIVATE hymt)
  set_target_properties(hymt_test_c_api PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  if(NOT MSVC)
    target_compile_options(hymt_test_c_api PRIVATE -Wall -Wextra -Werror -pedantic)
  endif()
  add_test(NAME c_api COMMAND hymt_test_c_api)

  # Header-only C++17 wrapper test compiled under -fno-exceptions -fno-rtti.
  add_executable(hymt_test_cpp_api tests/cpp_api.cpp)
  target_link_libraries(hymt_test_cpp_api PRIVATE hymt hymt_options)
  add_test(NAME cpp_api COMMAND hymt_test_cpp_api)
endif()
