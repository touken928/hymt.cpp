cmake_minimum_required(VERSION 3.16)
project(hymt_cpu LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HYMT_STATIC_CRT "Statically link MSVC runtime library (/MT)" ON)
option(HYMT_BUILD_APPS "Build hymt_cli and hymt_server executables" ON)
option(HYMT_BUILD_SHARED "Build hymt as a shared C ABI library" OFF)
option(HYMT_BUILD_TESTS "Build regression test suite" OFF)

if(HYMT_BUILD_SHARED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
if(MSVC AND HYMT_STATIC_CRT)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if(NOT MSVC)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()

# Shared compiler flags (native C++ disables exceptions/RTTI; C99 uses strict warnings)
add_library(hymt_options INTERFACE)
if(MSVC)
  set(HYMT_NO_EXCEPTIONS_FLAGS /GR- /EHs-c- /D_HAS_EXCEPTIONS=0)
  target_compile_options(hymt_options INTERFACE /W3 /utf-8)
else()
  set(HYMT_NO_EXCEPTIONS_FLAGS -fno-exceptions -fno-rtti)
  target_compile_options(hymt_options INTERFACE
    $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Werror -pedantic>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  )
endif()
target_compile_options(hymt_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${HYMT_NO_EXCEPTIONS_FLAGS}>)
if(WIN32)
  target_compile_definitions(hymt_options INTERFACE NOMINMAX _CRT_SECURE_NO_WARNINGS)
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
target_compile_options(hwy PRIVATE ${HYMT_NO_EXCEPTIONS_FLAGS})
target_compile_options(hwy_thread_pool PRIVATE ${HYMT_NO_EXCEPTIONS_FLAGS})
if(MINGW)
  if(HWY_HAVE_WIN32_SYNCHRONIZATION_LIB)
    target_link_libraries(hwy_thread_pool PUBLIC synchronization)
  else()
    target_link_libraries(hwy_thread_pool PUBLIC api-ms-win-core-synch-l1-2-0)
  endif()
endif()

# Internal inference engine (decoupled from public headers)
add_library(hymt_internal STATIC
  src/gguf/mmap_file.cpp
  src/gguf/gguf_parser.cpp
  src/tokenizer/bpe_tokenizer.cpp
  src/tokenizer/chat_template.cpp
  src/tokenizer/template_expr.cpp
  src/kernels/dispatch.cpp
  src/kernels/elementwise.cpp
  src/kernels/quantize.cpp
  src/kernels/matmul_q2_0c.cpp
  src/kernels/matmul_q4k.cpp
  src/kernels/matmul_q6k.cpp
  src/kernels/matmul_q8_0.cpp
  src/model/weights.cpp
  src/model/kv_cache.cpp
  src/model/forward.cpp
  src/model/lm_head.cpp
  src/model/sampler.cpp
  src/engine/engine.cpp
  src/engine/request.cpp
  src/engine/translation.cpp
)
target_include_directories(hymt_internal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(hymt_internal PUBLIC hwy hwy_thread_pool PRIVATE hymt_options)

# Public C99 ABI library (sole binary boundary; C++17 hymt.hpp is header-only over hymt.h)
set(HYMT_LIB_TYPE STATIC)
if(HYMT_BUILD_SHARED)
  set(HYMT_LIB_TYPE SHARED)
endif()

add_library(hymt ${HYMT_LIB_TYPE} src/hymt.cpp)
add_library(hymt::hymt ALIAS hymt)
target_include_directories(hymt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hymt PRIVATE hymt_internal hymt_options)

if(HYMT_BUILD_SHARED)
  target_compile_definitions(hymt PRIVATE HYMT_C_EXPORTS INTERFACE HYMT_C_SHARED)
  if(WIN32)
    # Keep DLL name consistent (`hymt.dll`) across MSVC and MinGW/Zig.
    set_target_properties(hymt PROPERTIES PREFIX "")
    if(MINGW)
      target_link_options(hymt PRIVATE "-Wl,--output-def,${CMAKE_CURRENT_BINARY_DIR}/hymt.def")
    endif()
  elseif(APPLE)
    set_target_properties(hymt PROPERTIES INSTALL_NAME_DIR "@rpath")
  elseif(UNIX)
    target_link_options(hymt PRIVATE "-Wl,--exclude-libs,ALL")
  endif()
endif()

install(TARGETS hymt
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
)
install(FILES include/hymt/hymt.h include/hymt/hymt.hpp
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/hymt"
  COMPONENT development
)

# Applications: C99 CLI (dogfoods hymt.h) and C++17 HTTP server (dogfoods hymt.hpp)
if(HYMT_BUILD_APPS)
  add_executable(hymt_cli apps/hymt_cli.c)
  target_link_libraries(hymt_cli PRIVATE hymt hymt_options)

  add_executable(hymt_server apps/hymt_server.cpp)
  target_link_libraries(hymt_server PRIVATE hymt hymt_options Threads::Threads)
  if(WIN32)
    target_link_libraries(hymt_server PRIVATE ws2_32)
  endif()
endif()

# Regression test suite (doctest): internal unit tests + strict public ABI tests
if(HYMT_BUILD_TESTS)
  enable_testing()

  add_library(hymt_test_main OBJECT tests/main.cpp)
  target_include_directories(hymt_test_main PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(hymt_test_main PUBLIC DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS)
  target_link_libraries(hymt_test_main PRIVATE hymt_options)

  add_executable(hymt_unit_tests
    tests/q2.cpp
    tests/q4.cpp
    tests/q6.cpp
    tests/q8.cpp
    tests/decode.cpp
    tests/lm_head.cpp
    tests/forward.cpp
    tests/attention.cpp
    tests/tokenizer.cpp
    tests/engine.cpp
  )
  target_link_libraries(hymt_unit_tests PRIVATE hymt_test_main hymt_internal hymt_options)
  add_test(NAME unit COMMAND hymt_unit_tests)

  add_executable(hymt_api_tests
    tests/c_api.cpp
    tests/cpp_api.cpp
  )
  target_link_libraries(hymt_api_tests PRIVATE hymt_test_main hymt hymt_options)
  add_test(NAME api COMMAND hymt_api_tests)
endif()
