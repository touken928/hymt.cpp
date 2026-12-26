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
if(MSVC)
  if(HYMT_STATIC_CRT)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif()
  set(HYMT_CXX_FLAGS /GR- /EHs-c- /D_HAS_EXCEPTIONS=0)
else()
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  set(HYMT_CXX_FLAGS -fno-exceptions -fno-rtti)
endif()

find_package(Threads REQUIRED)
set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "" FORCE)
foreach(feature CONTRIB EXAMPLES TESTS INSTALL)
  set(HWY_ENABLE_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(third_party/highway EXCLUDE_FROM_ALL)
target_compile_options(hwy PRIVATE ${HYMT_CXX_FLAGS})

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${HYMT_CXX_FLAGS}>")
if(MSVC)
  add_compile_options(/W3 /utf-8)
else()
  add_compile_options(-Wall -Wextra "$<$<COMPILE_LANGUAGE:C>:-Werror;-pedantic>"
                      $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>)
endif()
if(WIN32)
  add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

# Compile the engine once for the public library and internal tests.
add_library(hymt_internal OBJECT
  third_party/highway/hwy/contrib/thread_pool/thread_pool.cc
  third_party/highway/hwy/contrib/thread_pool/topology.cc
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
  src/engine/scheduler.cpp
  src/engine/request.cpp
  src/engine/translation.cpp
)
target_include_directories(hymt_internal PUBLIC src)
target_link_libraries(hymt_internal PUBLIC hwy Threads::Threads)
if(MINGW)
  if(HWY_HAVE_WIN32_SYNCHRONIZATION_LIB)
    target_link_libraries(hymt_internal PUBLIC synchronization)
  else()
    target_link_libraries(hymt_internal PUBLIC api-ms-win-core-synch-l1-2-0)
  endif()
endif()

# Public C99 ABI library
set(BUILD_SHARED_LIBS ${HYMT_BUILD_SHARED})
add_library(hymt src/hymt.cpp)
add_library(hymt::hymt ALIAS hymt)
set(HYMT_VERSION "dev" CACHE STRING "Runtime library version")
if("$ENV{GITHUB_REF}" MATCHES "^refs/tags/v(.+)$")
  set(HYMT_VERSION "${CMAKE_MATCH_1}")
endif()
target_compile_definitions(hymt PRIVATE HYMT_VERSION="${HYMT_VERSION}")
target_include_directories(hymt PUBLIC include)
target_link_libraries(hymt PRIVATE hymt_internal)

if(HYMT_BUILD_SHARED)
  target_compile_definitions(hymt PRIVATE HYMT_C_EXPORTS INTERFACE HYMT_C_SHARED)
  if(WIN32)
    # Use the same DLL and import library names for MSVC and MinGW/Zig.
    set_target_properties(hymt PROPERTIES PREFIX "" IMPORT_PREFIX "" IMPORT_SUFFIX ".lib")
  elseif(APPLE)
    set_target_properties(hymt PROPERTIES INSTALL_NAME_DIR "@rpath")
  elseif(UNIX)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/hymt.map"
      CONTENT "{ global: hymt_*; local: *; };\n")
    target_link_options(hymt PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/hymt.map")
  endif()
else()
  # Installed static archives must also contain Highway's compiled objects.
  target_sources(hymt PRIVATE $<TARGET_OBJECTS:hwy>)
endif()

install(TARGETS hymt
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime
  RUNTIME DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT runtime
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
)
install(FILES include/hymt.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT development)

# Both applications use the C ABI.
if(HYMT_BUILD_APPS)
  add_executable(hymt_cli apps/cli.c)
  target_link_libraries(hymt_cli PRIVATE hymt)

  # Embed the UI in the executable. Split at the script for MSVC's literal size limit.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS apps/server/index.html)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/apps/server/index.html" web_ui)
  string(REPLACE "<script>" ")HTML\"\nR\"HTML(<script>" web_ui "${web_ui}")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/web_ui.h"
       CONTENT "constexpr char kWebUiHtml[] = R\"HTML(${web_ui})HTML\";\n")
  add_executable(hymt_server apps/server/main.cpp)
  target_include_directories(hymt_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(hymt_server PRIVATE hymt Threads::Threads)
  if(WIN32)
    target_compile_definitions(hymt_server PRIVATE _WIN32_WINNT=0x0a00)
    target_link_libraries(hymt_server PRIVATE ws2_32 shell32)
  endif()
endif()

# Regression test suite (doctest): internal unit tests + strict public ABI tests
if(HYMT_BUILD_TESTS)
  enable_testing()

  if(HYMT_BUILD_APPS)
    function(hymt_app_test name pattern)
      add_test(NAME ${name} COMMAND ${ARGN})
      set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pattern}")
    endfunction()
    hymt_app_test(cli_help "--text" hymt_cli --help)
    set_tests_properties(cli_help PROPERTIES FAIL_REGULAR_EXPRESSION "--prompt")
    hymt_app_test(cli_missing_text "Usage: hymt_cli" hymt_cli -m missing.gguf)
    hymt_app_test(cli_reject_prompt "Unknown option.*--prompt" hymt_cli --prompt hello)
    hymt_app_test(cli_invalid_number "invalid value for --threads" hymt_cli -m missing.gguf -t hello --threads 2x)
    hymt_app_test(server_help "--port" hymt_server --help)
    hymt_app_test(server_invalid_number "invalid value for --threads" hymt_server -m missing.gguf --threads 2x)
    hymt_app_test(server_invalid_port "invalid value for --port" hymt_server -m missing.gguf --port 65536)
  endif()

  add_library(hymt_test_main OBJECT tests/main.cpp)
  target_compile_definitions(hymt_test_main PUBLIC DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS)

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
  target_link_libraries(hymt_unit_tests PRIVATE hymt_test_main hymt_internal)
  add_test(NAME unit COMMAND hymt_unit_tests)

  add_executable(hymt_api_tests tests/c_api.cpp)
  target_link_libraries(hymt_api_tests PRIVATE hymt_test_main hymt)
  add_test(NAME api COMMAND hymt_api_tests)
endif()
