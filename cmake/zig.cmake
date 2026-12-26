# CMake cross-compilation toolchain using `zig cc` / `zig c++` (Clang + MinGW / musl).
# Usage:
#   cmake -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/zig.cmake -DZIG_TARGET=x86_64-linux-musl
#   cmake -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/zig.cmake -DZIG_TARGET=x86_64-windows-gnu

if(NOT DEFINED ZIG_TARGET OR ZIG_TARGET STREQUAL "")
  if(DEFINED ENV{ZIG_TARGET} AND NOT "$ENV{ZIG_TARGET}" STREQUAL "")
    set(ZIG_TARGET "$ENV{ZIG_TARGET}")
  else()
    message(FATAL_ERROR "ZIG_TARGET must be set (e.g. x86_64-linux-musl, aarch64-windows-gnu)")
  endif()
endif()
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ZIG_TARGET)

find_program(ZIG_EXECUTABLE zig REQUIRED)

string(REPLACE "-" ";" _zig_parts "${ZIG_TARGET}")
list(GET _zig_parts 0 CMAKE_SYSTEM_PROCESSOR)
list(GET _zig_parts 1 _zig_os)

if(_zig_os STREQUAL "windows")
  set(CMAKE_SYSTEM_NAME Windows)
elseif(_zig_os STREQUAL "linux")
  set(CMAKE_SYSTEM_NAME Linux)
elseif(_zig_os STREQUAL "macos")
  set(CMAKE_SYSTEM_NAME Darwin)
else()
  message(FATAL_ERROR "Unsupported OS in ZIG_TARGET: ${ZIG_TARGET}")
endif()

set(CMAKE_C_COMPILER   "${ZIG_EXECUTABLE}")
set(CMAKE_C_COMPILER_ARG1 "cc -target ${ZIG_TARGET}")
set(CMAKE_CXX_COMPILER "${ZIG_EXECUTABLE}")
set(CMAKE_CXX_COMPILER_ARG1 "c++ -target ${ZIG_TARGET}")

# CMake requires CMAKE_AR / CMAKE_RANLIB to be single executables (no subcommand args).
foreach(tool ar ranlib)
  set(wrapper "${CMAKE_BINARY_DIR}/CMakeFiles/zig-${tool}")
  if(NOT EXISTS "${wrapper}")
    file(WRITE "${wrapper}" "#!/bin/sh\nexec \"${ZIG_EXECUTABLE}\" ${tool} \"$@\"\n")
    file(CHMOD "${wrapper}" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
  endif()
  string(TOUPPER "${tool}" name)
  set(CMAKE_${name} "${wrapper}" CACHE FILEPATH "" FORCE)
endforeach()

set(CMAKE_EXE_LINKER_FLAGS_INIT "-s")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-s")
