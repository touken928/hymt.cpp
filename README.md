<div align="center">

# hymt.cpp

[![Release](https://img.shields.io/github/v/release/touken928/hymt.cpp)](https://github.com/touken928/hymt.cpp/releases)
[![PyPI](https://img.shields.io/pypi/v/hymt-cpp)](https://pypi.org/project/hymt-cpp/)
[![Docker](https://img.shields.io/badge/ghcr.io-hymt.cpp-2496ED?logo=docker&logoColor=white)](https://github.com/touken928/hymt.cpp/pkgs/container/hymt.cpp)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#build)

</div>

A lightweight C++17 CPU inference engine for Tencent **HY-MT** translation models (`Hy-MT3-1.8B` / `Hy-MT3-7B`). [Google Highway](https://github.com/google/highway) is its only native dependency.

## Features

- **GGUF v2/v3** — Read-only memory mapping on Windows and POSIX.
- **Tokenizer** — Regex-free Unicode scanning, byte-level BPE and cached GGUF chat templates.
- **Continuous batching** — Chunked prefill, dynamic Q8_0 KV caches and prompt prefix reuse.
- **Portable SIMD** — `Q2_0C`, `Q4_K`, `Q6_K`, `Q8_0`, `F16` and `F32` on x64 (SSE4/AVX2/AVX-512), ARM64 (NEON/SVE), and RISC-V (RVV).

  | Kernel Path | Highway Primitive (Instruction) | Highway Targets | Typical CPUs |
  | --- | --- | --- | --- |
  | **`Dot32`** | `SumOfMulQuadAccumulate` (`sdot` / `vpdpbusd`) | `NEON_BF16`, `SVE/SVE2`, `AVX3_DL`, `AVX3_ZEN4`, `AVX3_SPR` | Apple M1–M5, ARMv9 Android, AMD Zen 4/5, Intel Xeon (Ice Lake+) |
  | **`Pairwise16`** | `SatWidenMulPairwiseAdd` (`vpmaddubsw`) | `SSE4`, `AVX2`, `AVX3` | Intel Core 6th–14th Gen (AVX2), AMD Zen 1–3 |

## Architecture

Prompt → [Tokenizer](src/tokenizer/) → [Batch scheduler](src/engine/engine.cpp) → [Forward pass](src/model/forward.cpp) → [LM head](src/model/lm_head.cpp) → [Sampler](src/model/sampler.cpp)

```text
hymt.cpp/
├── include/hymt/
│   ├── hymt.h              # Public C99 binary ABI (sole exported boundary)
│   └── hymt.hpp            # Header-only C++17 RAII wrapper over hymt.h
├── src/
│   ├── hymt.cpp            # Public C99 ABI implementation
│   ├── engine/             # Model loading, batch scheduling, KV pool and filters
│   ├── gguf/               # Memory mapping and tensor views
│   ├── tokenizer/          # BPE and chat templates
│   ├── model/              # Weights, KV cache, forward pass and sampling
│   └── kernels/            # SIMD kernels and shared helpers in common/
├── apps/                   # C99 CLI, C++17 HTTP server and Web UI
├── python/                 # Pure-Python ctypes bindings and tests
├── tests/                  # doctest regression suite
└── third_party/highway/    # SIMD and thread pool
```

## Build

```bash
# From a Git checkout, fetch the pinned Highway revision
git submodule update --init --recursive

# Build the CLI and server with Clang and Ninja
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang
cmake --build build --target hymt_cli hymt_server -j

# Optional: build shared C ABI library (libhymt) and run tests
cmake -B build-shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DHYMT_BUILD_SHARED=ON -DHYMT_BUILD_TESTS=ON
cmake --build build-shared -j && ctest --test-dir build-shared --output-on-failure
```

## Usage

Run `--help` on either binary for full command-line options (model path, threads, context length, sampling parameters, host/port, etc.):

```bash
# CLI translation
./build/hymt_cli -m models/Hy-MT3-1.8B-2bit.gguf -t "Hello world!" -l Chinese
./build/hymt_cli --help

# HTTP server (built-in streaming Web UI at http://127.0.0.1:8080/ + REST/SSE/OpenAI-compatible API)
./build/hymt_server -m models/Hy-MT3-1.8B-2bit.gguf --host 127.0.0.1 --port 8080
./build/hymt_server --help
```

`hymt_server` exposes `GET /` (streaming Web UI), `GET /health`, `GET /v1/models`, `POST /v1/translate`, and `POST /v1/chat/completions`.

## Docker

Multi-arch (`linux/amd64` and `linux/arm64`) images come bundled with `Hy-MT3-1.8B-2bit.gguf` and start `hymt_server` on port `8080`:

```bash
docker run -d --name hymt -p 8080:8080 ghcr.io/touken928/hymt.cpp:latest
```

Then open `http://localhost:8080/` for the Web UI or call `/v1/translate` and `/v1/chat/completions`. You can also build locally with `docker build -t hymt-server .` or override server flags (e.g. `-j 8` or mounting another GGUF model).

## C++ API Example

`include/hymt/hymt.h` defines the C99 binary ABI (`libhymt.so` / `libhymt.dylib` / `hymt.dll`) with opaque `hymt_status_t*` errors, `struct_size`-versioned structs, and lock-free `hymt_cancel_token_t`. `include/hymt/hymt.hpp` is a header-only C++17 RAII wrapper over `hymt.h` (compatible with `-fno-exceptions -fno-rtti`). Stream callbacks run on the caller thread and must not throw; return `false` to cancel.

```cpp
#include "hymt/hymt.hpp"
#include <iostream>

int main() {
  auto engine = hymt::Engine::Load("models/Hy-MT3-1.8B-2bit.gguf");
  if (!engine) {
    std::cerr << engine.message() << "\n";
    return 1;
  }

  auto res = engine->Translate("Hello world!", "Chinese");
  if (!res) {
    std::cerr << res.message() << "\n";
    return 1;
  }
  std::cout << res->text << "\n";
}
```

## Python

Callback exceptions cancel the request and propagate to Python.

Prebuilt universal `py3` wheels (Python 3.9+, pure `ctypes` over `libhymt`, zero runtime dependencies) are available for Linux (`x86_64` / `aarch64`), Windows (`AMD64` / `ARM64`), and macOS (`arm64`):

```bash
pip install hymt-cpp
```

```python
import hymt

engine = hymt.Engine.load("models/Hy-MT3-1.8B-2bit.gguf")

# Thread-safe & automatically continuous-batched across threads (releases GIL)
print(engine.translate("Hello world!", target_lang="Chinese"))

# Streaming + performance stats
out, stats = engine.translate(
    "Hello world!",
    target_lang="Chinese",
    stream_cb=lambda piece: (print(piece, end="", flush=True), True)[1],
    return_stats=True,
)
print(f"\n{stats.prefill_tok_per_sec:.1f} / {stats.decode_tok_per_sec:.1f} tok/s")
```

## Benchmarks

On Windows and macOS, we translate the [Gettysburg Address](tests/gettysburg.txt) from English to Chinese and report the median speed across five runs. If either new median differs by more than ±3%, we update both speeds.

**macOS · MacBook Air M5 (24 GB) · 8T**

| Model | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| [`Hy-MT3-1.8B-2bit`](https://huggingface.co/AngelSlim/Hy-MT3-1.8B-2bit-GGUF) | **559.5** | **193.9** |

**Win/WSL · Ryzen 7 PRO 5755G · 12T**

| Model | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| [`Hy-MT3-1.8B-2bit`](https://huggingface.co/AngelSlim/Hy-MT3-1.8B-2bit-GGUF) | **447.5** | **79.1** |
| [`Hy-MT3-1.8B-Q4_K_M`](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) | **259.7** | **30.6** |
| [`Hy-MT3-7B-Q4_K_M`](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) | **67.2** | **7.9** |

## License

Licensed under the [Apache License 2.0](LICENSE).
