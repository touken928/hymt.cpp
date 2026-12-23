<div align="center">

# hymt.cpp

[![Release](https://img.shields.io/github/v/release/touken928/hymt.cpp)](https://github.com/touken928/hymt.cpp/releases)
[![PyPI](https://img.shields.io/pypi/v/hymt-cpp)](https://pypi.org/project/hymt-cpp/)
[![Docker](https://img.shields.io/badge/ghcr.io-hymt.cpp-2496ED?logo=docker&logoColor=white)](https://github.com/touken928/hymt.cpp/pkgs/container/hymt.cpp)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](#build)

</div>

A lightweight, pure C++17, CPU-only GGUF inference engine for Tencent Hunyuan **HY-MT** translation models (`Hy-MT3-1.8B` / `Hy-MT3-7B`, `hunyuan-dense` architecture), with [Google Highway](https://github.com/google/highway) as its sole third-party dependency. No `llama.cpp` required; portable across x64 (SSE4/AVX2/AVX-512), ARM64 (NEON/SVE), and RISC-V (RVV).

## Features

- **Single Dependency**: Only depends on `third_party/highway` for multi-target SIMD dynamic dispatch, 64-byte aligned allocation, and `hwy::ThreadPool`.
- **Zero-Copy Loading**: Cross-platform read-only `mmap` (Win32 `MapViewOfFile` / POSIX `mmap`) directly maps GGUF v3 vocabularies and weights.
- **Regex-Free Tokenizer**: Hand-written UTF-8 Unicode pre-tokenizer state machine + GPT-2 byte-level BPE with built-in Hy-MT translation and chat templates.
- **High-Throughput Portable SIMD Kernels**:
  - Native `Q2_0C`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, and `F32` support, with continuous batching + chunked prefill, dynamic on-demand Q8_0 KV cache (4K → 32K with auto-shrink), automatic KV prefix reuse, fused 4-head GQA INT8 attention, and fused `QKV`/`Gate+Up` scheduling.

  | Kernel Path | Highway Primitive (Instruction) | Highway Targets | Typical CPUs |
  | --- | --- | --- | --- |
  | **`Dot32`** | `SumOfMulQuadAccumulate` (`sdot` / `vpdpbusd`) | `NEON_BF16`, `SVE/SVE2`, `AVX3_DL`, `AVX3_ZEN4`, `AVX3_SPR` | Apple M1–M5, ARMv9 Android, AMD Zen 4/5, Intel Xeon (Ice Lake+) |
  | **`Pairwise16`** | `SatWidenMulPairwiseAdd` (`vpmaddubsw`) | `SSE4`, `AVX2`, `AVX3` | Intel Core 6th–14th Gen (AVX2), AMD Zen 1–3 |

## Project Layout

```text
hymt.cpp/
├── CMakeLists.txt
├── third_party/highway/       # Google Highway (sole third-party dependency)
├── include/hymt/engine.h      # Public C++17 API
├── src/
│   ├── gguf/                  # Cross-platform mmap + read-only GGUF v3 parser
│   ├── tokenizer/             # Regex-free Unicode pre-tokenizer + BPE + Hy-MT templates
│   ├── kernels/               # Isolated Highway SIMD kernel translation units
│   ├── model/                 # Weight views, dynamic Q8_0 KV cache, scratchpad, forward pass, sampler
│   └── engine.cpp             # Thread-safe Engine + Continuous Batching scheduler
└── apps/
    ├── hymt_cli.cpp           # CLI translator and benchmark tool
    └── hymt_server.cpp        # Zero-dependency HTTP/1.1 + JSON + SSE server & built-in Web UI
```

## Build

```bash
# Fetch Highway if not already present
git clone --depth 1 https://github.com/google/highway.git third_party/highway

# Configure & build both CLI and Server (Clang + Ninja example; omit compiler flags on Linux/macOS if desired)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang
cmake --build build --target hymt_cli hymt_server -j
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

```cpp
#include "hymt/engine.h"
#include <iostream>

int main() {
  std::string err;
  auto engine = hymt::Engine::Load("models/Hy-MT3-1.8B-2bit.gguf", {}, &err);
  if (!engine) {
    std::cerr << err << "\n";
    return 1;
  }

  hymt::GenerateStats stats;
  std::string out = engine->Translate("Hello world!", "Chinese", {}, nullptr, &stats);
  std::cout << out << "\n";
}
```

## Python

Prebuilt `abi3` wheels (Python 3.12+, zero runtime dependencies) are available for Linux (`x86_64` / `aarch64`), Windows (`AMD64` / `ARM64`), and macOS (`arm64`):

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

On Windows and macOS, we translate the [Gettysburg Address](tests/gettysburg.txt) from English to Chinese and report the median speed across five runs. We keep the published speed if the new median is within ±3% of it.

**macOS · MacBook Air M5 (24 GB) · 8T** *(outdated; measured on `Hy-MT2-1.8B-2Bit`)*

| Model | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| [`Hy-MT3-1.8B-2bit`](https://huggingface.co/AngelSlim/Hy-MT3-1.8B-2bit-GGUF) | **528.2** | **178.1** |

**Win/WSL · Ryzen 7 PRO 5755G · 12T**

| Model | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| [`Hy-MT3-1.8B-2bit`](https://huggingface.co/AngelSlim/Hy-MT3-1.8B-2bit-GGUF) | **443.7** | **76.3** |
| [`Hy-MT3-1.8B-Q4_K_M`](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) | **246.4** | **30.6** |
| [`Hy-MT3-7B-Q4_K_M`](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) | **61.7** | **8.2** |

## License

Licensed under the [Apache License 2.0](LICENSE).
