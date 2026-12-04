# hymt.cpp

A lightweight, pure C++17, CPU-only GGUF inference engine for Tencent Hunyuan **HY-MT** translation models (`Hy-MT2-1.8B` / `Hy-MT3-1.8B` / `Hy-MT3-7B`, `hunyuan-dense` architecture), with [Google Highway](https://github.com/google/highway) as its sole third-party dependency. No `llama.cpp` required; portable across x64 (SSE4/AVX2/AVX-512), ARM64 (NEON/SVE), and RISC-V (RVV).

## Features

- **Single Dependency**: Only depends on `third_party/highway` for multi-target SIMD dynamic dispatch, 64-byte aligned allocation, and `hwy::ThreadPool`.
- **Zero-Copy Loading**: Cross-platform read-only `mmap` (Win32 `MapViewOfFile` / POSIX `mmap`) directly maps GGUF v3 vocabularies and weights.
- **Regex-Free Tokenizer**: Hand-written UTF-8 Unicode pre-tokenizer state machine + GPT-2 byte-level BPE with built-in Hy-MT translation and chat templates.
- **High-Throughput Portable SIMD Kernels**:
  - Native support for `Q2_0C` (2-bit per-channel), `Q4_K`, `Q6_K`, `Q8_0`, `F16`, and `F32`.
  - Multi-row microkernels built on Highway `SatWidenMulPairwiseAdd` (`vpmaddubsw` on x86, optimal sequences on ARM/RVV) and widening MACs.
  - **128-Token L1-Tiled Batched Prefill**: 64B cache-line aligned block-major activations, zero-spill 2D microkernels with 4-way SIMD horizontal reduction, fused 4-head GQA attention, fused `QKV` / `Gate+Up` scheduling, and RAII `PoolWaitMode::kSpin` barrier synchronization.
  - **Zero-Allocation Decode**: Read-only shared `Engine` separated from mutable per-request `Session` (64B-aligned F16/F32 KV cache and scratchpad).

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
│   ├── model/                 # Weight views, F16/F32 KV cache, scratchpad, forward pass, sampler
│   └── engine.cpp             # Engine / Session facade
└── apps/
    ├── hymt_cli.cpp           # CLI translator and benchmark tool
    └── hymt_server.cpp        # Zero-dependency HTTP/1.1 + JSON + SSE server
```

## Build

```bash
# Fetch Highway if not already present
git clone --depth 1 https://github.com/google/highway.git third_party/highway

# Configure & build both CLI and Server (Clang + Ninja example; omit compiler flags on Linux/macOS if desired)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang
cmake --build build --target hymt_cli hymt_server -j
```

## CLI Usage

```bash
# Chinese -> English (2-bit Q2_0C)
./build/hymt_cli -m models/Hy-MT2-1.8B-2Bit.gguf -t "人工智能正在深刻改变软件开发与跨语言交流的方式。" -l English

# English -> Chinese with explicit thread count
./build/hymt_cli -m models/Hy-MT3-1.8B-Q4_K_M.gguf -j 12 -t "Hello world, how are you today?" -l Chinese

# Custom sampling (defaults to greedy decoding with --temp 0.0)
./build/hymt_cli -m models/Hy-MT3-7B-Q4_K_M.gguf -t "Good morning." -l Japanese --temp 0.7 --top-k 20 --top-p 0.8
```

## HTTP Server Usage

`hymt_server` provides a zero-dependency HTTP/1.1 + JSON + SSE server supporting both a dedicated translation endpoint and an OpenAI-compatible Chat Completions endpoint (`GET /health`, `GET /v1/models`, `POST /v1/translate`, `POST /v1/chat/completions`):

```bash
# Start server
./build/hymt_server -m models/Hy-MT2-1.8B-2Bit.gguf --host 127.0.0.1 --port 8080 -j 12

# Translation endpoint (set "stream": true for SSE streaming)
curl -X POST http://127.0.0.1:8080/v1/translate \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello world!","target_lang":"Chinese","stream":false}'

# OpenAI-compatible Chat Completions endpoint (supports "stream": true SSE)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Hy-MT2-1.8B-2Bit","messages":[{"role":"user","content":"Translate the following segment into Chinese, without additional explanation.\n\nHello world!"}]}'
```

## C++ API Example

```cpp
#include "hymt/engine.h"
#include <iostream>

int main() {
  std::string err;
  auto engine = hymt::Engine::Load("models/Hy-MT2-1.8B-2Bit.gguf", {}, &err);
  if (!engine) {
    std::cerr << err << "\n";
    return 1;
  }

  auto session = engine->CreateSession();
  hymt::GenerateStats stats;
  std::string out = session->Translate("Hello world!", "Chinese", {}, nullptr, &stats);
  std::cout << out << "\n";
}
```

## Benchmarks

Measured on **AMD Ryzen 7 PRO 5755G** (Zen 3 8C/16T, AVX2 without VNNI, zero-copy `mmap`, `~560`-token prefill / `128`-token decode):

| Model File | Quantization | Prefill (8T / 12T) | Decode (8T / 12T) |
| --- | --- | --- | --- |
| [`Hy-MT2-1.8B-2Bit.gguf`](https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF) (595 MB) | `Q2_0C` + `Q6_K` | **325–336 / 375–393 tok/s** | **50.5–50.8 / 52.8–53.2 tok/s** |
| [`Hy-MT3-1.8B-Q4_K_M.gguf`](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) (1.34 GB) | `Q8_0` + `Q4_K` + `Q6_K` | **200–201 / 237–238 tok/s** | **24.5–24.7 / 25.9 tok/s** |
| [`Hy-MT3-7B-Q4_K_M.gguf`](https://huggingface.co/tencent/Hy-MT3-7B-GGUF) (5.15 GB) | `Q8_0` + `Q4_K` + `Q6_K` | **44.0–49.7 / 58.6–60.5 tok/s** | **6.7–6.9 / 7.0 tok/s** |

## License

Licensed under the [MIT License](LICENSE).
