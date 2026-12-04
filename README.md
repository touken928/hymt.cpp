# hymt.cpp

A lightweight, pure C++17, CPU-only GGUF inference engine for Tencent Hunyuan **HY-MT** translation models (`Hy-MT2-1.8B` / `Hy-MT3-1.8B`, `hunyuan-dense` architecture), with [Google Highway](https://github.com/google/highway) as its sole third-party dependency. No `llama.cpp` required; portable across x64 (SSE4/AVX2/AVX-512), ARM64 (NEON/SVE), and RISC-V (RVV).

## Features

- **Single Dependency**: Only depends on `third_party/highway` for multi-target SIMD dynamic dispatch, 64-byte aligned allocation, and `hwy::ThreadPool`.
- **Zero-Copy Loading**: Cross-platform read-only `mmap` (Win32 `MapViewOfFile` / POSIX `mmap`) directly maps GGUF v3 vocabularies and weights.
- **Regex-Free Tokenizer**: Hand-written UTF-8 Unicode pre-tokenizer state machine + GPT-2 byte-level BPE with built-in Hy-MT translation and chat templates.
- **High-Throughput Portable SIMD Kernels**:
  - Native support for `Q2_0C` (2-bit per-channel), `Q4_K`, `Q6_K`, `Q8_0`, `F16`, and `F32`.
  - Multi-row microkernels built on Highway `SatWidenMulPairwiseAdd` (`vpmaddubsw` on x86, optimal sequences on ARM/RVV) and widening MACs.
  - **8-Token Batched Prefill**, fused `QKV` / `Gate+Up` scheduling, and RAII `PoolWaitMode::kSpin` barrier synchronization.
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
└── apps/hymt_cli.cpp          # CLI translator and benchmark tool
```

## Build

```bash
# Fetch Highway if not already present
git clone --depth 1 https://github.com/google/highway.git third_party/highway

# Configure & build (Clang + Ninja example; omit compiler flags on Linux/macOS if desired)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang
cmake --build build --target hymt_cli -j
```

## CLI Usage

```bash
# Chinese -> English (2-bit Q2_0C)
./build/hymt_cli -m models/Hy-MT2-1.8B-2Bit.gguf -t "人工智能正在深刻改变软件开发与跨语言交流的方式。" -l English

# English -> Chinese with explicit thread count
./build/hymt_cli -m models/Hy-MT3-1.8B-Q4_K_M.gguf -j 12 -t "Hello world, how are you today?" -l Chinese

# Custom sampling (defaults to greedy decoding with --temp 0.0)
./build/hymt_cli -m models/Hy-MT2-1.8B-Q4_K_M.gguf -t "Good morning." -l Japanese --temp 0.7 --top-k 20 --top-p 0.8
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

Measured on **AMD Ryzen 7 PRO 5755G**:

| Model File | Quantization | Prefill | Decode |
| --- | --- | --- | --- |
| [`Hy-MT2-1.8B-2Bit.gguf`](https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF) (595 MB) | `Q2_0C` + `Q6_K` | **193–202 tok/s** | **53.7–54.6 tok/s** |
| [`Hy-MT2-1.8B-Q4_K_M.gguf`](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF) (1.13 GB) | `Q4_K` + `Q6_K` | **108–114 tok/s** | **29.2 tok/s** |
| [`Hy-MT3-1.8B-Q4_K_M.gguf`](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) (1.34 GB) | `Q8_0` + `Q4_K` + `Q6_K` | **104–108 tok/s** | **25.5 tok/s** |

## License

Licensed under the [MIT License](LICENSE).
