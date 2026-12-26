<div align="center">

# hymt.cpp

[![Release](https://img.shields.io/github/v/release/touken928/hymt.cpp)](https://github.com/touken928/hymt.cpp/releases)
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

Prompt → [Tokenizer](src/tokenizer/) → [Batch scheduler](src/engine/scheduler.cpp) → [Forward pass](src/model/forward.cpp) → [LM head](src/model/lm_head.cpp) → [Sampler](src/model/sampler.cpp)

```text
hymt.cpp/
├── include/
│   └── hymt.h              # Public C99 ABI
├── src/
│   ├── hymt.cpp            # Public C99 ABI implementation
│   ├── engine/             # Model loading, batch scheduling, KV pool and filters
│   ├── gguf/               # Memory mapping and tensor views
│   ├── tokenizer/          # BPE and chat templates
│   ├── model/              # Weights, KV cache, forward pass and sampling
│   └── kernels/            # SIMD kernels and shared helpers in common/
├── apps/
│   ├── cli.c               # C99 command line client
│   └── server/             # C++17 HTTP server, embedded UI and vendored headers
├── tests/                  # doctest regression suite
└── third_party/highway/    # SIMD and thread pool
```

## Build

```bash
# Fetch the pinned Highway submodule
git submodule update --init --recursive

# Build the CLI and server with Clang and Ninja
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang
cmake --build build --target hymt_cli hymt_server -j

# Optional: install the static archive and public header
cmake --install build --prefix "$PWD/build/sdk"

# Optional: build shared C ABI library (libhymt) and run tests
cmake -B build-shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DHYMT_BUILD_SHARED=ON -DHYMT_BUILD_TESTS=ON
cmake --build build-shared -j && ctest --test-dir build-shared --output-on-failure
```

The static archive bundles the engine and Highway (link with a C++ linker and platform threading libraries). CMake embeds [the Web UI](apps/server/index.html) into `hymt_server`, so no separate web assets are required.

Only the server uses [cpp-httplib v0.72.0](https://github.com/yhirose/cpp-httplib/tree/v0.72.0) and [nlohmann/json v3.12.0](https://github.com/nlohmann/json/tree/v3.12.0). Both single headers and their MIT licenses are included in `apps/server/`. The Windows server targets Windows 10 or newer.

## Usage

```bash
# CLI translation (streams to stdout; defaults to English)
./build/hymt_cli -m models/Hy-MT3-1.8B-2bit.gguf -t "Hello world!" -l Chinese
./build/hymt_cli --help

# HTTP server (Web UI at http://127.0.0.1:8080/ + REST/SSE/OpenAI-compatible API)
./build/hymt_server -m models/Hy-MT3-1.8B-2bit.gguf --host 127.0.0.1 --port 8080
./build/hymt_server --help
```

`hymt_server` exposes `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/translate`, and `POST /v1/chat/completions`.

| Option | C API | CLI | HTTP | Default |
| --- | --- | --- | --- | --- |
| Output token limit | `max_new_tokens` | `--max-tokens` | `max_tokens` | `-1` (remaining context) |
| Temperature | `temperature` | `--temp` | `temperature` | `0` (greedy decoding) |

`GET /health` includes the library version and effective context limit. The HTTP thread pool scales from 8 to 32 workers and queues up to 32 additional connections. When the queue is full, cpp-httplib closes excess connections. Socket reads and writes have idle timeouts of 15 and 30 seconds respectively.

## Docker

Multi-arch (`linux/amd64` and `linux/arm64`) images bundle `Hy-MT3-1.8B-2bit.gguf` and serve `hymt_server` on port `8080`:

```bash
docker run -d --name hymt -p 8080:8080 ghcr.io/touken928/hymt.cpp:latest
```

Build from the repository root with `docker build -f apps/server/Dockerfile -t hymt-server .`, or pass extra server flags (e.g. `-j 8` or a mounted GGUF model).

## C API

[include/hymt.h](include/hymt.h) provides a pure C99 ABI with opaque handles, NULL-as-success status codes, thread-safe engines, reusable generation options (`hymt_generate_options_t`), and per-call streaming/cancellation (`hymt_run_options_t`). See the header for the full ownership and concurrency contract.

```c
#include "hymt.h"
#include <stdio.h>

int main(void) {
  hymt_engine_t* engine = NULL;
  hymt_result_t* result = NULL;
  hymt_status_t* error = hymt_engine_load("models/Hy-MT3-1.8B-2bit.gguf", NULL, &engine);
  if (!error) {
    const char text[] = "Hello world!";
    const char lang[] = "Chinese";
    error = hymt_translate(engine, text, sizeof(text) - 1, lang, sizeof(lang) - 1,
                           NULL, NULL, &result);
  }
  hymt_engine_release(engine);
  if (error) {
    fprintf(stderr, "%s\n", hymt_status_message(error));
    hymt_status_release(error);
    return 1;
  }
  size_t len;
  const char* data = hymt_result_text(result, &len);
  fwrite(data, 1, len, stdout);
  putchar('\n');
  hymt_result_release(result);
  return 0;
}
```

Use `hymt_translate` for templated translation with language filtering, or `hymt_generate` for raw UTF-8 prompts. See [cli.c](apps/cli.c) for streaming and [main.cpp](apps/server/main.cpp) for concurrent cancellation and multi-turn chat.

`hymt_version()` returns the release tag without its leading `v` in tagged GitHub builds. Other builds default to `dev` (override with `-DHYMT_VERSION=...`). `hymt_engine_max_context(engine)` returns the effective limit for prompt and output combined.

CLI and HTTP throughput uses uncached prompt tokens (`hymt_result_prefill_tokens`) and actual decode steps (`hymt_result_decode_steps`). The first prediction comes from prefill. A subsequent stop prediction counts as a decode step. HTTP `usage` still reports full prompt and generated token counts, excluding the stop token.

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
