# syntax=docker/dockerfile:1

# Stage 1: Download Hy-MT2-1.8B-2Bit.gguf on native build host (cached independently of C++ source changes)
FROM --platform=$BUILDPLATFORM debian:bookworm-slim AS model
ARG MODEL_URL="https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf"
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models \
    && curl -fL --retry 3 --retry-delay 5 "${MODEL_URL}" -o /models/Hy-MT2-1.8B-2Bit.gguf \
    && chmod 0755 /models \
    && chmod 0644 /models/Hy-MT2-1.8B-2Bit.gguf \
    && touch -d @0 /models/Hy-MT2-1.8B-2Bit.gguf /models

# Stage 2: Native or cross-compile hymt_server with Clang 19 (no QEMU emulation needed for linux/arm64)
FROM --platform=$BUILDPLATFORM debian:bookworm-slim AS builder
ARG TARGETARCH
ARG BUILDARCH

RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake ninja-build clang-19 g++ \
    && if [ "${TARGETARCH}" = "arm64" ] && [ "${BUILDARCH}" != "arm64" ]; then \
         apt-get install -y --no-install-recommends g++-aarch64-linux-gnu; \
       elif [ "${TARGETARCH}" = "amd64" ] && [ "${BUILDARCH}" != "amd64" ]; then \
         apt-get install -y --no-install-recommends g++-x86-64-linux-gnu; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt ./
COPY third_party/highway ./third_party/highway
COPY include ./include
COPY src ./src
COPY apps ./apps

RUN set -eu; \
    EXTRA_FLAGS=""; \
    STRIP="strip"; \
    if [ "${TARGETARCH}" = "arm64" ] && [ "${BUILDARCH}" != "arm64" ]; then \
      EXTRA_FLAGS="-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu"; \
      STRIP="aarch64-linux-gnu-strip"; \
    elif [ "${TARGETARCH}" = "amd64" ] && [ "${BUILDARCH}" != "amd64" ]; then \
      EXTRA_FLAGS="-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=x86_64 -DCMAKE_C_COMPILER_TARGET=x86_64-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=x86_64-linux-gnu"; \
      STRIP="x86_64-linux-gnu-strip"; \
    fi; \
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang-19 \
      -DCMAKE_CXX_COMPILER=clang++-19 \
      ${EXTRA_FLAGS} \
      -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc"; \
    cmake --build build --target hymt_server -j"$(nproc)"; \
    "${STRIP}" build/hymt_server

# Stage 3: Minimal runtime image (deterministic model layer first so upgrades only pull the ~0.7 MB binary)
FROM debian:bookworm-slim AS runtime
COPY --from=model /models /models
COPY --from=builder /src/build/hymt_server /usr/local/bin/hymt_server

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/hymt_server"]
CMD ["-m", "/models/Hy-MT2-1.8B-2Bit.gguf", "--host", "0.0.0.0", "--port", "8080"]
