# syntax=docker/dockerfile:1

# Stage 1: Download Hy-MT3-1.8B-2bit.gguf on native build host (cached independently of C++ source changes)
FROM --platform=$BUILDPLATFORM alpine:latest AS model
ARG MODEL_URL="https://huggingface.co/AngelSlim/Hy-MT3-1.8B-2bit-GGUF/resolve/main/Hy-MT3-1.8B-2bit.gguf"
RUN apk add --no-cache curl ca-certificates \
    && mkdir -p /models \
    && curl -fL --retry 3 --retry-delay 5 "${MODEL_URL}" -o /models/Hy-MT3-1.8B-2bit.gguf \
    && chmod 0755 /models \
    && chmod 0644 /models/Hy-MT3-1.8B-2bit.gguf \
    && touch -t 197001010000.00 /models/Hy-MT3-1.8B-2bit.gguf /models

# Stage 2: Shared minimal Alpine runtime base (deterministic model layer first)
FROM alpine:latest AS runtime-base
COPY --from=model /models /models
COPY apps/server/*.LICENSE /usr/share/licenses/hymt/
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/hymt_server"]
CMD ["-m", "/models/Hy-MT3-1.8B-2bit.gguf", "--host", "0.0.0.0", "--port", "8080"]

# Stage 3 (CI fast-path): Reuse prebuilt static musl hymt_server via `--build-context prebuilt=<dir>`
FROM runtime-base AS runtime-prebuilt
ARG TARGETARCH
COPY --chmod=0755 --from=prebuilt ${TARGETARCH}/hymt_server /usr/local/bin/hymt_server

# Stage 4: Native cross-compile static musl hymt_server with Zig (Clang) on Alpine (no QEMU needed)
FROM --platform=$BUILDPLATFORM alpine:latest AS builder
ARG TARGETARCH

RUN apk add --no-cache cmake ninja zig

WORKDIR /src
COPY CMakeLists.txt ./
COPY cmake ./cmake
COPY third_party/highway ./third_party/highway
COPY include ./include
COPY src ./src
COPY apps ./apps

RUN set -eu; \
    case "${TARGETARCH}" in \
      amd64) ZIG_TARGET="x86_64-linux-musl" ;; \
      arm64) ZIG_TARGET="aarch64-linux-musl" ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    cmake -B build -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/zig.cmake -DZIG_TARGET="${ZIG_TARGET}"; \
    cmake --build build --target hymt_server -j"$(nproc)"

# Stage 5 (default): Minimal Alpine runtime image from source build
FROM runtime-base AS runtime
COPY --from=builder /src/build/hymt_server /usr/local/bin/hymt_server
