# syntax=docker/dockerfile:1

# Stage 1: Download Hy-MT2-1.8B-2Bit.gguf on native build host (cached independently of C++ source changes)
FROM --platform=$BUILDPLATFORM alpine:latest AS model
ARG MODEL_URL="https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF/resolve/main/Hy-MT2-1.8B-2Bit.gguf"
RUN apk add --no-cache curl ca-certificates \
    && mkdir -p /models \
    && curl -fL --retry 3 --retry-delay 5 "${MODEL_URL}" -o /models/Hy-MT2-1.8B-2Bit.gguf \
    && chmod 0755 /models \
    && chmod 0644 /models/Hy-MT2-1.8B-2Bit.gguf \
    && touch -t 197001010000.00 /models/Hy-MT2-1.8B-2Bit.gguf /models

# Stage 2: Build static musl hymt_server with Clang on Alpine
FROM alpine:latest AS builder

RUN apk add --no-cache cmake ninja clang build-base

WORKDIR /src
COPY CMakeLists.txt ./
COPY third_party/highway ./third_party/highway
COPY include ./include
COPY src ./src
COPY apps ./apps

RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=clang \
      -DCMAKE_CXX_COMPILER=clang++ \
      -DCMAKE_EXE_LINKER_FLAGS="-static -static-libgcc -static-libstdc++" \
    && cmake --build build --target hymt_server -j"$(nproc)" \
    && strip build/hymt_server

# Stage 3: Minimal Alpine runtime image (deterministic model layer first so upgrades only pull the ~0.7 MB binary)
FROM alpine:latest AS runtime
COPY --from=model /models /models
COPY --from=builder /src/build/hymt_server /usr/local/bin/hymt_server

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/hymt_server"]
CMD ["-m", "/models/Hy-MT2-1.8B-2Bit.gguf", "--host", "0.0.0.0", "--port", "8080"]
