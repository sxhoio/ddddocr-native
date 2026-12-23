# syntax=docker/dockerfile:1.7

# Fetch and SHA256-verify official sml2h3/ddddocr (v1.6.1) ONNX models once on BUILDPLATFORM
# so multi-arch (linux/amd64 + linux/arm64) images share the exact same immutable model layer.
FROM --platform=$BUILDPLATFORM rust:1-trixie AS models

ARG DDDDOCR_WHL_SHA256=c7c70f4ae2d0335440ae8b272eea48c9f6888ecef46785fe2311f0c97a133935
ARG DDDDOCR_WHL_URLS="https://files.pythonhosted.org/packages/0e/48/cbaed3981b8d8d51141b9b4779b811f4728e65d952a1e3e2e5e929539183/ddddocr-1.6.1-py3-none-any.whl https://mirrors.aliyun.com/pypi/packages/0e/48/cbaed3981b8d8d51141b9b4779b811f4728e65d952a1e3e2e5e929539183/ddddocr-1.6.1-py3-none-any.whl https://pypi.tuna.tsinghua.edu.cn/packages/0e/48/cbaed3981b8d8d51141b9b4779b811f4728e65d952a1e3e2e5e929539183/ddddocr-1.6.1-py3-none-any.whl"

RUN --mount=type=cache,target=/var/cache/ddddocr-models,id=ddddocr-models-v1.6.1 \
    set -eux; \
    WHL="/var/cache/ddddocr-models/ddddocr-1.6.1-py3-none-any.whl"; \
    if [ ! -f "$WHL" ] || ! echo "${DDDDOCR_WHL_SHA256}  ${WHL}" | sha256sum -c -; then \
        rm -f "$WHL"; \
        for url in ${DDDDOCR_WHL_URLS}; do \
            if curl -fsSL --retry 3 --connect-timeout 15 --max-time 300 "$url" -o "${WHL}.tmp" \
               && echo "${DDDDOCR_WHL_SHA256}  ${WHL}.tmp" | sha256sum -c -; then \
                mv "${WHL}.tmp" "$WHL"; \
                break; \
            fi; \
            rm -f "${WHL}.tmp"; \
        done; \
    fi; \
    echo "${DDDDOCR_WHL_SHA256}  ${WHL}" | sha256sum -c -; \
    mkdir -p /models; \
    unzip -j -o "$WHL" \
        'ddddocr/common_old.onnx' \
        'ddddocr/common.onnx' \
        'ddddocr/common_det.onnx' \
        -d /models; \
    printf '%s\n' \
        'b8f2ad9cbc1f2e3922a6cb9459e30824e7e2467f3fb4fd61420640e34ea0bf68  /models/common_old.onnx' \
        '33b5cd351ee94e73a6bf8fa18c415ed8b819b3ffd342e267c30d8ad8334e34e8  /models/common.onnx' \
        '6faa8ea85a8c1a634e5050c4a138fca10f30194e0d7abbe9ade1fcd423af6ed6  /models/common_det.onnx' \
        | sha256sum -c -; \
    chmod 0444 /models/*.onnx; \
    ls -lh /models

FROM rust:1-trixie AS builder

ARG TARGETARCH

WORKDIR /src

# Install minimal build dependencies for native-tls (used by ort-sys during download-binaries) and C++ linking.
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    g++ \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Build release binary for TARGETARCH (linux/amd64, linux/arm64; ONNX Runtime statically linked via ort download-binaries).
COPY Cargo.toml Cargo.lock ./
COPY assets ./assets
COPY src ./src

RUN --mount=type=cache,target=/usr/local/cargo/registry,id=ddddocr-cargo-reg-${TARGETARCH} \
    --mount=type=cache,target=/usr/local/cargo/git,id=ddddocr-cargo-git-${TARGETARCH} \
    --mount=type=cache,target=/root/.cache/ort.pyke.io,id=ddddocr-ort-cache-${TARGETARCH} \
    --mount=type=cache,target=/src/target,id=ddddocr-target-${TARGETARCH}-trixie \
    cargo test --release --locked && \
    cargo build --release --locked && \
    cp /src/target/release/ddddocr-api /out-ddddocr-api && \
    chmod 0755 /out-ddddocr-api && \
    ls -lh /out-ddddocr-api && \
    ldd /out-ddddocr-api

# Assemble minimal scratch rootfs: binary + only the required runtime shared libs (glibc/libstdc++).
RUN set -eux; \
    mkdir -p /rootfs/usr/local/bin /rootfs/app/models /rootfs/etc /rootfs/tmp; \
    cp /out-ddddocr-api /rootfs/usr/local/bin/ddddocr-api; \
    ldd /out-ddddocr-api | awk '/=> \//{print $3} /^[[:space:]]+\//{print $1}' | sort -u | while read -r lib; do \
        mkdir -p "/rootfs$(dirname "$lib")"; \
        cp -L "$lib" "/rootfs$lib"; \
        chmod 0755 "/rootfs$lib"; \
    done; \
    echo 'appuser:x:10001:10001:appuser:/app:/sbin/nologin' > /rootfs/etc/passwd; \
    echo 'appuser:x:10001:appuser' > /rootfs/etc/group; \
    chown -R 10001:10001 /rootfs/app /rootfs/tmp; \
    chmod 1777 /rootfs/tmp; \
    for d in /rootfs/lib* /rootfs/usr/lib*; do [ -e "$d" ] && du -sh "$d"; done; \
    du -sh /rootfs /rootfs/usr/local/bin/ddddocr-api

# Stage for exporting SHA256-verified official ONNX models into ./models/:
#   docker buildx build --target models-export --output type=local,dest=models .
FROM scratch AS models-export
COPY --from=models /models /

# Stage for exporting standalone Linux binary (amd64 / arm64):
#   docker buildx build --platform linux/amd64 --target binary --output type=local,dest=dist .
#   docker buildx build --platform linux/arm64 --target binary --output type=local,dest=dist .
FROM scratch AS binary
ARG TARGETARCH
COPY --from=builder /out-ddddocr-api /ddddocr-api-linux-${TARGETARCH}

# Empty-base (FROM scratch) slim runtime image without ONNX models (~35 MB unpacked).
# External ONNX models must be mounted at /app/models.
FROM scratch AS runtime-slim

COPY --from=builder /rootfs /

WORKDIR /app
USER 10001:10001

ENV DDDDOCR_HOST=0.0.0.0 \
    DDDDOCR_PORT=8080 \
    DDDDOCR_MODELS_DIR=/app/models \
    DDDDOCR_LOG_LEVEL=info

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["/usr/local/bin/ddddocr-api", "--healthcheck"]

ENTRYPOINT ["/usr/local/bin/ddddocr-api"]

# Empty-base (FROM scratch) all-in-one runtime image with official ONNX models bundled in /app/models
# (~120 MB unpacked; model layer placed first so code updates reuse the cached model layer).
# Can still be overridden at runtime by mounting custom models to /app/models.
FROM scratch AS runtime

COPY --from=models --chown=10001:10001 /models /app/models
COPY --from=builder /rootfs /

WORKDIR /app
USER 10001:10001

ENV DDDDOCR_HOST=0.0.0.0 \
    DDDDOCR_PORT=8080 \
    DDDDOCR_MODELS_DIR=/app/models \
    DDDDOCR_LOG_LEVEL=info

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["/usr/local/bin/ddddocr-api", "--healthcheck"]

ENTRYPOINT ["/usr/local/bin/ddddocr-api"]
