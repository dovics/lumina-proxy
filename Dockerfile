# Build stage.
#
# Multi-arch: docker.yml builds this once per platform (amd64/arm64) with
# buildx and local QEMU emulation — every tool here (rustup, apk, cargo) is
# arch-native, no cross-target wiring inside the image. rust:1.89-alpine3.22
# is a manifest-list tag, so Docker resolves the arch-native builder image
# automatically under each platform.
FROM rust:1.89-alpine3.22 AS builder

# Minimal build deps. TLS is rustls (default in Cargo.toml) — no openssl-dev
# or perl, which keeps the toolchain identical across amd64/arm64 builds.
RUN apk add --no-cache \
    musl-dev \
    pkgconfig \
    make \
    gcc

WORKDIR /app

# Copy manifests first for dependency caching
COPY Cargo.toml Cargo.lock ./
COPY build.rs ./

# Create dummy main.rs for dependency compilation
RUN mkdir -p src && echo "fn main() {}" > src/main.rs

# Build dependencies only (no-default-features = no tray, smaller build)
RUN cargo build --release --no-default-features && rm -rf target/release/deps/lumina* src/main.rs

# Copy actual source code plus anything compiled into the binary via
# include_str!/include_bytes! (the /stats dashboard shell)
COPY src ./src
COPY assets ./assets

# Build the application without tray feature
RUN touch src/main.rs && cargo build --release --no-default-features

# Runtime stage - minimal image (debian:bookworm-slim is a manifest list;
# --platform in docker.yml pins the matching variant per build)
FROM debian:bookworm-slim

# Runtime deps: CA certificates for rustls webpki-less verification of
# corporate-proxied upstreams; libssl3 is pulled in by ca-certificates'
# dependency chain and harmless to name explicitly.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy binary from builder
COPY --from=builder /app/target/release/lumina /app/lumina

# Copy default config
COPY config.yaml /app/config.yaml

# Create non-root user and directories for logs/stats
RUN useradd -m nonroot && \
    mkdir -p /app/logs && \
    chown -R nonroot:nonroot /app

# Switch to non-root user
USER nonroot

EXPOSE 8080

ENTRYPOINT ["/app/lumina"]
CMD ["/app/config.yaml"]
