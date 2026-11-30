# syntax=docker/dockerfile:1
FROM node:22-slim AS web-builder
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM rust:1-trixie AS builder

WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml openapi.yaml ./
COPY crates ./crates
COPY --from=web-builder /src/web/dist ./web/dist

RUN cargo build --release -p tacet-rec-server

# Cached model-bundle stage (rebuilt only if download-bundle.sh or TACET_BUNDLE_TIER changes).
# Pass --build-arg TACET_BUNDLE_TIER=lite (or mini / none) to customize.
FROM debian:bookworm-slim AS bundle-fetcher
ARG TACET_BUNDLE_TIER=full
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/download-bundle.sh /usr/local/bin/download-bundle.sh
RUN chmod +x /usr/local/bin/download-bundle.sh && \
    mkdir -p /bundle && \
    if [ "$TACET_BUNDLE_TIER" != "none" ]; then \
      /usr/local/bin/download-bundle.sh "$TACET_BUNDLE_TIER" /bundle; \
    fi

FROM debian:trixie-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/tacet-rec-server /usr/local/bin/tacet-rec-server
COPY --from=bundle-fetcher /bundle /bundle

ENV TACET_REC_BUNDLE=/bundle \
    TACET_REC_BIND=0.0.0.0:8080 \
    RUST_LOG=info

EXPOSE 8080
ENTRYPOINT ["tacet-rec-server"]
