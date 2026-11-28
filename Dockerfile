# syntax=docker/dockerfile:1
FROM node:22-slim AS web-builder
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM rust:1.88-bookworm AS builder

WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml ./
COPY crates ./crates
COPY --from=web-builder /src/web/dist ./web/dist

RUN cargo build --release -p tacet-rec-server

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/tacet-rec-server /usr/local/bin/tacet-rec-server

ENV TACET_REC_BUNDLE=/bundle \
    TACET_REC_BIND=0.0.0.0:8080 \
    RUST_LOG=info

EXPOSE 8080
ENTRYPOINT ["tacet-rec-server"]
