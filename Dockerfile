# syntax=docker/dockerfile:1
FROM rust:1.88-bookworm AS builder

WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release -p tacet-rec-server

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/tacet-rec-server /usr/local/bin/tacet-rec-server

ENV TACET_BUNDLE_DIR=/bundle \
    TACET_BIND=0.0.0.0:8080 \
    RUST_LOG=info

EXPOSE 8080
ENTRYPOINT ["tacet-rec-server"]
