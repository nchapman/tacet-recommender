# tacet-recommender

Pure-Rust music recommendation library (`tacet-rec`) and stateless HTTP server (`tacet-rec-server`) for compact Tacet `v8.2` bundles (`v8.2-full` and `v8.2-lite`).

## Architecture
- **100% stateless & read-only** — no user/PII database, no Python runtime.
- **Unified compact bundle format** (`metadata.sqlite` + memory-mapped `i8`/`NF4` Hadamard embeddings + 1-bit `B1` USearch HNSW + ONNX `vibe_encoder_int8.onnx` / `vibe_head.onnx` / `acarec_audio.onnx`).
- **Workspace crates**:
  - `crates/tacet-rec` — embeddable Rust library
  - `crates/tacet-rec-server` — Axum HTTP server

## Quick Start

```bash
cargo run --release -p tacet-rec-server -- \
  --bundle /path/to/v8_2_full \
  --bind 0.0.0.0:8080
```

Environment variables: `TACET_REC_BUNDLE`, `TACET_REC_BIND`, `TACET_REC_API_KEY` (optional; checked via `X-API-Key` or `Authorization: Bearer <key>` on all `/v1/*` routes).

## HTTP API (`/v1`)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health`, `/ready` | Bundle stats & readiness probes |
| `GET` | `/v1/genres` | Supported genre seeds with track counts |
| `POST` | `/v1/resolve` | Batch resolve MBIDs, ISRCs, Spotify IDs, or artist names |
| `GET` | `/v1/similar/tracks` | Similar tracks by MBID / ISRC / alias |
| `GET` | `/v1/similar/albums` | Similar Studio LPs by MBID / alias |
| `GET` | `/v1/similar/artists` | Similar artists by MBID / alias / name / track ID |
| `POST` | `/v1/recommend/tracks` | Multi-seed tracks (positive/negative, `moods`, `coldTracks`, `excludeTrackIds`, `audioFilters`) |
| `POST` | `/v1/recommend/albums` | Multi-seed Studio LP discovery |
| `POST` | `/v1/recommend/artists` | Multi-seed artist discovery |
| `POST` | `/v1/recommend/next` | Session next tracks (`recentTracks`, `skippedTracks`, `excludeTrackIds`) |

## Testing

```bash
cargo test --release
```
