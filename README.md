# Tacet Recommender

A fast, stateless, pure-Rust music recommendation engine and HTTP server built on **MusicBrainz-native** embeddings.

Supports track, album, and artist similarity, multi-seed playlists with positive/negative weights, natural-language **vibe / mood search**, calibrated artist + vibe steering, diversity (MMR) & novelty controls, **catalog search/autocomplete**, **candidate-list reranking**, **stateless multi-interest taste profiles**, and cold-start track projection via **ACARec**.

- **Zero Python at runtime** — single native Rust binary + `mmap`-backed bundle.
- **Stateless & read-only** — zero user accounts, zero PII, zero mutable database state.
- **Sub-20 ms p50** over HTTP on CPU (`1.6 ms` track playlist, `5.3 ms` artist similarity, `13–16 ms` vibe/steering).

---

## Architecture

- **Shared 512-d MusicBrainz embedding space**: tracks (recording MBIDs), albums (release-group MBIDs), artists (artist MBIDs), and genres live in a unified normalized vector space trained from large-scale playlist co-occurrence crawled across public music services combined with MusicBrainz catalog and artist-relationship metadata.
- **Two-stage binary + quantized retrieval**:
  1. **Candidate generation**: 1-bit Randomized Hadamard Transform (`B1 + RHT`) HNSW graphs (`usearch`, memory-mapped) for fast Hamming candidate retrieval.
  2. **Exact reranking**: memory-mapped per-row `int8` (`0.8.4-full`) or `NF4 + RHT` 4-bit NormalFloat (`0.8.4-lite`) embeddings with single-pass zero-FWHT dot products.
- **Natural-language Vibe search**: quantized `intfloat/multilingual-e5-small` (`vibe_encoder_int8.onnx`) + projection head (`vibe_head.onnx`) running in-process via ONNX Runtime (`ort`), with an in-memory LRU cache and pooled worker sessions.
- **Cold-start track projection (ACARec)**: `acarec_audio.onnx` projects unseen tracks into the shared embedding space by attending over the known artist's existing catalog (artist-catalog attention) with metadata-only content features (genres, title flags, duration/year). No audio analysis or third-party audio features.
- **Stateless multi-interest personalization**: `POST /v1/profile/build` clusters a user's library items via multi-start weighted spherical k-means into a compact, client-held `TasteProfile` (1–16 L2-normalized centers + weights + auto-labeled top genres). Clients store the profile locally and attach it to `/v1/recommend/*` or `/v1/rerank/*` for seedless "For You" recommendations or adaptive seeded personalization — with zero server-side user state.
- **In-memory catalog search**: Compact background-built search index (`GET /v1/search`) over artists, release groups, and recordings with exact/prefix/multi-token ranking.
- **Hygiene & graph rules**: MusicBrainz artist relationship graph (self-aliases, side projects, former bands), live/remix/karaoke variant filtering, peer-scale calibration, and Maximal Marginal Relevance (MMR) diversity.

---

## Bundles

Prebuilt bundles are hosted on Hugging Face at [`nchapman/tacet-recommender-0.8.4`](https://huggingface.co/nchapman/tacet-recommender-0.8.4):

> **0.8.4** decouples the Fixed-U entity-folding basis (`freq_exp=0.5`) from the track-retrieval basis (`freq_exp=1.0`), reducing popularity-hub distortion on multi-track entities (+3.7% Mini / +5.0% Lite / +2.0% Full album-shelf Recall@20 and +7.3% Mini / +7.7% Lite / +6.5% Full artist Recall@20 on held-out demand playlists) while keeping track retrieval unchanged. Retains the v8.3 audio-feature removal and data-driven **100k tracks / 80k LPs / 80k artists** (~526 MB) mini mix; profiles built against older bundles must be rebuilt (`model_version` mismatch is reported explicitly).

| Bundle | Disk Size | Warm RSS | Tracks | Albums (LPs) | Artists | Quantization |
|---|---:|---:|---:|---:|---:|---|
| **`0.8.4-full`** | `3.25 GB` | `~2.4 GB` | `1,680,275` | `500,384` (`321,270`) | `182,029` | `B1+RHT` HNSW + `int8` |
| **`0.8.4-lite`** | `1.03 GB` | `~1.4 GB` | `400,000` | `150,000` (`150,000`) | `182,029` | `B1+RHT` HNSW + `NF4+RHT` |
| **`0.8.4-mini`** | `526 MB` | `~880 MB` | `100,000` | `80,000` (`80,000`) | `80,000` | `B1+RHT` HNSW + `NF4+RHT` |

### Measured HTTP Latency (Apple Silicon CPU, single binary)

| Endpoint | `0.8.4-full` | `0.8.4-lite` | `0.8.4-mini` |
|---|---:|---:|---:|
| `GET /v1/similar/artists` | `5.3 ms` | `5.5 ms` | `4.3 ms` |
| `POST /v1/recommend/recordings` (artist/recording seeds) | `1.7 ms` | `1.6 ms` | `1.8 ms` |
| `POST /v1/recommend/recordings` (vibe prompt, warm) | `13.0 ms` | `14.6 ms` | `12.3 ms` |
| `POST /v1/recommend/recordings` (artist + vibe, warm) | `15.9 ms` | `13.8 ms` | `15.0 ms` |

---

## Quickstart

### 1. Download a bundle

```bash
# Downloads 0.8.4-mini (~526 MB, fits in 1 GB RAM) into ./bundles/0.8.4-mini
./scripts/download-bundle.sh mini

# Or 0.8.4-lite (~1.03 GB, default)
./scripts/download-bundle.sh lite

# Or 0.8.4-full (~3.25 GB, full 1.68M catalog)
./scripts/download-bundle.sh full
```

*(Uses `hf` / `huggingface-cli` if installed, otherwise falls back to resumable `curl` with zero Python dependencies. Override the Hugging Face repo with `TACET_HF_REPO=org/repo`.)*

### 2. Build & run the server

```bash
cargo build --release -p tacet-rec-server

./target/release/tacet-rec-server \
  --bundle ./bundles/0.8.4-lite \
  --bind 0.0.0.0:8080

# Enable the embedded web demo & API playground at http://localhost:8080/
# (build web/ first with `cd web && npm install && npm run build`)
./target/release/tacet-rec-server \
  --bundle ./bundles/0.8.4-lite \
  --bind 0.0.0.0:8080 \
  --ui

# Low-memory mode for self-hosting (e.g. 512 MB RAM VPS / Raspberry Pi):
# Boots in ~40 ms at ~120 MB RSS (~160 MB after track/artist queries);
# ONNX Vibe & ACARec run on-demand and free their sessions immediately after use.
./target/release/tacet-rec-server \
  --bundle ./bundles/0.8.4-mini \
  --bind 0.0.0.0:8080 \
  --low-memory
```

*(Also configurable via `TACET_UI=true` and `TACET_LOW_MEMORY=true` in Docker or systemd.)*

Or with Docker:

```bash
docker build -t tacet-rec-server .
docker run --rm -p 8080:8080 \
  -v "$(pwd)/bundles/0.8.4-lite:/bundle:ro" \
  tacet-rec-server
```

---

## HTTP API

All routes and JSON fields use canonical **MusicBrainz terminology** (`recording`, `release_group`, `artist`, `work`) in **`snake_case`**. Every entity returns its canonical MusicBrainz ID (`recording_mbid`, `release_group_mbid`, `artist_mbid`, `work_mbid`) plus universal catalog identifiers (`isrc` on recordings, `upc` on release groups). Inputs automatically resolve MBIDs, ISRCs, UPCs, artist names, and known aliases. Every response includes a `Server-Timing: total;dur=...` header.

| Method & Path | Description |
|---|---|
| `GET /health` | Liveness check + bundle metadata & entity counts |
| `GET /ready` | Readiness check (`200 OK`) |
| `GET /v1/openapi.yaml` | OpenAPI 3.1 specification (YAML, unauthenticated) |
| `GET /v1/genres` | List all supported genre tags |
| `GET /v1/search?q=...&type=all\|artist\|release_group\|recording&limit=10` | Fast catalog search / autocomplete across artists, release groups, and recordings |
| `POST /v1/resolve` | Batch-resolve up to 200 names, MBIDs, ISRCs, or UPCs (`{"queries":[{"type":"recording"\|"release_group"\|"artist"\|"genre","value":"..."}]}`) |
| `POST /v1/profile/build` | Cluster up to 5,000 library items (`release_groups`, `recordings`, `artists`) into a stateless client-held multi-interest `TasteProfile` |
| `GET /v1/similar/recordings?id=...&limit=20` | Recordings similar to a seed recording (MBID or ISRC) |
| `GET /v1/similar/release-groups?id=...&limit=20` | Release groups similar to a seed release group (MBID or UPC) |
| `GET /v1/similar/artists?id=...&limit=20` | Artists similar to a seed artist (MBID or name) |
| `POST /v1/recommend/recordings` | Multi-seed and/or `profile`-based recording recommendations (`recordings`, `release_groups`, `artists`, `genres`, `moods`, inline `cold_recordings`, `profile`, `personalization`, negative weights, `diversity`, `novelty`) |
| `POST /v1/recommend/release-groups` | Multi-seed and/or `profile`-based release-group recommendations |
| `POST /v1/recommend/artists` | Multi-seed and/or `profile`-based artist recommendations |
| `POST /v1/recommend/next` | Next-recording continuation from `recent_recordings` + `skipped_recordings` |
| `POST /v1/rerank/recordings` | Rerank up to 2,000 caller-supplied recording candidates (MBIDs or ISRCs) against seeds and/or a `TasteProfile` |
| `POST /v1/rerank/release-groups` | Rerank up to 2,000 caller-supplied release-group candidates (MBIDs or UPCs) against seeds and/or a `TasteProfile` |
| `POST /v1/rerank/artists` | Rerank up to 2,000 caller-supplied artist candidates (MBIDs or names) against seeds and/or a `TasteProfile` |

### Examples

```bash
# Artist similarity
curl "http://localhost:8080/v1/similar/artists?id=Fishmans&limit=5"

# Natural-language vibe playlist
curl -X POST http://localhost:8080/v1/recommend/recordings \
  -H 'content-type: application/json' \
  -d '{
    "moods": [{"value": "rainy day tokyo jazz cafe", "weight": 1.0}],
    "limit": 10
  }'

# Artist + vibe steering with negative seed
curl -X POST http://localhost:8080/v1/recommend/recordings \
  -H 'content-type: application/json' \
  -d '{
    "artists": [{"value": "Khruangbin", "weight": 1.0}],
    "moods": [{"value": "warm cooking dinner groove", "weight": 1.0}],
    "genres": [{"value": "metal", "weight": -0.8}],
    "diversity": 0.35,
    "limit": 10
  }'

# Batch resolve (artist name, recording ISRC, release-group UPC)
curl -X POST http://localhost:8080/v1/resolve \
  -H 'content-type: application/json' \
  -d '{
    "queries": [
      {"type": "artist", "value": "Ichiko Aoba"},
      {"type": "release_group", "value": "634904078164"}
    ]
  }'

# Catalog search / autocomplete
curl "http://localhost:8080/v1/search?q=my+bloody&type=all&limit=5"

# Rerank a caller-supplied candidate list against a vibe prompt
curl -X POST http://localhost:8080/v1/rerank/artists \
  -H 'content-type: application/json' \
  -d '{
    "candidates": ["Fishmans", "Ryo Fukui", "My Bloody Valentine", "Khruangbin"],
    "moods": [{"value": "dreamy shoegaze wall of sound", "weight": 1.0}]
  }'

# 1) Build a stateless client-held multi-interest TasteProfile from a user's library
PROFILE=$(curl -s -X POST http://localhost:8080/v1/profile/build \
  -H 'content-type: application/json' \
  -d '{
    "artists": [
      {"value": "Fishmans", "weight": 1.0},
      {"value": "Ryo Fukui", "weight": 1.0},
      {"value": "My Bloody Valentine", "weight": 1.0}
    ]
  }' | jq '.profile')

# 2a) Seedless "For You" album recommendations using only the TasteProfile
curl -X POST http://localhost:8080/v1/recommend/release-groups \
  -H 'content-type: application/json' \
  -d "{\"profile\": $PROFILE, \"limit\": 10}"

# 2b) Seeded recommendations gently personalized by the TasteProfile (personalization in 0.0..=0.6, default 0.25)
curl -X POST http://localhost:8080/v1/recommend/release-groups \
  -H 'content-type: application/json' \
  -d "{\"genres\": [{\"value\": \"electronic\", \"weight\": 1.0}], \"profile\": $PROFILE, \"personalization\": 0.25, \"limit\": 10}"
```

---

## Using as a Rust Library

The workspace is split into two crates:

- `crates/tacet-rec` — embeddable library (`RecommenderEngine::load` / `load_with_options`)
- `crates/tacet-rec-server` — stateless Axum HTTP server wrapping `tacet-rec`

### Key Library APIs (`tacet-rec`)

- **Loading & memory control**: `RecommenderEngine::load(path)` (full server defaults) or `RecommenderEngine::load_with_options(path, &LoadOptions)` (granular opt-in for ANN indexes, search index, metadata, and `OnnxLifecycle::Eager` / `IdleEvict(Duration)` / `OnDemand` / `Disabled`). Use `set_shared_ort_env` / `shared_ort_env` when sharing an ONNX Runtime environment across crates.
- **Recommendations & similarity**: `similar_{recordings,release_groups,artists}`, `recommend_{recordings,release_groups,artists}`, `recommend_next`.
- **Candidate reranking & embedded row scoring**: `rerank_{recordings,release_groups,artists}` for MBID/ISRC/UPC/name lists, or `resolve_query` + `score_table_rows` for zero-copy scoring by internal row index.
- **Stateless multi-interest profiles**: `build_profile(items, &BuildProfileOptions)` → `TasteProfile` (attach via `opts.profile` + `opts.personalization`).
- **Search & resolution**: `search(query, entity_type, limit)` and `resolve_batch(queries)`.

### Running tests & generating docs

```bash
# Unit & HTTP integration tests (no bundle required)
cargo test --release

# Full golden parity suite against 0.8.4-lite
TACET_V8_2_LITE_DIR=./bundles/0.8.4-lite cargo test --release

# Generate Rustdoc API documentation (strict zero-warning check)
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --open
```

---

## License

Code is licensed under the [MIT License](LICENSE). See the bundle Model Card (`MODEL_CARD.md`) for dataset & model weight attributions.
