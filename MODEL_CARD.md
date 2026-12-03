---
license: mit
tags:
  - music-recommendation
  - musicbrainz
  - embeddings
  - onnx
  - information-retrieval
---

# Tacet Recommender 0.8.4 Bundles

Prebuilt, self-contained model bundles for [**Tacet Recommender**](https://github.com/nchapman/tacet-recommender) — a stateless, pure-Rust MusicBrainz-native music recommendation engine.

**0.8.4 changes:** decouples the Fixed-U entity-folding basis (`freq_exp=0.5`) from the track-retrieval basis (`freq_exp=1.0`), reducing playlist popularity-hub distortion when folding multi-track entities (albums and artists) while keeping track retrieval unchanged (+3.7% Mini / +5.0% Lite / +2.0% Full album-shelf Recall@20 and +7.3% Mini / +7.7% Lite / +6.5% Full artist Recall@20 on held-out demand playlists). Retains the v8.3 audio-feature removal and data-driven 100k/80k/80k mini mix (~526 MB).

## Available Variants

| Directory | Size | Tracks | Albums (Studio LPs) | Artists | Genres | Storage Format |
|---|---:|---:|---:|---:|---:|---|
| `0.8.4-full/model/` | `3.25 GB` | `1,680,275` | `500,384` (`321,270`) | `182,029` | `878` | `SQLite` + `B1+RHT` USearch HNSW + `int8` |
| `0.8.4-lite/model/` | `1.03 GB` | `400,000` | `150,000` (`150,000`) | `182,029` | `878` | `SQLite` + `B1+RHT` USearch HNSW + `NF4+RHT` |
| `0.8.4-mini/model/` | `526 MB` | `100,000` | `80,000` (`80,000`) | `80,000` | `878` | `SQLite` + `B1+RHT` USearch HNSW + `NF4+RHT` |

- **`0.8.4-full`**: full 1.68M-track catalog with per-row `int8` quantized 512-d embeddings. Recommended for production servers with `>= 4 GB` RAM.
- **`0.8.4-lite`**: top 400k tracks & 150k studio LPs with 4-bit `NF4 + RHT` quantized embeddings (`~1.4 GB` warm RSS). Recommended default for laptops and general servers.
- **`0.8.4-mini`**: top 100k tracks, 80k studio LPs, and 80k artists with full multilingual Vibe + ACARec (`~880 MB` warm footprint). Fits inside a 1 GB RAM VPS, Raspberry Pi, or embedded desktop app. Mix selected by a fixed-ground-truth sweep over 41 candidate budgets, optimizing album-shelf Recall@20 and library coverage (98% of demand albums resolve via the album→artist fallback ladder) for the album-centric embedded app at a ~500 MB default.

## Technical Overview

1. **Multi-View MusicBrainz Embedding Space (512-d)**:
   Tracks (recording MBIDs), albums (release-group MBIDs), artists (artist MBIDs), and genres are embedded into a single L2-normalized 512-d space trained from large-scale playlist co-occurrence crawled across public music services together with MusicBrainz catalog and relationship metadata, with decoupled frequency regularization (`freq_exp=0.5`) for entity folding.
2. **Binary + Quantized Retrieval**:
   - Candidate retrieval uses 1-bit Randomized Hadamard Transform (`B1 + RHT`) HNSW graphs (`*_b1.usearch` + `rht_signs.npy`).
   - Reranking uses memory-mapped `int8` (`0.8.4-full`) or 4-bit NormalFloat `NF4 + RHT` (`0.8.4-lite`) embeddings.
3. **Natural-Language Vibe Search (`vibe_encoder_int8.onnx` + `vibe_head.onnx`)**:
   Maps free-text mood/vibe descriptions directly into the 512-d music space using an INT8-quantized multilingual text encoder (`intfloat/multilingual-e5-small`) followed by an INT8 projection head.
4. **Cold-Start Track Projector (`acarec_audio.onnx`)**:
   Projects unseen tracks into the shared space by attending over the known artist's existing catalog with metadata-only content features (genres, title flags, duration/year). No audio features.

## Bundle Contents

Each `<variant>/model/` directory is completely self-contained:

- `metadata.sqlite` — read-only SQLite database of MusicBrainz entity metadata, artist names, and ISRC/alias resolution
- `artist_graph.json` — MusicBrainz artist relationship graph (self-aliases, side projects, related acts)
- `tracks_b1.usearch`, `albums_lp_b1.usearch`, `artists_b1.usearch`, `rht_signs.npy` — binary RHT HNSW indices
- `*_embeddings_{i8,nf4}.npy` (+ `*_scales.npy` for `full`) and `genre_embeddings.npy` — quantized entity embeddings
- `*_ids.json`, `model_meta.json` — canonical MBID mappings and bundle manifest
- `vibe_encoder_int8.onnx`, `vibe_head.onnx`, `tokenizer/` — ONNX natural-language vibe encoder
- `acarec_audio.onnx`, `acarec_meta.json` — ONNX cold-start projector

## Quickstart

```bash
git clone https://github.com/nchapman/tacet-recommender
cd tacet-recommender
./scripts/download-bundle.sh lite
cargo run --release -p tacet-rec-server -- --bundle ./bundles/0.8.4-lite --bind 0.0.0.0:8080
```

## Privacy & Licensing

- **No audio, lyrics, or user data**: bundles contain only learned vector weights, ONNX model weights, and public MusicBrainz catalog metadata (MBIDs, titles, artist names, release years, genres, ISRCs).
- **MusicBrainz core metadata**: CC0 1.0 Universal (Public Domain).
- **Text encoder (`vibe_encoder_int8.onnx`)**: INT8 quantization of [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (MIT License).
- **Bundle weights & artifacts**: MIT License.
