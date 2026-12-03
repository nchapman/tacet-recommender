#!/usr/bin/env bash
# Download a prebuilt Tacet Recommender 0.8.4 bundle from Hugging Face.
#
# Usage:
#   ./scripts/download-bundle.sh [mini|lite|full] [dest_dir]
#
# Environment variables:
#   TACET_HF_REPO  Hugging Face repo id (default: nchapman/tacet-recommender-0.8.4)
#   HF_TOKEN       Optional Hugging Face token (only needed for private/gated repos)
set -euo pipefail

VARIANT="${1:-lite}"
REPO="${TACET_HF_REPO:-nchapman/tacet-recommender-0.8.4}"

case "$VARIANT" in
  mini)
    SUBDIR="0.8.4-mini"
    DEFAULT_DEST="./bundles/0.8.4-mini"
    ;;
  lite)
    SUBDIR="0.8.4-lite"
    DEFAULT_DEST="./bundles/0.8.4-lite"
    ;;
  full)
    SUBDIR="0.8.4-full"
    DEFAULT_DEST="./bundles/0.8.4-full"
    ;;
  -h|--help)
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  *)
    echo "Unknown bundle variant: '$VARIANT' (expected 'mini', 'lite', or 'full')" >&2
    exit 1
    ;;
esac

DEST="${2:-$DEFAULT_DEST}"
mkdir -p "$DEST"

echo "Downloading $SUBDIR from https://huggingface.co/$REPO -> $DEST"

# Prefer huggingface-cli / hf if installed (faster parallel resume + HF cache),
# otherwise fall back to pure curl (zero Python required).
if command -v hf >/dev/null 2>&1; then
  hf download "$REPO" --include "$SUBDIR/**" --local-dir "$DEST/.hf_tmp"
  rm -rf "$DEST/model"
  mv "$DEST/.hf_tmp/$SUBDIR/model" "$DEST/model"
  rm -rf "$DEST/.hf_tmp"
  echo "Done! Start server with:"
  echo "  tacet-rec-server --bundle $DEST --bind 0.0.0.0:8080"
  exit 0
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO" --include "$SUBDIR/**" --local-dir "$DEST/.hf_tmp"
  rm -rf "$DEST/model"
  mv "$DEST/.hf_tmp/$SUBDIR/model" "$DEST/model"
  rm -rf "$DEST/.hf_tmp"
  echo "Done! Start server with:"
  echo "  tacet-rec-server --bundle $DEST --bind 0.0.0.0:8080"
  exit 0
fi

# Pure curl fallback
COMMON_FILES=(
  "model/model_meta.json"
  "model/metadata.sqlite"
  "model/artist_graph.json"
  "model/rht_signs.npy"
  "model/track_ids.json"
  "model/album_ids.json"
  "model/album_lp_ids.json"
  "model/artist_ids.json"
  "model/genre_ids.json"
  "model/genre_embeddings.npy"
  "model/tracks_b1.usearch"
  "model/albums_lp_b1.usearch"
  "model/artists_b1.usearch"
  "model/vibe_encoder_int8.onnx"
  "model/vibe_head.onnx"
  "model/tokenizer/tokenizer.json"
  "model/tokenizer/tokenizer_config.json"
  "model/acarec_audio.onnx"
  "model/acarec_meta.json"
)

if [ "$VARIANT" = "lite" ] || [ "$VARIANT" = "mini" ]; then
  VARIANT_FILES=(
    "model/track_embeddings_nf4.npy"
    "model/album_embeddings_nf4.npy"
    "model/artist_embeddings_nf4.npy"
  )
else
  VARIANT_FILES=(
    "model/track_embeddings_i8.npy"
    "model/track_scales.npy"
    "model/album_embeddings_i8.npy"
    "model/album_scales.npy"
    "model/artist_embeddings_i8.npy"
    "model/artist_scales.npy"
  )
fi

BASE_URL="https://huggingface.co/${REPO}/resolve/main/${SUBDIR}"
AUTH_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

for rel in "${COMMON_FILES[@]}" "${VARIANT_FILES[@]}"; do
  out="$DEST/$rel"
  mkdir -p "$(dirname "$out")"
  echo "  -> $rel"
  curl -fL --retry 3 --retry-delay 2 -C - "${AUTH_ARGS[@]}" -o "$out" "${BASE_URL}/${rel}"
done

echo ""
echo "Done! Start server with:"
echo "  tacet-rec-server --bundle $DEST --bind 0.0.0.0:8080"
