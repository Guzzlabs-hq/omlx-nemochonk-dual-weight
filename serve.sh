#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serving launcher for NemoChonk-Nano-95B-A7B-Derisked (MLX MXFP4-MXFP8-MTP)
# Target: Apple Silicon M5 Ultra 96 GB+ running jundot/omlx PR #6564 (092a1117) + mlx 0.32.5
# Profile: C5a -- MTP d=1 + Dual-Weight MXFP4 Decode (T <= 4, original MXFP8 prefill untouched)
#          + draft-only MTP dense MXFP4. Active decode: 5.305 -> 3.594 GB/tok (-32.3%).
set -euo pipefail

BASE_PATH="${OMLX_BASE_PATH:-$HOME/.omlx/nemochonk-95b}"
MODEL_DIR="${OMLX_MODEL_DIR:-$BASE_PATH/models}"
CACHE_DIR="${OMLX_CACHE_DIR:-$BASE_PATH/paged-cache}"
WEIGHTS_SRC="${WEIGHTS_SRC:?Set WEIGHTS_SRC to the local NemoChonk MLX model directory}"
OMLX_BIN="${OMLX_BIN:-$(command -v omlx || true)}"
: "${OMLX_BIN:?Set OMLX_BIN to the omlx binary inside your PR #6564 venv or add it to PATH}"

if [[ ! -d "$WEIGHTS_SRC" ]]; then
  echo "ERROR: WEIGHTS_SRC directory does not exist: $WEIGHTS_SRC" >&2
  exit 1
fi
WEIGHTS_SRC_ABS="$(cd "$WEIGHTS_SRC" && pwd -P)"
if [[ ! -f "$WEIGHTS_SRC_ABS/config.json" ]]; then
  echo "ERROR: WEIGHTS_SRC does not contain config.json: $WEIGHTS_SRC_ABS" >&2
  exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8131}"
MEMORY_GUARD_GB="${MEMORY_GUARD_GB:-68}"
# Default concurrency is 1 to avoid the known jundot/omlx PR #6564 mixed-length
# sparse-attention batching bug. Only raise MAX_CONCURRENCY after porting that fix.
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
OVERWRITE_MODEL_SETTINGS="${OVERWRITE_MODEL_SETTINGS:-0}"

mkdir -p "$BASE_PATH" "$MODEL_DIR" "$CACHE_DIR"

MODEL_LINK="$MODEL_DIR/nemochonk-nano-95b-derisked"
if [[ -e "$MODEL_LINK" && ! -L "$MODEL_LINK" ]]; then
  echo "ERROR: $MODEL_LINK exists and is not a symlink; refusing to replace it." >&2
  exit 1
fi
ln -sfn "$WEIGHTS_SRC_ABS" "$MODEL_LINK"

SETTINGS_FILE="$BASE_PATH/model_settings.json"
if [[ -f "$SETTINGS_FILE" && "$OVERWRITE_MODEL_SETTINGS" != "1" ]]; then
  echo "INFO: Keeping existing $SETTINGS_FILE (set OVERWRITE_MODEL_SETTINGS=1 to replace)." >&2
else
  cat > "$SETTINGS_FILE" << 'JSON'
{
  "version": 4,
  "models": {
    "nemochonk-nano-95b-derisked": {
      "mtp_enabled": true,
      "mtp_fixed_depth": 1,
      "is_default": true
    }
  }
}
JSON
fi

# Full-backbone dual-weight MXFP4 decode (requires patches/omlx-nemochonk-dual-weight-mxfp4.patch)
export NC_GDP_DECODE_MXFP4="${NC_GDP_DECODE_MXFP4:-1}"
export NC_GDP_MXFP4_MAX_T="${NC_GDP_MXFP4_MAX_T:-4}"
export NC_FFN_DECODE_MXFP4="${NC_FFN_DECODE_MXFP4:-1}"
export NC_DSA_DECODE_MXFP4="${NC_DSA_DECODE_MXFP4:-1}"
export NC_LATENT_DECODE_MXFP4="${NC_LATENT_DECODE_MXFP4:-1}"
export NC_MTP_DENSE_MXFP4="${NC_MTP_DENSE_MXFP4:-1}"

exec "$OMLX_BIN" serve \
  --model-dir "$MODEL_DIR" \
  --base-path "$BASE_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --no-hf-cache \
  --headless \
  --max-concurrent-requests "$MAX_CONCURRENCY" \
  --memory-guard-gb "$MEMORY_GUARD_GB" \
  --paged-ssd-cache-dir "$CACHE_DIR" \
  --paged-ssd-cache-max-size 20GB \
  --hot-cache-max-size 2GB \
  --initial-cache-blocks 128
