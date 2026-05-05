#!/usr/bin/env bash
# Run from the workspace root: bash scripts/run_translate_datasets.sh

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"

python3 scripts/translate_datasets.py \
  --datasets omnimath \
  --output-root data/translated \
  --limit 1000 \
  "$@"
