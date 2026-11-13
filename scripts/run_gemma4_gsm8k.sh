#!/usr/bin/env bash
# Run the full GSM8K test split with the component's Gemma configuration.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to an available GPU first}"
PYTHON=${PYTHON:-"$ROOT/.venv-gemma4/bin/python"}
export PATH="$(dirname "$PYTHON"):$PATH"
DEV_HEADERS="$(dirname "$PYTHON")/../dev-headers/usr/include"
if [[ -f "$DEV_HEADERS/python3.12/Python.h" ]]; then
  export CPATH="$DEV_HEADERS:$DEV_HEADERS/python3.12${CPATH:+:$CPATH}"
fi
CUDA_TOOLKIT="$(dirname "$PYTHON")/../lib/python3.12/site-packages/nvidia/cu13"
if [[ -x "$CUDA_TOOLKIT/bin/nvcc" ]]; then
  # pip's CUDA wheels use lib/; FlashInfer expects the toolkit's lib64/ layout.
  if [[ ! -e "$CUDA_TOOLKIT/lib64" && -d "$CUDA_TOOLKIT/lib" ]]; then
    ln -s lib "$CUDA_TOOLKIT/lib64"
  fi
  if [[ ! -e "$CUDA_TOOLKIT/lib/libcudart.so" && -f "$CUDA_TOOLKIT/lib/libcudart.so.13" ]]; then
    ln -s libcudart.so.13 "$CUDA_TOOLKIT/lib/libcudart.so"
  fi
  export CUDA_HOME=${CUDA_HOME:-"$CUDA_TOOLKIT"}
  export PATH="$CUDA_HOME/bin:$PATH"
fi
OUT=${1:-"$ROOT/results/gemma4_26b_a4b_it/gsm8k/$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export HF_HOME=${HF_HOME:-/models/hf_cache}
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"$ROOT/.cache/huggingface/datasets"}
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MAX_JOBS=${MAX_JOBS:-8}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export RUN_ID=${RUN_ID:-"gemma4-gsm8k-$(basename "$OUT")"}
exec >> "$OUT/run.log" 2>&1
trap 'rc=$?; echo "$rc" > "$OUT/exit_code"; date -u +%FT%TZ > "$OUT/finished_at"' EXIT
date -u +%FT%TZ > "$OUT/started_at"
echo "host=$(hostname) pid=$$ CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv
"$PYTHON" -m pip freeze > "$OUT/requirements.freeze.txt"
"$PYTHON" - <<'PY' > "$OUT/environment.json"
import json, os, platform, torch, transformers, vllm
from huggingface_hub import snapshot_download
snapshot = snapshot_download('google/gemma-4-26B-A4B-it', local_files_only=True)
print(json.dumps(dict(host=platform.node(), python=platform.python_version(),
    torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__,
    cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], model_snapshot=snapshot,
    model_revision=os.path.basename(snapshot)), indent=2))
PY
# Freeze the test split locally before enabling offline model loading.
export INPUT_IN_DATASET="$ROOT/data/gsm8k-test"
"$PYTHON" - <<'PY'
import os
from pathlib import Path
from datasets import load_dataset, load_from_disk
path = Path(os.environ['INPUT_IN_DATASET'])
if not path.exists():
    load_dataset('openai/gsm8k', 'main', split='test').save_to_disk(str(path))
dataset = load_from_disk(str(path))
assert len(dataset) == 1319, f'Expected 1319 GSM8K test problems, got {len(dataset)}'
print(f'GSM8K test: {len(dataset)} problems')
PY
export HF_HUB_OFFLINE=1
"$PYTHON" generate.py --dataset gsm8k --model-config gemma4_26b_a4b_it \
  --prompt-config gemma_math --dtype bfloat16 --seed 42 \
  --generation-backend vllm --batch-size 32 \
  --progress-file "$OUT/progress.json" --output "$OUT/generations.json"
"$PYTHON" evaluate.py --generations "$OUT/generations.json" \
  --model-config gemma4_26b_a4b_it --quality-metric accuracy \
  --p-true-source both --p-true-batch-size 1 \
  --progress-file "$OUT/progress.json" \
  --ue-scores-output "$OUT/ue_scores.parquet" --output "$OUT/metrics.md"
"$PYTHON" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
out = Path(sys.argv[1])
data = json.loads((out / 'generations.json').read_text())
assert len(data['preds']) == len(data['golds']) == 1319
with np.load(out / 'generations.attn.npz') as attn:
    assert len(attn['_index']) == 1319, 'Incomplete attention scores'
table = pq.read_table(out / 'ue_scores.parquet')
rows = table.to_pylist()
expected = {'perplexity', 'maxprob', 'attention_score', 'p_true_final', 'p_true_full', 'answer_length'}
assert {row['ue_name'] for row in rows} == expected
assert len(rows) == 1319 * len(expected)
assert all(row['is_finite'] and row['used_in_metrics'] for row in rows), 'Invalid UE values'
(out / 'progress.json').write_text(json.dumps({'progress': 100, 'message': 'Complete'}))
print((out / 'metrics.md').read_text())
print('Validated: 1319 problems, attention, five UE variants, all scores finite.')
PY
