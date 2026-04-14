# Reasoning Reliability for Math LLMs

Evaluation pipeline for uncertainty estimation (UE) reliability on math reasoning datasets.

The project runs models on datasets like **GSM8K**, **MATH500**, **OmniMath**, and **Putnam-AXIOM**, extracts final answers, computes quality, and evaluates whether UE estimators identify unreliable generations.

## What This Repo Does

| Stage | Script | Output |
|---|---|---|
| Generation only | `generate.py` | `generations.json` (+ optional `.attn.npz`) |
| Evaluation only | `evaluate.py` | metrics table + `ue_scores.parquet` |
| One-shot pipeline | `run_and_evaluate.py` | table + `ue_scores.parquet` |

## Repository Layout

| Path | Purpose |
|---|---|
| `configs/` | YAML configs for dataset/model/prompt/runtime |
| `src/` | Core logic (generation helpers, parsing, UE wiring, metrics) |
| `scripts/run_all.sh` | Batch multi-run orchestration |
| `scripts/run_eval.sh` | Evaluation orchestration |
| `results/<model>/<dataset>/...` | Experiment artifacts |
| `lm-polygraph/` | Local dependency used for selected estimators/metrics |

## Dataset Configs

Dataset definitions live in `configs/dataset/` and declare:

- Hugging Face source: `hf_path`, optional `hf_config`, `split`
- prompt input columns: `question_col`, optional `input_col`
- gold-answer extraction: `gold_col`, `gold_parser`

Supported `gold_parser` modes:

- `identity` — use the configured gold column as-is
- `gsm8k_hash` — extract the final answer after `####`
- `boxed` — extract the final `\boxed{...}` span from the configured gold column

Current dataset configs include:

- `gsm8k`, `ru_gsm8k`
- `math500`, `ru_math500`
- `ru_alpaca`
- `omnimath`
- `putnam_axiom_v1`
- `putnam_axiom_v2`

For `Putnam-AXIOM`, both configs use the `full_eval` split:

- `putnam_axiom_v1` uses `problem`
- `putnam_axiom_v2` uses `original_problem`
- both parse the gold answer from `solution` via `gold_parser: boxed`

## Quick Start (.devcontainer)

1. Open the repo in VS Code.
2. Select **Reopen in Container**.
3. Run from the container terminal.

The devcontainer installs dependencies from `.devcontainer/requirements-dev.txt`.

## Typical Commands

### 1) Generate

```bash
python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --output results/qwen2_5_math_1_5b/gsm8k/generations.json
```

### 2) Evaluate saved generations

```bash
python evaluate.py \
  --generations results/qwen2_5_math_1_5b/gsm8k/generations.json \
  --model-config qwen2_5_math_1_5b \
  --quality-metric accuracy \
  --p-true-source both \
  --p-true-batch-size 1 \
  --output results/qwen2_5_math_1_5b/gsm8k/metrics.md
```

### 3) One-shot run (generate + evaluate)

```bash
python run_and_evaluate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --ue-estimators perplexity,maxprob,attention_score,p_true \
  --p-true-source both \
  --p-true-batch-size 1 \
  --output results/qwen2_5_math_1_5b/gsm8k/metrics.md
```

## UE Estimators Used

| Estimator | Requires model at eval time | Notes |
|---|---|---|
| `perplexity` | No | From saved token log-likelihoods |
| `maxprob` | No | Maximum sequence probability |
| `attention_score` | No (if attention saved) | Needs attention maps from generation |
| `p_true` | Yes | Uses PromptCalculator with configurable source |

`P(True)` source modes:
- `final`: score from extracted final answer
- `full`: score from full generated solution
- `both`: evaluate both and report as separate estimators

## Quality Metrics

- `accuracy` (exact final-answer match)
- `bertscore` (semantic similarity; can be softer than exact math correctness)
- `f1` (token-overlap F1 on extracted final answers; includes explicit empty-answer handling)

## Saved Artifacts

| File | Meaning |
|---|---|
| `generations.json` | preds, golds, raw_texts, log-likelihoods, prompts, metadata |
| `*.attn.npz` | attention arrays (if collected) |
| `metrics.md` / stdout | aggregate metrics table |
| `ue_scores.parquet` | per-sample UE values with metadata and `used_in_metrics` flag |

## Notes

- `P(True)` uses tokenizer-level scoring for the token "True" and requires tokenizer compatibility.
- Non-finite `P(True)` values (NaN/Inf) are excluded from metric aggregation, logged, and preserved in `ue_scores.parquet`.
- Default `--p-true-batch-size` is `1` (safe VRAM default).
