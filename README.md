# Reasoning Reliability for Math LLMs

Evaluation pipeline for uncertainty estimation (UE) reliability on math reasoning datasets.

The project runs models on datasets like **GSM8K** and **MATH500**, extracts final answers, computes quality, and evaluates whether UE estimators identify unreliable generations.

## What This Repo Does

| Stage | Script | Output |
|---|---|---|
| Generation only | `generate.py` | `generations.json` (+ optional `.attn.npz`) |
| Evaluation only | `evaluate.py` | metrics table + `ue_scores.parquet` |
| One-shot pipeline | `run_and_evaluate.py` | table + `ue_scores.parquet` |

## Repository Layout

| Path | Purpose |
|---|---|
| `configs/` | YAML-конфиги датасетов, моделей, промптов и runtime |
| `src/generation.py` | Генерация, сбор token log-probs, компактных attention-диагоналей |
| `src/attention_score_compat.py` | Локальный AttentionScore, совместимый с lm-polygraph и компактным attention-форматом |
| `src/ue_estimators.py` | Единая обвязка UE-оценщиков |
| `src/metrics/` | Accuracy/BERTScore/F1, AUROC, PRR, ECE |
| `scripts/run_all.sh` | Batch-запуск `generate.py` + `evaluate.py` |
| `scripts/run_eval.sh` | Batch-запуск монолитного `run_and_evaluate.py` |
| `results/<model>/<dataset>/...` | Артефакты экспериментов |
| `lm-polygraph/` | Submodule с используемыми оценщиками и метриками |

## Датасеты

Конфиги лежат в `configs/dataset/` и задают:

- источник Hugging Face: `hf_path`, опционально `hf_config`, `split`;
- колонки входа: `question_col`, опционально `input_col`;
- извлечение эталонного ответа: `gold_col`, `gold_parser`;
- dataset-level overrides для модели, например `max_tokens`.

Поддерживаемые `gold_parser`:

- `identity` — взять значение из `gold_col` как есть;
- `gsm8k_hash` — извлечь ответ после `####`;
- `boxed` — извлечь финальный `\boxed{...}` из `gold_col`.

Текущие конфиги включают `gsm8k`, `ru_gsm8k`, `math500`, `ru_math500`, `ru_alpaca`, `omnimath`, `putnam_axiom_v1`, `putnam_axiom_v2`.

Для Putnam-AXIOM оба конфига используют split `full_eval`; `v1` берёт вопрос из `problem`, `v2` из `original_problem`, а gold answer извлекается из `solution` через `boxed`.

## Перевод Датасетов На Русский

Для OmniMath и Putnam-AXIOM добавлен локальный пайплайн перевода через vLLM:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_translate_datasets.sh \
  --batch-size 4
```

По умолчанию переводятся `putnam_axiom_v1`, `putnam_axiom_v2` и `omnimath` моделью `Qwen/Qwen3.6-27B`. Скрипт сохраняет локальные `datasets.DatasetDict` артефакты в `data/translated/ru_*`, ведёт JSONL-кэш в `data/translated/.cache/` и создаёт/обновляет конфиги `ru_putnam_axiom_v1`, `ru_putnam_axiom_v2`, `ru_omnimath`.

Качество перевода защищается несколькими правилами: LaTeX/формулы временно заменяются плейсхолдерами и восстанавливаются байт-в-байт, непрошедшие проверку поля ретраятся, а единично потерянные плейсхолдеры восстанавливаются по исходному порядку формул. Русские конфиги сохраняют те же `question_col`, `answer_col`, `solution_col`, `gold_col` и `gold_parser`, что и исходные датасеты; отличаются только источник загрузки (`load_from_disk`/`disk_path`) и имя конфига.

После перевода русские датасеты запускаются как обычные конфиги:

```bash
CUDA_VISIBLE_DEVICES=0,1 python generate.py \
  --dataset ru_omnimath \
  --prompt-config ru_qwen_math \
  --model-config qwen2_5_math_7b \
  --output results/qwen2_5_math_7b/ru_omnimath/generations.json
```

Для пробного запуска используйте `--limit`, для перезаписи готового локального датасета — `--overwrite`, для возобновления — просто запустите команду повторно: уже переведённые поля берутся из кэша.

## Devcontainer

1. Откройте репозиторий в VS Code.
2. Выберите **Reopen in Container**.
3. Запускайте команды из терминала контейнера.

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
