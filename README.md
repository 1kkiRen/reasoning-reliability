# Reasoning Reliability for Math LLMs

Пайплайн для оценки надёжности uncertainty estimation (UE) на математических датасетах.

Проект запускает модели на GSM8K, MATH500, OmniMath, Putnam-AXIOM и русскоязычных вариантах, извлекает финальные ответы, считает качество и проверяет, насколько UE-оценщики помогают находить ненадёжные генерации.

## Что Делает Репозиторий

| Этап | Скрипт | Выход |
|---|---|---|
| Генерация | `generate.py` | `generations.json`, `.attn.npz`, `.log` |
| Оценка сохранённых генераций | `evaluate.py` | таблица метрик, `ue_scores.parquet` |
| Монолитный запуск | `run_and_evaluate.py` | таблица метрик, `ue_scores.parquet` |

Основной рекомендуемый режим: сначала `generate.py`, затем `evaluate.py`. Так генерации можно переоценивать разными метриками без повторного инференса.

## Структура

| Путь | Назначение |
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
- выбор подмножества примеров: `selection`;
- dataset-level overrides для модели, например `max_tokens`.

Поддерживаемые `gold_parser`:

- `identity` — взять значение из `gold_col` как есть;
- `gsm8k_hash` — извлечь ответ после `####`;
- `boxed` — извлечь финальный `\boxed{...}` из `gold_col`.

Текущие конфиги включают `gsm8k`, `ru_gsm8k`, `math500`, `ru_math500`, `ru_alpaca`, `omnimath`, `putnam_axiom_v1`, `putnam_axiom_v2`.

Для Putnam-AXIOM оба конфига используют split `full_eval`; `v1` берёт вопрос из `problem`, `v2` из `original_problem`, а gold answer извлекается из `solution` через `boxed`.

Конфиг `omnimath` использует первые 1000 примеров split `test`. Конфиг `ru_omnimath` загружает локально сохранённый перевод тех же 1000 примеров.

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

1. Откройте репозиторий в VS Code.
2. Выберите **Reopen in Container**.
3. Запускайте команды из терминала контейнера.

Devcontainer устанавливает зависимости из `.devcontainer/requirements-dev.txt` и `lm-polygraph/requirements.txt`. В Dockerfile отдельно закреплён `torch==2.9.1` под CUDA 13, поэтому requirements lm-polygraph устанавливаются без `--ignore-installed`, чтобы не заменить CUDA wheel.

## Типовой Запуск

### 1. Генерация

```bash
python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --output results/qwen2_5_math_1_5b/gsm8k/generations.json
```

`generate.py` всегда вызывает `generate_batch(..., collect_attention=True)`. Помимо текста и log-probs сохраняются token ids и `.attn.npz` с компактными attention-диагоналями для AttentionScore, если модель/attention backend их вернули. Сид берётся из `--seed` или runtime-конфига и записывается в metadata выходного JSON.

### 2. Оценка

```bash
python evaluate.py \
  --generations results/qwen2_5_math_1_5b/gsm8k/generations.json \
  --model-config qwen2_5_math_1_5b \
  --quality-metric accuracy \
  --p-true-source both \
  --p-true-batch-size 1 \
  --output results/qwen2_5_math_1_5b/gsm8k/metrics.md
```

`evaluate.py` автоматически считает доступные оценщики: `perplexity`, `maxprob`, `attention_score` при наличии `.attn.npz`, и `p_true`, если указан `--model` или `--model-config`.

### 3. Монолитный запуск

```bash
python run_and_evaluate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --ue-estimators perplexity,maxprob,attention_score,p_true \
  --p-true-source both \
  --p-true-batch-size 1 \
  --collect-attention \
  --output results/qwen2_5_math_1_5b/gsm8k/metrics.md
```

`run_and_evaluate.py` оставлен для сценариев, где нужно сгенерировать и оценить всё в одном процессе. Для воспроизводимых экспериментов удобнее разделённый режим `generate.py` + `evaluate.py`.

## UE-Оценщики

| Оценщик | Нужна модель во время `evaluate.py` | Данные |
|---|---|---|
| `perplexity` | Нет | `greedy_log_likelihoods` из JSON |
| `maxprob` | Нет | `greedy_log_likelihoods` из JSON |
| `attention_score` | Нет | `.attn.npz` рядом с JSON |
| `p_true` | Да | Загружает whitebox-модель и использует `PromptCalculator` |

Режимы `P(True)`:

- `final` — оценивать извлечённый финальный ответ;
- `full` — оценивать полный сгенерированный текст;
- `both` — посчитать оба варианта отдельными строками.

## AttentionScore

`generate.py` сохраняет только generated-token диагональ выбранного attention-блока: `(1, heads, gen_len)`. Этого достаточно для вычисления `AttentionScore`, потому что формула использует только диагональные элементы. Сбор attention выполняется отдельным teacher-forced forward pass по фактическим token ids `prompt_ids + generated_token_ids`, а не по повторно токенизированной строке.

## Метрики Качества

- `accuracy` — строгий exact match финального ответа;
- `bertscore` — семантическая близость;
- `f1` — token-overlap F1 по извлечённым финальным ответам, включая явную обработку пустых ответов.

## Артефакты

| Файл | Содержимое |
|---|---|
| `generations.json` | `preds`, `golds`, `raw_texts`, `log_likelihoods`, `all_prompts`, `all_greedy_tokens`, metadata (`seed`, `deterministic_algorithms`, `attention_format`) |
| `generations.attn.npz` | Компактные attention-диагонали по валидным примерам, `_index`, `_total`, `_format` |
| `generations.log` | DEBUG-лог генерации |
| `metrics.md` или stdout | Итоговая таблица метрик |
| `ue_scores.parquet` | Per-sample UE scores, `is_finite`, `used_in_metrics`, metadata |

## Замечания

- `P(True)` требует, чтобы строка `"True"` токенизировалась в один ожидаемый токен для выбранной модели.
- Невалидные значения `P(True)` (`NaN`/`Inf`) исключаются из агрегированных метрик, но сохраняются в `ue_scores.parquet`.
- Безопасное значение `--p-true-batch-size` по умолчанию: `1`.
- Если `.attn.npz` отсутствует или пустой, `attention_score` пропускается.
- `evaluate.py` по умолчанию использует `seed` из metadata файла генераций; `--seed` позволяет переопределить его для детерминированной оценки и `P(True)`.
