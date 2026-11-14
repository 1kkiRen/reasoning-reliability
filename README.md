# Reasoning Reliability for Math LLMs

Пайплайн для оценки надёжности uncertainty estimation (UE) на математических датасетах.

Проект запускает модели на GSM8K, MATH500, OmniMath, Putnam-AXIOM и русскоязычных вариантах, извлекает финальные ответы, считает качество и проверяет, насколько UE-оценщики помогают находить ненадёжные генерации.

## Что Делает Репозиторий

| Этап | Скрипт | Выход |
|---|---|---|
| Генерация | `generate.py` | `generations.json`, `.attn.npz`, `.log`, `.inputs.json/.md` |
| Оценка сохранённых генераций | `evaluate.py` | таблица метрик, `ue_scores.parquet` |

Основной режим работы: сначала `generate.py`, затем `evaluate.py`. Так генерации можно переоценивать разными метриками без повторного инференса.

## Структура

| Путь | Назначение |
|---|---|
| `configs/` | YAML-конфиги датасетов, моделей, промптов и runtime |
| `src/generation.py` | Генерация, сбор token log-probs, компактных attention-диагоналей |
| `src/attention_score_compat.py` | Локальный AttentionScore, совместимый с lm-polygraph и компактным attention-форматом |
| `src/ue_estimators.py` | Единая обвязка UE-оценщиков |
| `src/metrics/` | Accuracy/BERTScore/F1, AUROC, PRR, ECE |
| `scripts/run_all.sh` | Batch-запуск `generate.py` + `evaluate.py` |
| `scripts/translate_datasets.py` | Перевод датасетов в локальные русскоязычные артефакты |
| `results/<model>/<dataset>/...` | Артефакты экспериментов |
| `lm-polygraph/` | Submodule с используемыми оценщиками и метриками |

## Датасеты

Конфиги лежат в `configs/dataset/` и задают:

- источник Hugging Face: `hf_path`, опционально `hf_config`, `split`, `data_files`, `data_dir`, `trust_remote_code`;
- локальный источник: `load_from_disk: true` и `disk_path` для артефактов `datasets.save_to_disk`;
- колонки входа: `question_col`, опционально `input_col`;
- извлечение эталонного ответа: `gold_col`, `gold_parser`;
- опциональную выборку: `selection.type: random_subset`, `selection.size`, `selection.preserve_order`;
- dataset-level overrides для модели, например `max_tokens`.

Поддерживаемые `gold_parser`:

- `identity` — взять значение из `gold_col` как есть;
- `gsm8k_hash` — извлечь ответ после `####`;
- `boxed` — извлечь финальный `\boxed{...}` из `gold_col`.

Текущие конфиги включают `gsm8k`, `ru_gsm8k`, `math500`, `ru_math500`, `ru_alpaca`, `omnimath`, `ru_omnimath`, `putnam_axiom_v1`, `putnam_axiom_v2`, `ru_putnam_axiom_v1`, `ru_putnam_axiom_v2`.

Если в конфиге задана `selection`, `generate.py` применяет её до `--limit` и сохраняет исходные индексы в `source_indices`, а параметры выборки — в `metadata.dataset_selection`.

Для Putnam-AXIOM оба конфига используют split `full_eval`; `v1` берёт вопрос из `problem`, `v2` из `original_problem`, а gold answer извлекается из `solution` через `boxed`.

## Перевод Датасетов На Русский

Для OmniMath и Putnam-AXIOM добавлен локальный пайплайн перевода через vLLM:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_translate_datasets.sh \
  --batch-size 4
```

Wrapper `scripts/run_translate_datasets.sh` сейчас запускает перевод `omnimath` с `--limit 1000` моделью `Qwen/Qwen3.6-27B`. Сам `scripts/translate_datasets.py` умеет переводить `putnam_axiom_v1`, `putnam_axiom_v2` и `omnimath` через `--datasets`. Скрипт сохраняет локальные `datasets.DatasetDict` артефакты в `data/translated/ru_*`, ведёт JSONL-кэш в `data/translated/.cache/` и создаёт/обновляет конфиги `ru_*`, если включён `--write-configs`.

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

Devcontainer устанавливает зависимости из `.devcontainer/requirements-dev.txt` и `lm-polygraph/requirements.txt`. Dockerfile сохраняет версии `torch`, `torchaudio` и `torchvision` из базового образа `vllm/vllm-openai`, потому что бинарные расширения vLLM должны совпадать с установленным PyTorch/CUDA stack.

## Типовой Запуск

### 1. Генерация

```bash
python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --output results/qwen2_5_math_1_5b/gsm8k/generations.json
```

В режиме `--generation-backend auto` 8-bit модели генерируются через Transformers, остальные — через двухфазный путь vLLM decode + Transformers scoring/attention. Помимо текста и log-probs сохраняются token ids и `.attn.npz` с компактными attention-диагоналями для AttentionScore, если модель/attention backend их вернули. Сид берётся из `--seed` или runtime-конфига и записывается в metadata выходного JSON.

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

## UE-Оценщики

| Оценщик | Нужна модель во время `evaluate.py` | Данные |
|---|---|---|
| `perplexity` | Нет | `log_likelihoods` из JSON |
| `maxprob` | Нет | `log_likelihoods` из JSON |
| `attention_score` | Нет | `.attn.npz` рядом с JSON |
| `p_true` | Да | Загружает whitebox-модель и использует `PromptCalculator` |
| `answer_length` | Нет | Число токенов ответа; базовая линия для остальных оценщиков |

Режимы `P(True)`:

- `final` — оценивать извлечённый финальный ответ;
- `full` — оценивать полный сгенерированный текст;
- `both` — посчитать оба варианта отдельными строками.

## AttentionScore

Оценка — отрицательное среднее `log(a + 1e-12)` по токенам каждой головы, затем по головам. Нормализация по числу токенов убирает механический рост суммы с длиной генерации; большее значение означает большую неопределённость.

`generate.py` сохраняет только generated-token диагональ выбранного attention-блока: `(1, heads, gen_len)`. Этого достаточно для вычисления `AttentionScore`, потому что формула использует только диагональные элементы. Сбор attention выполняется отдельным teacher-forced forward pass по фактическим token ids `prompt_ids + generated_token_ids`, а не по повторно токенизированной строке.

## Метрики Качества

- `accuracy` — строгий exact match финального ответа;
- `math` — сверка по значению через sympy: `5/9` и `\frac{5}{9}`, `0.09` и `9/100`, корни в любом порядке;
- `bertscore` — семантическая близость: компонент **F1** из `(Precision, Recall, F1)` BERTScore;
- `f1` — token-overlap F1 по извлечённым финальным ответам; токенизация учитывает Unicode-слова, включая кириллицу, числа и символы, с явной обработкой пустых ответов.

Ответ без `\boxed{}` обычно означает обрезку по `max_tokens`. Такие примеры ошибочны тривиально,
и AUROC на них показывает длину генерации. `--exclude-empty-answers` убирает их из AUROC/PRR/ECE,
`--auroc-bootstrap 2000` добавляет 95%-интервал AUROC. Оценщик стоит считать полезным,
если он обходит `AnswerLength`.

Результаты, рассчитанные до нормализации AttentionScore и исправлений BERTScore-F1/кириллического F1, нужно пересчитать через `evaluate.py` по сохранённым генерациям и attention. Исторические таблицы в `results/` автоматически не обновляются.

## Артефакты

| Файл | Содержимое |
|---|---|
| `generations.json` | `version`, `preds`, `golds`, `raw_texts`, `log_likelihoods`, `all_prompts`, `all_greedy_tokens`, `source_indices`, metadata (`seed`, `deterministic_algorithms`, `attention_format`, `dataset_selection`) |
| `generations.attn.npz` | Компактные attention-диагонали по валидным примерам, `_index`, `_total`, `_format` |
| `generations.log` | DEBUG-лог генерации |
| `metrics.md` или stdout | Итоговая таблица метрик |
| `ue_scores.parquet` | Per-sample UE scores: `model`, `dataset`, `estimator`, `ue_name`, `p_true_source`, `sample_idx`, `ue_score`, `is_finite`, `used_in_metrics` |

## Входная выборка рядом с результатами

Начиная с интеграционного компонента 1.0.30, `generate.py` сохраняет выбранные задачи до загрузки токенизатора и модели. Для `--output results/run/generations.json` создаются `generations.inputs.json` (исходные строки, эталоны, промпты и индексы) и `generations.inputs.md` (читаемые вопросы и ответы). В снимок попадает выборка после `selection` и `--limit`, в порядке итоговых генераций; промпты записываются до chat template. Поэтому снимок может существовать даже при последующей ошибке загрузки модели. Сам `package/` остаётся локальным и не включается в Git.

Интеграционный компонент 1.0.31 использует тот же расчётный код с PR №15:
`math`, фильтр пустых ответов, `AnswerLength` и bootstrap AUROC. Пересборка 1.0.31 также включает нормализацию AttentionScore по токенам, BERTScore-F1 и Unicode-токенизацию F1. В интерфейсе
платформы можно выбрать `quality_metric=math`; по умолчанию используются
`quality_metric=accuracy`, `exclude_empty_answers=false`, `auroc_bootstrap=0`. Фильтр влияет только на UE-метрики;
`Accuracy` и `MeanQuality` сохраняют полную выборку. Положительное число
`auroc_bootstrap` включает 95%-интервал AUROC, для `AnswerLength` ECE не считается.
Платформенные обёртки и манифесты пакета для обычного запуска CLI не нужны.
Подробности параметров и ограничений приведены в
[описании запуска и оценки](docs/run_and_eval_explanation.md).

Локальный образ: `reasoning-reliability:v1.0.31-vllm`; архив:
`package/docker/reasoning-reliability-image-v1.0.31.tar` с контрольными суммами
`.sha256` и `.sha512`. Ревизия общего кода —
`bf1b34d744339e6b32bbd85e701b831c647410ce` (исправления метрик); файл
`package/source-manifest.json` содержит SHA-256 исходников после нормализации
CRLF в LF. SDK и зависимости унаследованы от 1.0.30. Сборка и проверки локального
образа выполняются отдельно от импорта пакета и запуска полной модели на GPU стенда.

## Замечания

- `P(True)` требует, чтобы строка `"True"` токенизировалась в один ожидаемый токен для выбранной модели.
- Невалидные значения `P(True)` (`NaN`/`Inf`) исключаются из агрегированных метрик, но сохраняются в `ue_scores.parquet`.
- Безопасное значение `--p-true-batch-size` по умолчанию: `1`.
- Если `.attn.npz` отсутствует или пустой, `attention_score` пропускается.
- `evaluate.py` по умолчанию использует `seed` из metadata файла генераций; `--seed` позволяет переопределить его для детерминированной оценки и `P(True)`.


## Gemma 4 и запуск на gpu15

Расчётный код `generate.py`, `evaluate.py`, `src/`, `configs/` и
журналирование синхронизированы с локальным компонентом 1.0.31;
используется тот же lm-polygraph с локальным патчем. Платформенные
entrypoint-обёртки и манифесты остаются в `package/`.

Конфигурация `gemma4_26b_a4b_it` использует
`google/gemma-4-26B-A4B-it` в BF16, контекст vLLM 8192 токена и текстовые
входы. Для attention поддерживается вложенный декодер Gemma 4.
`gemma_math` задаёт пошаговое решение с финальным ответом в `\boxed{}`.

Внешний submodule lm-polygraph использует локальный патч из компонента:
импорты необязательных sentence-transformers доступны только при установке
этой зависимости. После свежего клонирования подготовьте submodule один раз:

```bash
git submodule update --init --recursive
git -C lm-polygraph apply ../patches/lm-polygraph-optional-dependencies.patch
```

В текущем рабочем каталоге и на gpu15 патч уже применён.

Для отдельного Python 3.12 venv:

```bash
python3 -m venv .venv-gemma4
.venv-gemma4/bin/python -m pip install -r requirements-gpu.txt
CUDA_VISIBLE_DEVICES=2 HF_HOME=/models/hf_cache \
  bash scripts/run_gemma4_gsm8k.sh
```

На gpu15 отсутствуют системные заголовки Python. Для Triton пакет
`libpython3.12-dev` извлечён без установки в `.venv-gemma4/dev-headers`;
скрипт автоматически добавляет эти заголовки в `CPATH`. На другом сервере
нужны заголовки, соответствующие Python выбранного venv. Компилятор CUDA
13 устанавливается в venv через pip; скрипт задаёт `CUDA_HOME` для
FlashInfer из `site-packages/nvidia/cu13`.

Номер GPU выбирайте по текущей занятости. На gpu15 проект находится в
`/cephfs/home/ikkiren/reasoning-reliability`. Модель должна уже находиться
в Hugging Face-кэше `/models/hf_cache/hub`; скрипт проверяет её локальный
снимок и фиксирует ревизию в `environment.json`.

Скрипт запускает полный test split GSM8K (1319 задач), seed 42, greedy
генерацию до 512 новых токенов, затем perplexity, maxprob, AttentionScore,
P(True) для финального ответа и полного решения. В таблице сохраняются
Accuracy, AUROC, PRR и ECE. Эти параметры соответствуют конфигурации
компонента; ответы, не завершённые за 512 токенов, могут ухудшить accuracy.

Артефакты создаются в отдельном каталоге
`results/gemma4_26b_a4b_it/gsm8k/<UTC timestamp>/`. Кроме генераций,
attention и метрик сохраняются `run.log`, `progress.json`, версии пакетов,
время старта/окончания и `exit_code`. После оценки скрипт проверяет
полноту attention и конечность всех пяти UE-оценок. Для фонового запуска:

```bash
CUDA_VISIBLE_DEVICES=2 HF_HOME=/models/hf_cache \
  nohup bash scripts/run_gemma4_gsm8k.sh > launch.log 2>&1 < /dev/null &
```
