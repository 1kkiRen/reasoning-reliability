# Детальная документация: пайплайн генерации и оценки

## Оглавление

1. [Общее описание](#1-общее-описание)
   - [Запуск на платформе A2.Pro](#запуск-на-платформе-a2pro)
2. [Архитектура и структура проекта](#2-архитектура-и-структура-проекта)
   - [Подготовка окружения](#подготовка-окружения)
3. [Плагинная система метрик](#3-плагинная-система-метрик)
4. [Регистрация пакетов lm-polygraph](#4-регистрация-пакетов-lm-polygraph)
5. [Извлечение ответов (`src/answer_utils.py`)](#5-извлечение-ответов-srcanswer_utilspy)
6. [Генерация текста (`src/generation.py`)](#6-генерация-текста-srcgenerationpy)
   - 6.5 [Оценщики неопределённости (`src/ue_estimators.py`)](#65-%D0%BE%D1%86%D0%B5%D0%BD%D1%89%D0%B8%D0%BA%D0%B8-%D0%BD%D0%B5%D0%BE%D0%BF%D1%80%D0%B5%D0%B4%D0%B5%D0%BB%D1%91%D0%BD%D0%BD%D0%BE%D1%81%D1%82%D0%B8-srcue_estimatorspy)
7. [Модули метрик (`src/metrics/`)](#7-модули-метрик-srcmetrics)
8. [Форматирование вывода (`src/formatting.py`)](#8-форматирование-вывода-srcformattingpy)
9. [CLI и точки входа: `generate.py` и `evaluate.py`](#9-cli-и-точки-входа-generatepy-и-evaluatepy)
10. [Интерпретация метрик с примерами](#10-интерпретация-метрик-с-примерами)
11. [Как добавить / убрать метрику](#11-как-добавить--убрать-метрику)
12. [Полный пример запуска и разбор выходных данных](#12-полный-пример-запуска-и-разбор-выходных-данных)

---

## 1. Общее описание

Проект реализует **end-to-end пайплайн** для оценки надёжности рассуждений языковых моделей:

1. Загружает датасет из Hugging Face Hub или локального `datasets.save_to_disk` артефакта.
2. Генерирует ответы модели на математические задачи через Transformers или двухфазный режим vLLM decode + Transformers scoring/attention.
3. Извлекает финальные ответы из `\boxed{}` формата.
4. Вычисляет **качество ответа**: exact match, математическую эквивалентность (`math`), BERTScore или F1.
5. Оценивает **ранжирование и калибровку** неопределённости:
   - **PRR** (Prediction-Rejection Ratio) — область под кривой Prediction-Rejection.
   - **AUROC** — площадь под ROC-кривой для бинарной задачи «правильно/неправильно».
   - **ECE** (Expected Calibration Error) для оценщиков неопределённости:
     - Perplexity
     - MaximumSequenceProbability
     - AttentionScore
     - PTrue
6. Сравнивает оценщики с базовой оценкой по длине генерации (`AnswerLength`), при необходимости исключает пустые финальные ответы и строит bootstrap-интервал AUROC.
7. Выводит таблицу Markdown или LaTeX и сохраняет оценки каждого примера в Parquet.

Генерация и оценка разделены: сохранённые ответы можно оценивать повторно без нового decode. При этом выбор `--quality-metric` задаёт, что считать правильным, а UE-оценщик задаёт, какие ответы считать сомнительными. Это разные части эксперимента.

Метрики реализованы как **подключаемые плагины** с автоматическим обнаружением. Описание ниже учитывает математическую оценку, фильтр пустых ответов и baseline по длине из PR №15.

### Запуск на платформе A2.Pro

Локальный пакет **1.0.34** выполняет генерацию и оценку в одной стадии
`generate_and_evaluate`. Для запуска нужны чекпоинт платформы (`in_model`)
и соответствующая ему конфигурация модели. Пакет публикует снимок входов
(`out_inputs`), генерации (`out_generations`), таблицу метрик (`out_metrics`)
и оценки каждого примера (`out_ue_scores`).

- С версии **1.0.32** русские переводы OmniMath и Putnam-AXIOM v1/v2 встроены
  в образ. При обычном запуске CLI источники задаются конфигами датасетов.
- С версии **1.0.33** можно выбрать один датасет (`dataset_mode=single`)
  или весь русский либо английский набор (`dataset_mode=language_suite`).
  Чекпоинт скачивается один раз. Датасеты обрабатываются последовательно,
  лимит задач применяется к каждому отдельно, а метрики рассчитываются
  по каждому датасету. Лимит `0` означает весь встроенный датасет.
- Версия **1.0.34** сохраняет полное условие задачи из отдельного поля
  `input` при [выборе шаблона промпта](#промпты-с-отдельным-полем-input).

В интерфейсе платформы параметрам `quality_metric`,
`exclude_empty_answers` и `auroc_bootstrap` соответствуют параметры CLI
`--quality-metric`, `--exclude-empty-answers` и `--auroc-bootstrap`.
По умолчанию выбрана `accuracy`, фильтр выключен, число bootstrap-повторов
равно `0`. `AnswerLength` добавляется автоматически.

Платформенное руководство находится в `docs/PIPELINE.md` внутри пакета
и в `package/docs/PIPELINE.md` в локальном проекте.
Каталог `package/` с манифестами, обёртками, SDK и данными поставляется
отдельно и исключён из Git. Образ `reasoning-reliability:v1.0.34-vllm`
собирается на базе `v1.0.33-vllm`. Файл `package/source-manifest.json`
фиксирует ревизию общего кода и SHA-256 файлов. Сборка добавляет к Docker-архиву
файлы `.sha256` и `.sha512`. После сборки пакет импортируют на стенд
и отдельно проверяют запуск с чекпоинтом на GPU.

---

## 2. Архитектура и структура проекта

### Файловая структура

```
generate.py                  ← генерация: auto backend (vLLM или Transformers) + attention/logprobs, сохранение JSON
evaluate.py                  ← оценка: загрузка генераций, UE-оценщики, метрики, таблица

src/                         ← основной пакет библиотеки
  __init__.py
  polygraph_setup.py         ← bootstrap lm-polygraph namespace packages
  config_loader.py           ← загрузка YAML-конфигов
  dataset_loading.py         ← загрузка HF/local datasets по YAML-конфигу
  dataset_selection.py       ← deterministic subset/limit + metadata/source_indices
  answer_utils.py            ← extract_boxed_content(), parse_gold_answer()
  input_snapshot.py          ← снимки выбранных входов до загрузки модели
  math_equivalence.py        ← нормализация и сравнение математических ответов через SymPy
  attention_score_compat.py  ← AttentionScore для полного и компактного attention-формата
  formatting.py              ← render_markdown(), render_latex(), fmt()
  generation.py              ← generate_one(), generate_batch(), BatchResult, attach_attention_maps()
  reproducibility.py         ← seed + deterministic CUDA/PyTorch setup
  ue_estimators.py           ← compute_uncertainty(), ece_metric_for_ue(), ue_requires_whitebox()
  metrics/                   ← плагинная система метрик (авто-обнаружение)
    __init__.py              ← реестр: discover_metrics(), get_metrics(), get_all_columns()
    base.py                  ← MetricContext (общий контекст) + MetricModule (абстрактный класс)
    accuracy.py              ← QualityMetric: exact match/math/BERTScore/F1       [order=0]
    prr.py                   ← PRRMetric: PRR, PRR_norm                           [order=20]
    auroc.py                 ← AUROCMetric: AUROC и bootstrap-интервал           [order=20]
    ece_perplexity.py        ← ECEPerplexityMetric: ECE (Perplexity/MaxProb)       [order=20]
    ece_p_true.py            ← ECEPTrueMetric: ECE (PTrue)                         [order=20]
    ece_attention.py         ← ECEAttentionMetric: ECE (AttentionScore)            [order=20]

configs/                     ← YAML-конфигурации
  dataset/                   ← gsm8k.yaml, math500.yaml, omnimath.yaml, putnam_axiom_v1.yaml, ...
  model/                     ← qwen2_5_math_1_5b.yaml, qwen2_5_math_7b.yaml, ...
  prompt/                    ← qwen_math.yaml
  runtime/                   ← default.yaml
  server/                    ← vllm_local.yaml

scripts/                     ← запускающие скрипты
  run_all.sh                 ← запуск комбинаций из массивов MODELS и DATASETS
  run_gemma4_gsm8k.sh         ← отдельный воспроизводимый запуск Gemma 4 на GSM8K
  translate_datasets.py      ← перевод датасетов в локальные русскоязычные артефакты
  run_translate_datasets.sh  ← wrapper для translate_datasets.py

docs/                        ← документация
  run_and_eval_explanation.md

lm-polygraph/                ← vendored lm-polygraph (submodule)
```

### Подготовка окружения

После клонирования [инициализируйте подмодуль и примените патч](../README.md#подготовка-окружения).
Далее откройте проект в Dev Container или создайте Python-окружение.
Для запуска на Linux с NVIDIA GPU и совместимым драйвером можно использовать
Python 3.12 и зависимости из [requirements-gpu.txt](../requirements-gpu.txt).
Команды выполняются из корня репозитория.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gpu.txt
python generate.py --help
python evaluate.py --help
```

Для квантизации 4-bit или 8-bit дополнительно установите `bitsandbytes`
в это окружение, для `--quality-metric bertscore` — `bert-score`.
`evaluate.py` загружает зависимости lm-polygraph уже при старте.
Если `--help` сообщает об отсутствующем `diskcache`, выполните установку
из `requirements-gpu.txt` тем же интерпретатором, которым запускаете CLI.

### Внешние библиотеки

| Библиотека | Назначение |
|---|---|
| `torch` | Инференс модели, управление GPU |
| `transformers` | Загрузка моделей и токенизаторов (`AutoModelForCausalLM`, `AutoTokenizer`) |
| `datasets` | Загрузка датасетов с HuggingFace Hub |
| `numpy` | Числовые операции |
| `vllm` | Decode при backend `vllm`; импортируется при выборе этого режима |
| `bitsandbytes` | Загрузка моделей с квантизацией 4-bit/8-bit |
| `sympy` | Сравнение математических выражений в режиме `math` |
| `scikit-learn` | AUROC и MinMax-нормализация для ECE в lm-polygraph |
| `pyarrow` | Экспорт per-sample UE в Parquet; при отсутствии экспорт пропускается с предупреждением |
| `bert-score` | Дополнительная зависимость для режима `bertscore` |
| `tqdm` | Прогресс-бар |
| `yaml` (через `config_loader`) | Чтение YAML-конфигов |

### Компоненты lm-polygraph

| Модуль | Класс | Роль |
|---|---|---|
| `estimators.perplexity` | `Perplexity` | Оценщик неопределённости на основе перплексии |
| `estimators.max_probability` | `MaximumSequenceProbability` | Оценщик на основе максимальной вероятности последовательности |
| `estimators.p_true` | `PTrue` | Prompted-оценщик (нужна whitebox-модель) |
| `src.attention_score_compat` | `AttentionScore` | Локальная совместимая версия AttentionScore; поддерживает компактные диагонали attention |
| `generation_metrics.accuracy` | `AccuracyMetric` | Метрика точности (exact match) |
| `src.bert_score_compat` | `BertScoreMetric` | Локальная обёртка BERTScore, выбирающая F1 вместо Precision vendored-версии |
| `stat_calculators.prompt` | `PromptCalculator` | Вычисляет p_true-статистику для whitebox-моделей |
| `ue_metrics.pred_rej_area` | `PredictionRejectionArea` | PRR-метрика |
| `ue_metrics.roc_auc` | `ROCAUC` | AUROC-метрика |
| `ue_metrics.ece` | `ECE` | Expected Calibration Error |
| `ue_metrics.ue_metric` | `get_random_scores`, `normalize_metric` | Нормализация PRR |

### Конфигурационная система

Конфиги загружаются из `configs/` через `src/config_loader.py`:

```
configs/
├── dataset/      # YAML-конфиги датасетов: HF/local source, split, колонки, selection, gold parser
├── model/        # qwen2_5_math_1_5b.yaml — имя модели, dtype, параметры сэмплирования
├── prompt/       # qwen_math.yaml — шаблон промпта с {question}
├── runtime/      # default.yaml — seed, output_dir, limit
└── server/       # vllm_local.yaml — для серверного режима (не используется в этом скрипте)
```

Для параметров модели приоритет такой: **CLI > блок `model:` в конфиге датасета > конфиг модели > встроенные значения**. Для `limit` используется `--limit`, затем `runtime.limit`; для seed — `--seed`, затем `runtime.seed`, затем `42`. Поле `runtime.output_dir` не заменяет обязательный `--output`.

Датасет-конфиги поддерживают два источника данных:

- Hugging Face Hub: `hf_path`, опционально `hf_config`, `split`, `data_files`, `data_dir`, `trust_remote_code`.
- Локальные артефакты: `load_from_disk: true` и `disk_path`, которые загружаются через `datasets.load_from_disk()`.

Если `INPUT_IN_DATASET` указывает на существующий каталог, загрузчик берёт `load_from_disk()` из него независимо от пути в YAML. Для существующего файла поддерживаются `.json`, `.jsonl` и `.csv`; файловый источник загружается как split `train`. В случае `DatasetDict` каталог должен содержать split из конфига. Имена колонок и gold parser по-прежнему задаются YAML-конфигом. Относительные `disk_path`, `data_files` и `data_dir` разрешаются от корня репозитория.

Опциональный блок `selection` применяется до `--limit`. Сейчас реализован `type: random_subset` с полями `size` и `preserve_order`; выборка детерминируется общим seed. `generate.py` сохраняет исходные индексы выбранных строк в `source_indices`, а параметры выборки — в `metadata.dataset_selection`.

#### Промпты с отдельным полем input

В `ru_alpaca` инструкция и условие задачи могут лежать в разных колонках.
CLI на ревизии `79ca596` подставляет содержимое `input_col` только в явный
плейсхолдер `{input}`. Поэтому для этого датасета используйте
`--dataset ru_alpaca --prompt-config ru_alpaca`. В шаблонах `qwen_math`
и `gemma_math` есть только `{question}`, и с таким CLI условие из
отдельной колонки теряется.

В компоненте A2.Pro версии 1.0.34, если у выбранного шаблона есть только
`{question}`, непустой `input` добавляется к нему перед подстановкой.
При наличии `{input}` значение подставляется в это поле. Если шаблон
отбрасывает или обрезает непустое условие, запуск завершается до загрузки
модели. Полный текст подготовленного промпта можно проверить в
`generations.inputs.json` для CLI или в `inputs.json` для платформы.

---

## 3. Плагинная система метрик

### Принцип работы

При первом вызове `get_metrics()` функция `discover_metrics()` перечисляет соседние модули через `pkgutil.iter_modules()`, пропускает `base` и импортирует остальные. Найденные классы-наследники `MetricModule` создаются без аргументов и сохраняются в реестре. Ошибка импорта одного модуля записывается в лог; остальные модули продолжают загружаться. Результат обнаружения кэшируется в пределах процесса.

```python
# src/metrics/__init__.py — упрощённая логика
for module_name in pkgutil.iter_modules([package_dir]):
    module = importlib.import_module(f".{module_name}", package="src.metrics")
    for attr in dir(module):
        if issubclass(attr, MetricModule):
            _registry.append(attr())
```

### `MetricContext` — общий контекст

Датакласс, который передаётся каждому модулю:

```python
@dataclass
class MetricContext:
    # --- входные данные (заполняет runner) ---
    preds: List[str]                    # предсказания модели
    golds: List[str]                    # эталонные ответы
    log_likelihoods: List[List[float]]  # log-probs для каждого токена
    input_texts: Optional[List[str]]    # исходные промпты (нужны для PTrue и stats)
    raw_texts: Optional[List[str]]      # полные решения (нужны для PTrue full_solution)
    quality_metric_name: str            # "accuracy" | "math" | "bertscore" | "f1"
    bert_scorer: Any                    # BertScoreMetric (или None)
    auroc_threshold: float              # порог бинаризации для BERTScore/F1
    extra_stats: Optional[Dict]         # доп. статистика (attention, tokens)
    args: Any                           # argparse.Namespace (CLI-флаги)
    model: Any                          # WhiteboxModel (нужен для PTrue; иначе None)

    # --- lm-polygraph stats dict (строится однократно) ---
    stats: Dict[str, Any]

    # --- производные поля (заполняются модулями) ---
    accuracy: Optional[float]
    accuracy_scores: Optional[np.ndarray]
    quality_scores: Optional[np.ndarray]
    mean_quality: Optional[float]
    binary_quality: Optional[np.ndarray]
    uncertainty: Optional[np.ndarray]    # оценка неопределённости активного UE-оценщика
    uncertainty_name: Optional[str]      # имя оценщика, например "Perplexity"
    estimator_name: Optional[str]        # человекочитаемое имя для столбца "Estimator"
```

Модуль `QualityMetric` (order=0) запускается первым и заполняет `accuracy_scores`, `quality_scores`, `binary_quality`. Начальное значение `uncertainty` он тоже записывает (Perplexity), но при запуске `main()` поле впоследствии перезаписывается через `compute_uncertainty()` для каждого UE-оценщика отдельно. Последующие модули (PRR, AUROC, ECE) читают `ctx.uncertainty` и `ctx.uncertainty_name`.

### `MetricModule` — абстрактный интерфейс

```python
class MetricModule(ABC):
    @property
    def name(self) -> str: ...          # уникальное имя ("prr", "auroc", ...)
    @property
    def columns(self) -> List[str]: ... # столбцы таблицы результатов
    @property
    def order(self) -> int: ...         # приоритет выполнения (0=первый, 20=обычный)

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]: ...
    def add_cli_args(self, parser) -> None: ...  # опционально: свои CLI-флаги
```

### Порядок выполнения

| order | Модуль | Что делает |
|---|---|---|
| 0 | `QualityMetric` | Exact match/math/BERTScore/F1 и начальная Perplexity; заполняет общий контекст |
| 20 | `PRRMetric` | PRR, PRR_norm (использует `ctx.quality_scores`, `ctx.uncertainty`) |
| 20 | `AUROCMetric` | AUROC и опциональный 95%-интервал по `binary_quality` и UE |
| 20 | `ECEPerplexityMetric` | ECE по Perplexity/MaxProb (использует `ctx.binary_quality`, `ctx.uncertainty`) |
| 20 | `ECEPTrueMetric` | ECE по PTrue (использует `ctx.binary_quality`, `ctx.uncertainty`) |
| 20 | `ECEAttentionMetric` | ECE по готовой AttentionScore; при её отсутствии пробует вычислить её из `stats` |

---

## 4. Регистрация пакетов lm-polygraph

> **Файл:** `src/polygraph_setup.py`

```python
def _ensure_package(name: str, path: str) -> None:
    """Register a bare namespace package in sys.modules if not already loaded."""
    if name not in sys.modules:
        mod = _types.ModuleType(name)
        mod.__path__ = [path]
        mod.__package__ = name
        sys.modules[name] = mod
```

**Зачем это нужно:** lm-polygraph не установлен как pip-пакет — он лежит в подпапке `lm-polygraph/src/`. Функция `_ensure_package` вручную регистрирует пространства имён (`lm_polygraph`, `lm_polygraph.estimators`, и т.д.) в `sys.modules`, чтобы Python мог их импортировать.

Путь `lm-polygraph/src/` добавляется в `sys.path`:

```python
_src = str(Path(__file__).resolve().parent.parent / "lm-polygraph" / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
```

Модули проекта вызывают `import src.polygraph_setup` перед импортом компонентов lm-polygraph. Python выполняет тело этого модуля один раз в пределах процесса. Bootstrap позволяет импортировать отдельные компоненты vendored-библиотеки без выполнения её тяжёлых пакетных `__init__.py`.

Импорты компонентов lm-polygraph выполняются после `src.polygraph_setup`. AttentionScore берётся из локального `src.attention_score_compat`, потому что текущий пайплайн сохраняет компактные диагонали attention вместо полных матриц.

---

## 5. Извлечение ответов (`src/answer_utils.py`)

### `extract_boxed_content(text: str) -> Optional[str]`

Извлекает содержимое последнего блока `\boxed{...}` в ответе модели. Использует ручной парсинг со счётчиком глубины вложенности фигурных скобок.

**Алгоритм:**
1. Последовательно ищет маркер `\boxed{` в тексте.
2. Для каждого найденного блока начинает разбор с открывающей `{`.
3. Считает глубину вложенности `{}`.
4. Когда глубина возвращается к 0, запоминает содержимое; после обхода возвращает последний корректный блок.

**Пример:**
```
Вход: "...Therefore, x = \\boxed{42}."
Выход: "42"

Вход: "...\\boxed{\\frac{1}{2}}"
Выход: "\\frac{1}{2}"
```

### `extract_gsm8k_gold_answer(solution: str) -> str`

Извлекает эталонный ответ из GSM8K формата. GSM8K хранит ответы после разделителя `####`.

```
Вход: "Step 1: ...\nStep 2: ...\n#### 154"
Выход: "154"
```

Если разделителя `####` нет, функция возвращает последнюю непустую строку решения; если решение пустое — пустую строку.

### `parse_gold_answer(ds_cfg, row) -> str`

Универсальная функция, управляемая полями конфига датасета:

- `gold_col` — из какой колонки брать эталонный ответ
- `gold_parser` — как его извлекать

Если `gold_col` не задан, но есть старое поле `answer_col`, загрузчик конфигов использует его как `gold_col`.

Поддерживаемые режимы:

1. `identity`
   Возвращает содержимое `gold_col` как есть, после `.strip()`.
   Используется, например, для `math500` и `omnimath`.
2. `gsm8k_hash`
   Извлекает ответ после разделителя `####`.
   Используется для `gsm8k` и `ru_gsm8k`.
3. `boxed`
   Извлекает последний `\boxed{...}` из `gold_col`.
   Используется для `putnam_axiom_v1` и `putnam_axiom_v2`, где gold берётся из `solution`.

Если `gold_parser: boxed`, но в тексте нет `\boxed{...}`, функция выбрасывает `ValueError`. Для gold-ответов это намеренно: конфиг или данные должны быть исправлены, а не молча оцениваться по пустой строке.

Для предсказания поведение другое: `generate.py` записывает `extract_boxed_content(text) or ""`. Если модель не оформила финальный ответ в закрытый `\boxed{...}`, `preds[i]` будет пустой строкой, даже если в `raw_texts[i]` есть решение. Поэтому пустой извлечённый ответ сам по себе не доказывает обрезку по `max_tokens`: возможна и ошибка формата.

---

## 6. Генерация текста (`src/generation.py`)

### `resolve_dtype(value: Optional[str]) -> torch.dtype`

Конвертирует строку dtype в `torch.dtype`:
- `"bfloat16"` / `"bf16"` &rarr; `torch.bfloat16`
- `"float32"` / `"fp32"` &rarr; `torch.float32`
- всё остальное или `None` &rarr; `torch.float16`

---

### `generate_one(model, tokenizer, prompt, ...) -> Tuple[str, List[float]]`

**Генерация одного примера** (не используется в `main()`, но доступна как утилита).

**Шаги:**
1. Если у токенизатора есть `chat_template` (instruct-модели), применяет его:
   ```python
   tokenizer.apply_chat_template(
       [{"role": "user", "content": prompt}],
       tokenize=False, add_generation_prompt=True,
   )
   ```
2. Токенизирует промпт, передаёт в `model.generate()` с `output_scores=True`.
3. Из `outputs.scores` извлекает **log-вероятности** для каждого сгенерированного токена:
   ```
   log_prob[i] = logits[token_id] - logsumexp(logits)
   ```
   Это точная log-softmax вероятность выбранного токена.
4. Возвращает `(generated_text, log_probs)`.

---

### `BatchResult` (dataclass)

```python
@dataclass
class BatchResult:
    text: str                                    # сгенерированный текст
    log_probs: List[float]                       # log p(token_i | context) для каждого токена
    token_ids: Optional[List[int]] = None        # ID токенов (для AttentionScore)
    attention: Optional[np.ndarray] = None       # компактные диагонали attention (1, heads, gen_len)
```

---

### `generate_batch(model, tokenizer, prompts, ...) -> List[BatchResult]`

**Батчевая генерация** — метод decode для Transformers-backend в `generate.py`. При backend `vllm` decode выполняется отдельно, а `attach_attention_maps()` получает уже готовые token IDs.

**Параметры:**
- `collect_attention=True` — после генерации делает дополнительный forward pass для сбора компактных attention-диагоналей.

**Алгоритм:**
1. Применяет chat template ко всем промптам.
2. Токенизирует батч с **left-padding** (для корректной генерации).
3. Вызывает `model.generate()`. Если `collect_attention=False`, включает `output_scores=True`; если `collect_attention=True`, scores не запрашиваются, чтобы снизить пик памяти.
4. Для каждого примера:
   - Обрезает padding-токены из конца.
   - Сохраняет `token_ids` для последующего teacher-forced forward pass.
   - Если `output_scores=True`, извлекает log-probs из `scores`.
5. Если `collect_attention=True`, удаляет `outputs`/`inputs`, очищает CUDA cache и вызывает `_attach_attention_maps()`. В этом режиме log-probs считаются позже из logits отдельного forward pass.

---

### `_attach_attention_maps(model, prompt_token_ids, results) -> List[BatchResult]`

**Сбор компактных attention-диагоналей** через отдельный teacher-forced forward pass с hook'ами.

**Зачем отдельный forward pass:** `model.generate()` не возвращает нужные attention-веса по всей фактической последовательности. Нужен forward pass по token ids `prompt_ids + generated_token_ids`.

**Почему сохраняется только диагональ:** AttentionScore использует только диагональные элементы generated-token attention-блока. Поэтому текущий код не сохраняет матрицу `(gen_len, gen_len)`, а сразу берёт диагональ `(gen_len)`, что резко уменьшает размер `.attn.npz`.

**Алгоритм (для каждого примера):**
1. Берёт сохранённые `prompt_ids` и `br.token_ids`, строит `full_ids = prompt_ids + br.token_ids`.
2. Определяет длины `prompt_len`, `gen_len`, `total_len`.
3. Находит decoder layers через `_decoder_layers()` и выбирает `target_layer = num_layers // 2`.
4. Регистрирует pre-hook/forward-hook на self-attention модулях слоёв. Top-level forward вызывается с `output_attentions=False`, чтобы не включать recorder Transformers; pre-hook просит attention-веса только у target layer, а forward-hook удаляет/обнуляет большие attention-тензоры из выходов слоёв и для target layer извлекает диагональ generated-token блока:
   ```python
   gen_block = attn[:, prompt_len:prompt_len + gen_len, prompt_len:prompt_len + gen_len]
   diag = torch.diagonal(gen_block, dim1=-2, dim2=-1)
   ```
5. Выполняет `model(input_ids=full_ids, attention_mask=ones, output_attentions=False, use_cache=False)`.
6. Из logits этого же forward pass считает teacher-forced log-probs сгенерированных токенов.
7. Сохраняет `br.attention = diag[np.newaxis, :, :]`, то есть форму `(1, heads, gen_len)`.
8. При OOM во время attention-forward удаляет hooks и повторяет logits-only forward. Если он тоже завершается OOM, записывает `-30.0` для каждого сгенерированного токена и `br.attention = None`. Эти значения — placeholders, а не измеренные вероятности; случаи fallback видны в логе.

**Важные детали:**
- Обрабатывается **по одному примеру** (не батчем) — каждый имеет свою длину последовательности.
- При загрузке Transformers-модели в `generate.py` выставляется `config.sliding_window = None`. Это не означает, что все вложенные конфиги любой архитектуры автоматически изменены.
- `_decoder_layers()` ищет слои по нескольким путям, включая `model.language_model.layers` для Gemma. Если слои не найдены, код пытается сохранить log-probs без attention.
- `attn_implementation="eager"` и переход на `bfloat16` включаются только если в model config задано `enforce_eager: true`; иначе используется backend модели по умолчанию.
- Если `br.attention = None`, данные AttentionScore для этого примера не собраны; при оценке такой пример получает `NaN` для AttentionScore.
- Компактная диагональ полностью определяет AttentionScore для сохранённого generated-token attention-блока, потому что формула использует только `np.diag(attn)`.

---


## 6.5 Оценщики неопределённости (`src/ue_estimators.py`)

Оценщик записывает в `ctx.uncertainty` по одному числу на пример. Во всех текущих вариантах **большее значение означает большую неопределённость**. Название `AnswerLength` обозначает baseline с той же ориентацией: длинные генерации считаются более сомнительными.

| Ключ / основные алиасы | Метка в таблице | Данные для расчёта |
|---|---|---|
| `perplexity`, `ppl` | `Perplexity` | Сохранённые token log-probabilities |
| `maxprob`, `max_probability`, `maximum_sequence_probability` | `MaximumSequenceProbability` | Сохранённые token log-probabilities |
| `attention_score`, `attn` | `AttentionScore (layer=0)` | Attention-архив и ID сгенерированных токенов |
| `p_true`, `ptrue` | Разворачивается в `PTrue(final_answer)` или `PTrue(full_solution)` | Whitebox-модель и текст ответа |
| `p_true_final`, `ptrue_final_answer` | `PTrue(final_answer)` | `all_prompts` и извлечённый `preds` |
| `p_true_full`, `ptrue_full_solution` | `PTrue(full_solution)` | `all_prompts` и полный `raw_texts` |
| `answer_length`, `length` | `AnswerLength` | `len(log_likelihoods[i])` |

Алиасы относятся к программному API `normalize_ue_name()` и `compute_uncertainty()`. В CLI нет параметра выбора списка оценщиков: `evaluate.py` сам собирает все доступные варианты.

```python
def compute_uncertainty(ctx, ue_name, *, whitebox_model=None, attention_layer=None) -> str:
    """Записывает UE в контекст и возвращает метку строки таблицы."""

def ue_requires_whitebox(ue_name: str) -> bool:
    """True для семейства p_true."""

def ece_metric_for_ue(ue_name: str) -> str:
    """Выбирает ECE-модуль; для answer_length возвращает пустую строку."""

def list_supported_estimators() -> Tuple[str, ...]:
    """Возвращает нормализованные имена поддерживаемых оценщиков."""
```

Для PTrue выбирается `ece_p_true`, для AttentionScore — `ece_attention_score`, для Perplexity и MaxProb — `ece_perplexity`. У `AnswerLength` **нет ECE**: runner исключает все ECE-модули из его строки. PRR и AUROC для длины считаются обычным образом.

`AnswerLength` измеряет длину **всей записанной генерации**, включая рассуждение, по количеству элементов `log_likelihoods[i]`. Это не длина текста внутри `\boxed{}` и не повторная токенизация `preds[i]`. Пустому списку log-probabilities соответствует длина `0`.

### Как считается P(True)

Сначала проверяется, что `"True"` после удаления BOS/EOS токенизируется в один токен. Затем `PromptCalculator` получает исходный task prompt и либо финальный ответ, либо полное решение, формирует проверочный промпт и считает log-probability токена `True`. `PTrue` меняет знак этой log-probability:

$$u_i^{PTrue} = -\log p(\mathrm{True}\mid\text{проверочный промпт}).$$

Расчёт разбит на микробатчи размера `--p-true-batch-size` (по умолчанию `1`). Параметр `--p-true-source both` создаёт две отдельные строки с разными источниками ответа. Если для full-варианта нет `raw_texts`, его расчёт завершается предупреждением и строкой без доступных UE-метрик; текст финального ответа не подставляется вместо полного решения.

---


## 7. Модули метрик (`src/metrics/`)

### 7.1 `accuracy.py` — `QualityMetric` (order=0)

Модуль выполняется один раз до перебора UE-оценщиков и возвращает `Accuracy` и `MeanQuality`. Он строит `stats` с `greedy_texts=preds`, `greedy_log_likelihoods=log_likelihoods`, добавляет промпты, attention-данные и модель, если они переданы.

| `--quality-metric` | `Accuracy` | `MeanQuality` и `quality_scores` | `binary_quality` для AUROC/ECE |
|---|---|---|---|
| `accuracy` | Доля exact match после `.strip()` | Те же 0/1 | Те же 0/1 |
| `math` | Доля математически эквивалентных ответов | Те же 0/1 | Те же 0/1 |
| `bertscore` | Доля exact match | BERTScore-F1, ограниченный через `clip` диапазоном `[0, 1]` | `quality >= --auroc-threshold` |
| `f1` | Доля exact match | Token-overlap F1 | `quality >= --auroc-threshold` |

Следовательно, колонка `Accuracy` при выборе `math` уже не является строгим строковым совпадением. Для `accuracy` и `math` колонки `Accuracy` и `MeanQuality` совпадают. Для BERTScore и F1 порог влияет на AUROC/ECE, но PRR использует исходные непрерывные `quality_scores`.

F1 приводит текст к нижнему регистру, нормализует пробелы и выделяет числа, Unicode-слова (включая кириллицу) и отдельные символы регулярным выражением. Совпадение считается по мультимножествам токенов: если оба списка пусты, F1 равен `1`; если пуст только один — `0`. Это не оценка математической эквивалентности и не полноценный языковой токенизатор.

BERTScore берётся из компонента F1 (`BERTScorer.score(...)[2]`); локальная обёртка сохраняет настройку языка и модели vendored-версии.

Модуль также вычисляет начальную Perplexity. Перед каждой строкой таблицы runner заменяет `ctx.uncertainty` результатом активного оценщика.

### 7.2 `src/math_equivalence.py` — сравнение математических ответов

`is_equivalent(pred, gold)` сравнивает уже извлечённый финальный ответ с эталоном. Она не читает рассуждение и не ищет `\boxed{}` самостоятельно.

1. `_clean()` удаляет часть LaTeX-оформления, разделители тысяч и известные суффиксы единиц; нормализует варианты ответа вроде `(B)` и правую часть простого `x = 5`.
2. Строки, совпавшие без пробелов и с учётом приведения регистра, сразу признаются эквивалентными. Пустое предсказание всегда считается неправильным.
3. Частые конструкции `\frac`, `\sqrt`, степени и некоторые функции переводятся в синтаксис SymPy. Проверяется, что разность выражений упрощается до нуля, либо её численное комплексное значение имеет модуль меньше `1e-9`.
4. Для совпадающих внешних круглых/квадратных скобок компоненты сравниваются **по порядку**. Остальные списки, разделённые запятыми верхнего уровня, и развёрнутый `\pm` сравниваются как мультимножества.

Примеры поведения, покрытые тестами:

| Предсказание | Эталон | Результат |
|---|---|---|
| `0.09` | `9/100` | Совпадают |
| `\frac{5}{9}` | `\frac59` | Совпадают |
| `2\sqrt{2}` | `\sqrt{8}` | Совпадают |
| `3, -2` | `-2, 3` | Совпадают |
| `(2, 1)` | `(1, 2)` | Не совпадают: порядок важен |
| `1 \pm \sqrt{2}` | `1 + \sqrt{2}, 1 - \sqrt{2}` | Совпадают |
| Пустая строка | `18` | Не совпадают |

Это набор эвристик, а не универсальная проверка математических доказательств. Числовой допуск абсолютный; нормализация процентов удаляет знак `%`, но не делит число на `100`. Не все LaTeX-конструкции, отношения и единицы поддержаны. SymPy-разбор ограничен выражениями длиной до 120 символов после преобразования; для отдельных операций заданы таймауты через `SIGALRM` (разбор — 3 с, упрощение — 5 с). Такой механизм рассчитан на основной поток Unix-процесса, а не на произвольный поток или Windows.

### 7.3 `prr.py` — `PRRMetric`

Модуль возвращает `PRR` и `PRR_norm`. `PredictionRejectionArea()` сортирует примеры по возрастанию UE и оценивает среднее качество сохраняемых префиксов. Перед расчётом библиотека MinMax-нормализует качество; для обычной смеси правильных и неправильных бинарные 0/1 остаются 0/1.

Нормализованный результат сравнивается с oracle (сортировка по `-quality_scores`) и случайным порядком:

$$\mathrm{PRR}_{norm}=\frac{\mathrm{PRR}-\mathrm{PRR}_{random}}{\mathrm{PRR}_{oracle}-\mathrm{PRR}_{random}}.$$

В vendored lm-polygraph random baseline усредняется по 1000 перестановкам с seed `42`. Если oracle и random равны, `normalize_metric()` оставляет исходное значение, а не делит на ноль. Поэтому на вырожденных данных привычная интерпретация `0 = random`, `1 = oracle` может не работать.

### 7.4 `auroc.py` — `AUROCMetric`

Положительный класс — правильный ответ (`binary_quality=1`), score — `-uncertainty`. Чем меньше UE у правильных ответов относительно неправильных, тем выше AUROC. Если после фильтрации нет двух классов или расчёт завершился ошибкой, возвращается `AUROC=None`.

При `--auroc-bootstrap N`, где `N > 0`, добавляются `AUROC_low` и `AUROC_high`:

- Из используемых пар `(UE, binary_quality)` берутся `N` повторных выборок с возвращением, каждая того же размера.
- Выборки с одним классом пропускаются; число удачных повторов может быть меньше `N`.
- Границы — 2.5-й и 97.5-й процентили полученных AUROC.
- Bootstrap использует отдельный `np.random.default_rng(0)`, независимо от `--seed`.

При выключенном bootstrap или недоступном AUROC модуль не возвращает ключи границ. Таблица добавляет колонки по реально полученным ключам результатов; это может отличаться от полного списка в свойстве `columns`.

### 7.5 ECE-модули

Все три модуля используют `ECE(normalize=True)` из vendored lm-polygraph: меняют знак UE, MinMax-нормализуют уверенность на текущей выборке и считают ошибку по 20 бинам.

| Модуль | Оценщик | Дополнительное условие |
|---|---|---|
| `ece_perplexity.py` | Perplexity, MaxProb | Есть UE и бинарное качество |
| `ece_p_true.py` | Оба варианта PTrue | Внутреннее `uncertainty_name == "PTrue"` |
| `ece_attention.py` | AttentionScore | Использует уже рассчитанную UE либо получает её из `stats`; при полностью `NaN` возвращает `None` |

Для `AnswerLength` ECE не запускается. У остальных оценщиков отсутствие необходимых данных или перехваченная ошибка обычно даёт `None`, который отображается как `N/A`.

Методы плагинов `add_cli_args()` объявляют дополнительные флаги, но **`evaluate.py` их не вызывает**. Текущий CLI не принимает `--no-prr`, `--no-auroc`, `--no-ece` или `--collect-attention`: runner создаёт внутренний `SimpleNamespace` с включёнными метриками.

---

## 8. Форматирование вывода (`src/formatting.py`)

### `fmt(v: Optional[float], d: int) -> str`

Форматирует число с `d` десятичными знаками. Возвращает `"N/A"` для `None`; `NaN` и `Inf` не заменяет на `N/A`, а форматирует как `nan` и `inf`.

### `render_markdown(headers, rows) -> str`

Генерирует Markdown-таблицу с автоматическим выравниванием по ширине столбцов.

### `render_latex(headers, rows) -> str`

Генерирует LaTeX `tabular`. Имена и значения соединяются без автоматического экранирования LaTeX-символов; при включении таблицы в документ учитывайте подчёркивания и другие специальные символы в строковых полях.

---

## 9. CLI и точки входа: `generate.py` и `evaluate.py`

Пайплайн разделён на два скрипта: `generate.py` сохраняет генерации и статистику, а `evaluate.py` переиспользует эти артефакты для расчёта метрик. В текущей версии репозитория монолитного `run_and_evaluate.py` и `scripts/run_eval.sh` нет.

---

### 9.1 `generate.py` — генерация

#### Аргументы командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--dataset` | обязательный | Имя конфига датасета (`gsm8k`, `math500`, `omnimath`, `putnam_axiom_v1`, `putnam_axiom_v2`, ...) |
| `--model-config` | `qwen2_5_math_1_5b` | Имя конфига модели |
| `--prompt-config` | `qwen_math` | Имя конфига промпта |
| `--runtime-config` | `default` | Имя runtime-конфига |
| `--model` | из конфига | Переопределение имени/пути модели |
| `--dtype` | из конфига | Переопределение dtype |
| `--limit` | `runtime.limit` или без ограничения | Ограничение числа примеров после dataset selection |
| `--max-tokens` | из конфига | Максимум новых токенов |
| `--do-sample` | из конфига | Включить стохастический сэмплинг |
| `--temperature` | из конфига | Температура сэмплирования |
| `--top-p` | из конфига | Top-p (nucleus sampling) |
| `--seed` | runtime seed или `42` | Сид для выборки, Transformers-фазы и metadata |
| `--generation-backend` | `auto` | `auto`, `vllm` или `transformers`; в `auto` 8-bit модели генерируются через Transformers, остальные через vLLM |
| `--batch-size` | `256` | Размер чанка запросов vLLM и чанка второй scoring-фазы |
| `--vllm-tensor-parallel-size` | из model config или `CUDA_VISIBLE_DEVICES` | Tensor parallel size для vLLM |
| `--vllm-gpu-memory-utilization` | model config или `0.90` | Доля VRAM для vLLM KV-cache |
| `--vllm-max-model-len` | `model.vllm_max_model_len` или default vLLM | Ограничение контекста vLLM |
| `--log-level` | `INFO` | Уровень логирования для консоли |
| `--progress-file` | `None` | Необязательный JSON прогресса для внешнего runner/UI |
| `--output` | обязательный | Путь к выходному JSON (карты внимания — в `.attn.npz` рядом) |

#### Логирование

При запуске настраивается два хендлера:
- **Консоль (stderr)**: уровень `--log-level` (по умолчанию `INFO`).
- **Файл**: тот же каталог, что и `--output`, расширение `.log`, уровень `DEBUG`.

#### Двухфазная генерация

В режиме `--generation-backend auto` скрипт выбирает backend так:

- `quantization: 8bit` → честный Transformers decode + attention/logprobs той же 8-bit моделью;
- остальные модели → двухфазный режим vLLM decode + Transformers scoring/attention.

Двухфазный vLLM-режим использует две отдельные фазы:

1. **vLLM decode** — быстрый autoregressive decode по отформатированным промптам. На этом этапе сохраняются `raw_texts`, извлечённые `preds` и `all_greedy_tokens`.
2. **Transformers scoring/attention** — после очистки vLLM загружается Transformers-модель и выполняется teacher-forced forward по `prompt_ids + generated_token_ids`. Из этого прохода считаются `log_likelihoods` и компактные attention-диагонали для `AttentionScore`.

`--batch-size` теперь задаёт размер чанка запросов в vLLM и размер чанка второй фазы. Внутри второй фазы примеры всё равно обрабатываются по одному в `attach_attention_maps()`, чтобы снизить риск OOM на длинных последовательностях.

Для 8-bit Transformers backend загрузка остаётся в `float16` даже при `enforce_eager: true`: bitsandbytes 8-bit matmul всё равно приводит `bfloat16` activations к `float16`, а большой padded prefill может падать CUDA-ошибкой `invalid configuration argument`. Поэтому effective batch size дополнительно ограничивается по `batch_size * max_prompt_tokens <= 60000` и уменьшается дальше при такой CUDA-ошибке.

Для 4-bit model config vLLM запускается с `bitsandbytes` load format. Для 8-bit bitsandbytes base-checkpoints vLLM decode отключён, чтобы не смешивать генерацию одной precision с scoring другой precision. В режиме `auto` отсутствие vLLM не переключает запуск на Transformers автоматически: нужно явно указать `--generation-backend transformers`.

Для Gemma 4 есть конфиг `gemma4_26b_a4b_it`: `bfloat16`, `enforce_eager: true`, контекст vLLM `8192`, tensor parallel `1`. Параметр `limit_mm_per_prompt` передаётся в vLLM, чтобы не резервировать ресурсы для изображений и видео в текстовых экспериментах. Промпт выбирается отдельно через `--prompt-config gemma_math`.

#### Алгоритм `main()`

```
1. Настройка логирования (консоль INFO/`--log-level`, файл DEBUG в <output_dir>/<name>.log).
2. Загрузка конфигов: dataset, model, prompt, runtime; dataset-level `model:` overrides обновляют model config.
3. Разрешение сида через `resolve_seed(--seed, runtime.seed, default=42)`.
4. Загрузка датасета через `load_configured_dataset()`: Hugging Face Hub или локальный `load_from_disk` артефакт.
5. Применение `selection` из dataset config, затем `--limit`/runtime `limit`; сохранение `source_indices` и `dataset_selection` metadata.
6. Подстановка данных задачи в выбранный шаблон, извлечение эталонов через
   `parse_gold_answer()` и сохранение .inputs.json/.inputs.md до загрузки токенизатора и модели.
7. Загрузка токенизатора, применение chat template, сохранение `prompt_token_ids`; сортировка примеров по длине промпта для батчей.
8. Выбор backend-а генерации:
  a. `auto + quantization: 8bit` → Transformers decode + attention/logprobs;
  b. `auto + не 8bit` → vLLM decode + Transformers scoring/attention;
  c. явный `--generation-backend transformers` всегда использует Transformers;
  d. явный `--generation-backend vllm` запрещён для 8-bit, чтобы не получить гибридные метрики.
9. Если выбран vLLM: фаза 1 decode батчами/чанками:
  a. `SamplingParams(max_tokens, temperature/top_p, seed)`;
  b. сохранение `raw_texts` и generated token ids;
  c. `extract_boxed_content()` → финальный ответ из \boxed{}.
10. Очистка vLLM/distributed state и CUDA cache.
11. Загрузка Transformers-модели для generation/scoring/attention:
  - config.sliding_window=None   (отключает скользящее окно Qwen2)
  - если `enforce_eager: true`: attn_implementation="eager"
  - если включён eager и dtype=float16: torch_dtype → bfloat16, кроме 8-bit bitsandbytes backend
  - BitsAndBytesConfig для 4bit/8bit — если задана квантизация в конфиге
  - device_map="auto"            (авто-распределение по GPU)
12. Перед Transformers-фазой вызывается `configure_reproducibility()`: Python / NumPy / Torch / CUDA, deterministic algorithms, TF32 off.
13. Если выбран Transformers backend: `generate_batch(..., collect_attention=True)` генерирует ответы и собирает logprobs/attention той же моделью.
14. Если выбран vLLM backend: teacher-forced forward по готовым `prompt_ids + generated_token_ids` через `attach_attention_maps()`.
15. Оперативная проверка exact-match accuracy (INFO-лог).
16. Сохранение в JSON + .attn.npz, если attention собран хотя бы для одного примера.
```


#### Формат выходных файлов

Для `--output results/run/generations.json` имена файлов будут следующими. Расширения заменяются через `Path.with_suffix()`: например, `generations.attn.npz`, а не `generations.json.attn.npz`.

| Файл | Что содержит |
|---|---|
| `generations.json` | Основной артефакт `version: 2` с ответами, промптами, log-probabilities и metadata |
| `generations.attn.npz` | Создаётся, если есть хотя бы одна attention-диагональ |
| `generations.log` | DEBUG-лог генерации, включая fallback и ошибки attention |
| `generations.inputs.json` | Выбранные исходные строки, эталоны, промпты до chat template и source_index |
| `generations.inputs.md` | Читаемые вопросы, дополнительные входы и эталонные ответы |
| Файл из `--progress-file` | Best-effort JSON с `progress` и `message`; необязателен |

Снимки входов создаются после selection/limit в порядке выбранной выборки, до загрузки токенизатора и модели. Их наличие не доказывает успешное завершение генерации. В снимке `position` начинается с `1`, `source_index` — с `0`; `source_row` содержит полную исходную строку, а `prompt` — текст до chat template.

Основной JSON содержит синхронные списки:

| Поле | Содержимое элемента с индексом `i` |
|---|---|
| `preds` | Последний извлечённый финальный ответ или `""` |
| `golds` | Эталон после `parse_gold_answer()` |
| `raw_texts` | Полный сгенерированный текст |
| `log_likelihoods` | Token log-probabilities всей записанной генерации |
| `all_prompts` | Task prompt до chat template |
| `all_greedy_tokens` | ID сгенерированных токенов |
| `source_indices` | Индекс строки в исходном split до selection/limit |

Сортировка по длине применяется для вычисления батчей; результаты возвращаются в порядок выбранной выборки. Metadata включает `model_name`, `dataset`, `seed`, `deterministic_algorithms`, `attention_format="diag_generated_block"` и `dataset_selection`. Основной JSON не хранит полный разрешённый конфиг или версии библиотек; для воспроизводимого эксперимента их нужно сохранять отдельно, как это делают специализированные runner-скрипты.

В NPZ ключи `"0"`, `"1"`, … содержат массивы `(1, heads, gen_len)` только для примеров с собранным attention. `_index` перечисляет их индексы, `_total` содержит общее число примеров, `_format` — `diag_generated_block`. Индекс слоя `0` здесь означает единственный **сохранённый** средний слой, а не первый слой исходной модели.

---


### 9.2 `evaluate.py` — оценка

#### Аргументы командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--generations` | Обязательный | JSON от `generate.py` |
| `--model` | `None` | HF-имя/локальный путь модели для PTrue; имеет приоритет над именем в model config |
| `--model-config` | `None` | YAML-конфиг модели для PTrue; должен соответствовать генерации |
| `--seed` | `metadata.seed`, затем `42` | Seed оценки и PTrue; не меняет seed bootstrap AUROC |
| `--quality-metric` | `accuracy` | `accuracy`, `math`, `bertscore`, `f1` |
| `--exclude-empty-answers` | Выключен | Исключить пустые извлечённые ответы из AUROC/PRR/ECE |
| `--auroc-bootstrap` | `0` | Число повторных выборок для 95%-интервала AUROC; при `<= 0` интервал не считается |
| `--auroc-threshold` | `0.5` | Порог бинаризации BERTScore **и F1** для AUROC/ECE |
| `--bertscore-lang` | `en` | Язык BERTScore, например `en` или `ru` |
| `--p-true-batch-size` | `1` | Размер микробатча PromptCalculator |
| `--p-true-source` | `final` | `final`, `full` или `both` |
| `--format` | `markdown` | `markdown` или `latex` |
| `--digits` | `4` | Знаков после запятой в таблице |
| `--output` | `None` | Файл таблицы; иначе stdout |
| `--ue-scores-output` | `ue_scores.parquet` рядом с JSON | Файл per-sample UE; имя не зависит от `--output` |
| `--progress-file` | `None` | Необязательный JSON прогресса для внешнего runner/UI |

Без новых флагов качество по-прежнему оценивается через exact match, пустые ответы остаются в выборке, bootstrap выключен. Дополнительно всегда появляется строка `AnswerLength`.

`evaluate.py` не принимает `--ue-estimators` и запускает оценщики в следующем порядке:

| Оценщик | Условие включения |
|---|---|
| `perplexity` | Всегда |
| `maxprob` | Всегда |
| `attention_score` | Есть хотя бы одна непустая attention-запись |
| `p_true` | Задан `--model` или `--model-config`; разворачивается согласно `--p-true-source` |
| `answer_length` | Всегда |

Имя модели из metadata используется в строках таблицы, но **не включает PTrue автоматически**. Для оценки сохранённых файлов без PTrue не передавайте model-аргументы. Выбор `bertscore` может загрузить отдельную encoder-модель даже без загрузки LLM.

#### Порядок вычислений

1. Загружаются JSON и соседний `.attn.npz`, если он существует. Проверяется длина `source_indices`, если это поле есть. При отсутствии `all_greedy_tokens` runner подставляет список `None`; он не восстанавливает реальные token IDs. Для надёжного расчёта AttentionScore нужны согласованные JSON и NPZ из одной генерации.
2. Выбирается seed и настраивается воспроизводимость. Строится маска `answered[i] = bool(str(preds[i] or "").strip())`.
3. Определяются оценщики; при необходимости загружаются whitebox-модель для PTrue и BERTScore.
4. `QualityMetric` один раз вычисляет качество **всех** записанных примеров.
5. Для каждого оценщика создаётся копия контекста и вычисляется UE. Ошибка оценщика записывается в предупреждение, UE становится недоступной.
6. Для PTrue из агрегированных UE-метрик исключаются `NaN`/`Inf`; при несовпадении длин используется общий префикс UE и предсказаний.
7. При `--exclude-empty-answers` дополнительно применяется маска непустых `preds`. Фильтруются UE, `quality_scores` и `binary_quality`, затем считаются PRR, AUROC и подходящий ECE.
8. Сохраняются per-sample UE и таблица результатов. Исходный файл генераций не переписывается.

#### Что именно меняет фильтр пустых ответов

Фильтр проверяет **наличие извлечённого финального ответа**, а не наличие текста решения и не достижение лимита токенов. Генерация с содержательным `raw_texts`, но без закрытого `\boxed{}`, тоже исключается.

`Accuracy` и `MeanQuality` берутся из общего `quality_results` **до фильтрации** и остаются одинаковыми во всех строках. Колонка `N` показывает число примеров, оставленных для UE-метрик конкретной строки. Например, при 100 генерациях и 80 непустых ответах `Accuracy` считается по 100, а `N` обычных доступных оценщиков после фильтра — `80`. У PTrue `N` может быть меньше из-за невалидных UE.

Полные UE в Parquet сохраняются и для исключённых примеров; `used_in_metrics=false` отмечает их исключение из UE-метрик, но **не из Accuracy/MeanQuality**. Если после фильтрации остаётся один класс, AUROC будет `N/A`. При пустой выборке UE-метрики не дают содержательной оценки; смотрите `N`, предупреждения и `N/A`/`nan`.

Автоматическая фильтрация невалидных UE в runner реализована специально для PTrue. Для других оценщиков, включая частично отсутствующий attention, общей finite-маски нет: отдельные метрики могут вернуть `N/A` или `nan`. Поэтому `N` и `used_in_metrics` не гарантируют, что у каждого используемого примера есть конечное значение AttentionScore.

#### Per-sample Parquet

| Поле | Смысл |
|---|---|
| `model`, `dataset` | Имена из metadata генерации |
| `estimator`, `ue_name` | Метка строки и нормализованное имя оценщика |
| `p_true_source` | `final_answer`, `full_solution` либо `null` |
| `sample_idx` | Индекс с нуля в списках JSON после selection/limit |
| `ue_score` | Исходное значение UE, включая невалидные значения; при отсутствии оценки — `null` |
| `is_finite` | Является ли UE конечным числом |
| `used_in_metrics` | Включён ли пример маской runner в UE-метрики |

`sample_idx` сопоставляется с исходным датасетом через `source_indices[sample_idx]`. Для пропущенных до расчёта оценщиков строк нет; для активных сохраняются записи всех примеров, включая исключённые.

При повторной оценке того же JSON default `ue_scores.parquet` перезаписывается. Для сравнения настроек задавайте разные `--ue-scores-output`. При недоступном `pyarrow` или отсутствии строк экспорт пропускается с предупреждением; наличие таблицы не доказывает наличие Parquet.

#### Память, логи и воспроизводимость

Perplexity, MaxProb, AttentionScore и AnswerLength используют сохранённые файлы без повторного инференса LLM. Это не означает, что Python-окружение может не содержать `torch`, `transformers` и vendored lm-polygraph: они импортируются скриптом.

PTrue требует загрузки модели в `evaluate.py`. Микробатч `1` уменьшает пик VRAM; при устойчивой работе его можно увеличить. Код в конце удаляет переменную `raw_model` и вызывает `empty_cache()`, но другие объекты контекста/whitebox ещё могут удерживать ссылки на модель. Полное освобождение её памяти гарантируется завершением процесса.

`configure_reproducibility()` фиксирует Python/NumPy/Torch/CUDA seeds, включает deterministic algorithms и отключает TF32. Это не гарантирует побитового совпадения между разными backend, GPU и версиями библиотек. Bootstrap AUROC отдельно использует seed `0`, random baseline PRR — seed `42`.

Таблица выводится в stdout или `--output`; служебные сообщения — в stderr. `evaluate.py` сам не создаёт отдельный `.log`: его удобно сохранить перенаправлением stderr. Файл прогресса обновляется best-effort; сама оценка завершает его сообщением на `95%`, финальные `100%` выставляет внешний runner.

---

## 10. Интерпретация метрик с примерами

### 10.1 Качество ответа: exact match, math, BERTScore и F1

Начните с определения правильности. При `--quality-metric accuracy` строки `"42"` и `"42.0"` различаются. В режиме `math` они эквивалентны по численному значению. Поэтому одинаковые генерации могут иметь разные Accuracy, AUROC и PRR при смене метрики качества: меняется эталон для оценки UE.

BERTScore измеряет близость текстовых представлений, F1 — пересечение токенов. Ни одна из этих оценок не проверяет правильность математического рассуждения. В проекте они применяются к извлечённому финальному ответу; AUROC/ECE используют результат их пороговой бинаризации. Фиксированные границы вроде «BERTScore выше 0.9 означает правильный ответ» не задаются кодом и не заменяют проверку на конкретном датасете.

### 10.2 Perplexity и MaximumSequenceProbability

Для генерации из $T_i$ токенов код использует:

$$u_i^{Perplexity}=-\frac{1}{T_i}\sum_{t=1}^{T_i}\log p(y_t\mid x,y_{<t}),$$

$$u_i^{MSP}=-\sum_{t=1}^{T_i}\log p(y_t\mid x,y_{<t}).$$

Хотя первый класс называется `Perplexity`, он возвращает **среднюю отрицательную log-probability**, без экспоненты. Обычная перплексия равнялась бы $\exp(u_i^{Perplexity})$. `MaximumSequenceProbability` тоже возвращает не вероятность, а отрицательную log-probability всей последовательности.

Для `log_likelihoods = [-0.05, -0.02]` получаем Perplexity `0.035`, MSP `0.07`. Это низкая неожиданность сгенерированных токенов для модели, но не доказательство правильности ответа.

MSP суммирует вклад токенов и потому зависит от длины сильнее, чем средняя Perplexity. В двухфазном режиме log-probabilities вычисляются отдельным teacher-forced Transformers-проходом по токенам из vLLM. Они не являются непосредственными scores decode-фазы vLLM.

### 10.3 AttentionScore и длина генерации

Для сохранённых диагоналей среднего слоя локальный оценщик вычисляет:

$$u_i^{AttentionScore}=-\frac{1}{H}\sum_{h=1}^{H}\frac{1}{T_i}\sum_{t=1}^{T_i}\log(a_{h,t,t}+10^{-12}).$$

Неконечные элементы диагонали отбрасываются внутри оценки головы; результаты голов усредняются с обработкой `NaN`. Если attention для примера отсутствует, его UE будет `NaN`. При полностью недоступном attention оценщик пропускается либо не даёт UE.

Для одной головы и диагонали `[0.9, 0.85, 0.95]` score примерно `0.106`; для `[0.1, 0.05, 0.2]` — `2.303`. Во втором случае диагональные веса меньше. Однако score сам по себе не измеряет правильность или «качество рассуждения».

Логарифмы усредняются по числу конечных элементов диагонали каждой головы. При полностью конечных данных это деление на длину `T_i` в формуле выше. Повторение той же диагонали не меняет score. Нормализация убирает механическую зависимость от числа слагаемых, но не гарантирует статистической независимости от длины: сравнение с `AnswerLength` остаётся полезным. Старые результаты с суммой по токенам, BERTScore-Precision или F1 без кириллицы требуют повторного запуска `evaluate.py`; исходные генерации можно использовать повторно.

Отсутствующий `\boxed{}` часто связан с незавершённой генерацией. Если такие ответы одновременно длинные и неправильные, оценщик может хорошо отделять их от остальных, но плохо различать правильные и неправильные **завершённые** ответы. Для этого сравнивают оценки с фильтром пустых ответов и без него, отдельно указывая оставшийся `N`.

### 10.4 PRR: насколько полезно отклонять сомнительные ответы

PRR отвечает на практический вопрос: повысится ли среднее качество, если не принимать самые сомнительные ответы? После сортировки по возрастанию UE сохраняются сначала самые уверенные примеры, а затем добавляются менее уверенные. `PredictionRejectionArea()` усредняет качество по этим префиксам.

Пусть качество пяти ответов равно `[1, 0, 1, 0, 1]`, а UE — `[0.5, 3.2, 0.8, 4.1, 0.3]`. Сортировка даёт качество `[1, 1, 1, 0, 0]`. После отклонения двух самых сомнительных ответов точность оставшихся равна `1.0`.

Среднее по пяти префиксам в этом примере:

$$\mathrm{PRR}=\frac{1+1+1+3/4+3/5}{5}=0.87.$$

Это oracle-порядок для данных бинарных меток, поэтому при невырожденной нормализации `PRR_norm=1`. Значение около `0` соответствует случайному ранжированию, отрицательное — ранжированию хуже случайного. Для непрерывного качества учитывается его MinMax-нормализация, а для постоянного качества oracle/random могут выродиться.

### 10.5 AUROC и bootstrap-интервал

AUROC сравнивает пары правильных и неправильных ответов: как часто правильный ответ имеет меньшую UE? Совпадающие scores дают половину выигрыша.

| Пример | Правильность | UE |
|---|---|---|
| A | 1 | 0.3 |
| B | 0 | 2.8 |
| C | 1 | 0.5 |
| D | 0 | 0.4 |

Из четырёх пар A–B, A–D, C–B, C–D три упорядочены правильно. AUROC равен `0.75`. Если UE примера D станет `3.0`, все пары будут упорядочены правильно и AUROC станет `1.0`.

`0.5` соответствует отсутствию различения в среднем, ниже `0.5` — обратной ориентации ранжирования. Это **не мера калибровки вероятностей**. На выборке только из правильных или только из неправильных ответов AUROC не определён.

`--auroc-bootstrap 2000` добавляет 95%-интервал, который показывает вариативность AUROC при повторной выборке примеров из текущего набора. Широкий интервал означает неточность оценки на имеющихся данных. Он не учитывает новые seeds генерации, другие модели или датасеты. Пересечение двух отдельных интервалов само по себе не является парным тестом различия оценщиков; такой тест текущий CLI не реализует.

### 10.6 ECE: ошибка после нормализации уверенности

Текущая реализация сначала переводит UE в confidence и MinMax-нормализует его **на используемой выборке**. Для непостоянной UE это эквивалентно:

$$c_i=\frac{\max_j u_j-u_i}{\max_j u_j-\min_j u_j}.$$

После этого используются 20 равномерных бинов и считается:

$$\mathrm{ECE}=\sum_{b=1}^{B}\frac{n_b}{N}\left|\bar a_b-\bar c_b\right|,$$

где $\bar a_b$ — средняя бинарная правильность, $\bar c_b$ — средняя нормализованная уверенность в бине. Для постоянных scores MinMaxScaler возвращает нули.

Например, если в двух заполненных бинах находятся по 50% примеров, средние confidence равны `0.25` и `0.75`, а accuracy — `0.4` и `0.8`, вклад в ECE равен `0.5 × 0.15 + 0.5 × 0.05 = 0.10`.

Меньше ECE — меньше расхождение **для данного преобразования и данной выборки**. Полученные confidence не являются исходными вероятностями правильности модели. Даже PTrue здесь проходит MinMax-нормализацию, а не оценивается напрямую как вероятность `exp(-UE)`. При смене выборки или фильтрации могут измениться границы нормализации, поэтому переносить значения ECE между экспериментами без учёта этих настроек нельзя.

### 10.7 Как сравнивать результаты

Фиксируйте набор генераций, метрику качества, её порог, режим фильтрации и `N`. Затем сравнивайте UE-оценщики по AUROC/PRR, включая `AnswerLength`; ECE интерпретируйте с учётом его нормализации. Для `math` полезно просмотреть примеры изменившихся меток, поскольку парсер поддерживает лишь часть математических форматов.

Фильтр пустых ответов меняет исследуемый вопрос: без него оценивается весь поток генераций, с ним — способность различать качество среди ответов с извлечённым финальным результатом. Оба среза могут быть полезны, если явно указывать их состав. Наличие высоких AUROC/PRR само по себе не доказывает, что оценщик использует информацию сложнее длины.

---

## 11. Как добавить / убрать метрику

### Добавление модуля

Создайте файл `src/metrics/mean_uncertainty.py` с классом-наследником `MetricModule`. Например, ниже приведён полностью определённый диагностический модуль, возвращающий среднюю конечную UE текущей строки:

```python
from typing import Dict, List, Optional

import numpy as np

from .base import MetricContext, MetricModule


class MeanUncertaintyMetric(MetricModule):
    @property
    def name(self) -> str:
        return "mean_uncertainty"

    @property
    def columns(self) -> List[str]:
        return ["MeanUE"]

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if ctx.uncertainty is None:
            return {"MeanUE": None}
        values = np.asarray(ctx.uncertainty, dtype=np.float64)
        values = values[np.isfinite(values)]
        return {"MeanUE": float(values.mean()) if values.size else None}
```

Его `order` унаследован от `MetricModule` и равен `20`. Новый процесс обнаружит модуль автоматически. Средняя UE помогает диагностировать масштаб конкретного оценщика, но напрямую сравнивать её между разными оценщиками нельзя.

Возвращаемые ключи должны соответствовать смыслу `columns`; таблица текущего runner фактически строится по ключам словарей `compute()`. Если нужны пользовательские флаги, их необходимо добавить в `evaluate.parse_args()` и передать в создаваемый им `fake_args`: одного `add_cli_args()` внутри плагина недостаточно.

`QualityMetric` с `order=0` готовит общий контекст. Остальные модули читают его копию после расчёта активного UE и применения масок. Если новая метрика должна использовать тот же отфильтрованный набор, берите `ctx.uncertainty`, `ctx.quality_scores` и `ctx.binary_quality`: `preds`, `golds`, `stats` и другие поля runner общей маской не сокращает.

### Отключение модуля

Переместите файл за пределы `src/metrics/` или измените отбор модулей/метрик в коде. **Добавление `_` к имени файла не отключает его**: текущий `discover_metrics()` не проверяет этот префикс. После изменения набора плагинов запускайте новый процесс, поскольку реестр кэшируется.

Если расчёт неприменим, возвращайте `None` под ожидаемым ключом. Это даёт `N/A` в таблице и сохраняет различие между отсутствующей оценкой и числом `0`.

---

## 12. Полный пример запуска и разбор выходных данных

Команды запускаются из корня репозитория в окружении с зависимостями проекта и инициализированным `lm-polygraph`. Генерация требует доступной модели и подходящих вычислительных ресурсов.

### 12.1 Генерация небольшой выборки

```bash
python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --prompt-config qwen_math \
  --generation-backend transformers \
  --batch-size 4 \
  --limit 100 \
  --seed 42 \
  --output results/gsm8k_1_5b_demo/generations.json
```

Здесь backend выбран явно. Для двухфазного режима замените `transformers` на `vllm` при установленном vLLM. В обоих случаях генерация пытается сохранить attention, поэтому соответствующая строка оценки появится только при успешном сборе.

### 12.2 Повторная оценка без загрузки LLM

Сначала сохраните результат с исходным определением правильности и всеми ответами:

```bash
python evaluate.py \
  --generations results/gsm8k_1_5b_demo/generations.json \
  --quality-metric accuracy \
  --output results/gsm8k_1_5b_demo/metrics_exact_all.md \
  --ue-scores-output results/gsm8k_1_5b_demo/ue_exact_all.parquet
```

Затем оцените тот же набор с математической эквивалентностью, фильтром пустых финальных ответов и интервалом AUROC:

```bash
python evaluate.py \
  --generations results/gsm8k_1_5b_demo/generations.json \
  --quality-metric math \
  --exclude-empty-answers \
  --auroc-bootstrap 2000 \
  --output results/gsm8k_1_5b_demo/metrics_math_answered.md \
  --ue-scores-output results/gsm8k_1_5b_demo/ue_math_answered.parquet
```

Второй запуск меняет сразу определение правильности и состав UE-выборки. Чтобы отделить эти эффекты, дополнительно запустите `--quality-metric math` без фильтра либо `--quality-metric accuracy` с фильтром, сохраняя каждый вариант в отдельные файлы. Новый инференс для этого не нужен.

### 12.3 Оба варианта PTrue

```bash
python evaluate.py \
  --generations results/gsm8k_1_5b_demo/generations.json \
  --model-config qwen2_5_math_1_5b \
  --quality-metric math \
  --exclude-empty-answers \
  --auroc-bootstrap 2000 \
  --p-true-source both \
  --p-true-batch-size 1 \
  --output results/gsm8k_1_5b_demo/metrics_math_ptrue.md \
  --ue-scores-output results/gsm8k_1_5b_demo/ue_math_ptrue.parquet \
  2> results/gsm8k_1_5b_demo/evaluate_ptrue.log
```

Model config должен описывать модель, использованную при генерации, включая квантизацию. В этом запуске LLM загружается повторно, поскольку PTrue выполняет новые запросы к модели.

### 12.4 Как читать таблицу

При включённом bootstrap и наличии двух классов хотя бы у одного оценщика таблица содержит:

| Колонка | Значение |
|---|---|
| `Model`, `Dataset` | Имена из metadata генерации |
| `QualityMetric` | Выбранное определение качества |
| `N` | Число примеров после масок UE конкретной строки |
| `Estimator` | Например, `Perplexity`, `AttentionScore (layer=0)`, `PTrue(final_answer)`, `AnswerLength` |
| `Accuracy`, `MeanQuality` | Качество по всем исходным примерам; не пересчитывается после фильтра |
| `AUROC`, `AUROC_low`, `AUROC_high` | Ранжирование правильных/неправильных и опциональные границы интервала |
| `ECE` | Ошибка для MinMax-нормализованной уверенности; у AnswerLength — `N/A` |
| `PRR`, `PRR_norm` | Полезность отклонения сомнительных ответов |

`N/A` означает отсутствие результата (`None`), а `nan` — полученное нечисловое значение. Если `N` у PTrue меньше, чем у остальных оценщиков, сравнение относится к разным подвыборкам; точный состав восстанавливается по Parquet.

### 12.5 Пакетные и специализированные runner-скрипты

```bash
bash scripts/run_all.sh --limit 100 --skip-existing
bash scripts/run_all.sh --generation-backend transformers --p-true-batch-size 1
```

`run_all.sh` обходит только раскомментированные элементы массивов `MODELS` и `DATASETS`, а не все YAML-конфиги. Он задаёт `HF_HOME=/workspace/.cache/huggingface`, что нужно учитывать вне devcontainer. `--skip-existing` пропускает генерацию существующего JSON, но оценка запускается снова. Wrapper передаёт `--quality-metric f1` и `--model-config`, поэтому включает PTrue с финальным ответом. Новые `--quality-metric math`, `--exclude-empty-answers` и `--auroc-bootstrap` этот wrapper не принимает; для них вызывайте `evaluate.py` напрямую.

В репозитории есть [скрипт запуска Gemma 4 на GSM8K](../scripts/run_gemma4_gsm8k.sh).
Он использует весь тестовый сплит, проверяет наличие модели в локальном кэше
Hugging Face и сохраняет сведения об окружении. Перед запуском задайте
`CUDA_VISIBLE_DEVICES`, укажите `HF_HOME` с кэшированной моделью и при
необходимости переопределите `PYTHON`. По умолчанию скрипт ищет Python в
`.venv-gemma4/bin/python`. Настройки генерации и оценки заданы в самом скрипте.

Для запуска Gemma 4 на других датасетах вызывайте `generate.py` с нужным
`--dataset` и `--model-config gemma4_26b_a4b_it`, затем передавайте полученный
JSON в `evaluate.py`. Скрипт `scripts/run_gemma4_all.py` существует как
локальный вспомогательный файл и при клонировании репозитория недоступен.

---

## Приложение: Диаграмма потока данных

```mermaid
flowchart TD
    cfg["YAML + CLI + источник датасета"] --> select["Загрузка split → selection → limit"]
    select --> prompts["Task prompts + golds + source_indices"]
    prompts --> chat["Chat template + prompt token IDs"]
    chat --> backend{"Backend генерации"}
    backend -->|vllm| decode["vLLM decode → text + token IDs"]
    decode --> score["Transformers teacher-forced log-probs + attention"]
    backend -->|transformers| tf["Transformers decode + scoring/attention"]
    score --> saved["generations.json + sparse .attn.npz"]
    tf --> saved
    saved --> quality["QualityMetric: качество всех примеров"]
    saved --> ue["Perplexity / MSP / AttentionScore / AnswerLength"]
    saved --> ptrue["PTrue: отдельная загрузка LLM, final/full"]
    quality --> masks["Маски: finite PTrue + опционально непустой preds"]
    ue --> masks
    ptrue --> masks
    masks --> metrics["PRR + AUROC/интервал + подходящий ECE"]
    quality --> table["Таблица: качество всех + UE-метрики выбранных"]
    metrics --> table
    masks --> parquet["Per-sample UE + is_finite + used_in_metrics"]
```
