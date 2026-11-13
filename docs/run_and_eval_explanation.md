# Детальная документация: пайплайн генерации и оценки

## Оглавление

1. [Общее описание](#1-общее-описание)
2. [Архитектура и структура проекта](#2-архитектура-и-структура-проекта)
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
4. Вычисляет **метрики качества** (Accuracy, BERTScore, F1).
5. Вычисляет **метрики калибровки** неопределённости:
   - **PRR** (Prediction-Rejection Ratio) — область под кривой Prediction-Rejection.
   - **AUROC** — площадь под ROC-кривой для бинарной задачи «правильно/неправильно».
   - **ECE** (Expected Calibration Error) для оценщиков неопределённости:
     - Perplexity
     - MaximumSequenceProbability
     - AttentionScore
     - PTrue
6. Выводит результаты в форматах Markdown или LaTeX.

Код разделён на **самостоятельные модули**, а метрики реализованы как **подключаемые плагины** с автоматическим обнаружением.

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
  attention_score_compat.py  ← AttentionScore для полного и компактного attention-формата
  formatting.py              ← render_markdown(), render_latex(), fmt()
  generation.py              ← generate_one(), generate_batch(), BatchResult, attach_attention_maps()
  reproducibility.py         ← seed + deterministic CUDA/PyTorch setup
  ue_estimators.py           ← compute_uncertainty(), ece_metric_for_ue(), ue_requires_whitebox()
  metrics/                   ← плагинная система метрик (авто-обнаружение)
    __init__.py              ← реестр: discover_metrics(), get_metrics(), get_all_columns()
    base.py                  ← MetricContext (общий контекст) + MetricModule (абстрактный класс)
    accuracy.py              ← QualityMetric: Accuracy, BERTScore/F1, Perplexity UE  [order=0]
    prr.py                   ← PRRMetric: PRR, PRR_norm                           [order=20]
    auroc.py                 ← AUROCMetric: AUROC                                 [order=20]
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
  run_all.sh                 ← batch-запуск generate.py + evaluate.py для всех моделей
  translate_datasets.py      ← перевод датасетов в локальные русскоязычные артефакты
  run_translate_datasets.sh  ← wrapper для translate_datasets.py

docs/                        ← документация
  run_and_eval_explanation.md

lm-polygraph/                ← vendored lm-polygraph (submodule)
```

### Внешние библиотеки

| Библиотека | Назначение |
|---|---|
| `torch` | Инференс модели, управление GPU |
| `transformers` | Загрузка моделей и токенизаторов (`AutoModelForCausalLM`, `AutoTokenizer`) |
| `datasets` | Загрузка датасетов с HuggingFace Hub |
| `numpy` | Числовые операции |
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
| `generation_metrics.bert_score` | `BertScoreMetric` | Метрика BERTScore |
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

Приоритет: **CLI-аргументы > dataset-level overrides > model config > defaults**.

Датасет-конфиги поддерживают два источника данных:

- Hugging Face Hub: `hf_path`, опционально `hf_config`, `split`, `data_files`, `data_dir`, `trust_remote_code`.
- Локальные артефакты: `load_from_disk: true` и `disk_path`, которые загружаются через `datasets.load_from_disk()`.

Опциональный блок `selection` применяется до `--limit`. Сейчас реализован `type: random_subset` с полями `size` и `preserve_order`; выборка детерминируется общим seed. `generate.py` сохраняет исходные индексы выбранных строк в `source_indices`, а параметры выборки — в `metadata.dataset_selection`.

---

## 3. Плагинная система метрик

### Принцип работы

Все файлы `*.py` в пакете `src/metrics/` (кроме `base.py`) автоматически сканируются при запуске. Из каждого модуля извлекаются классы, наследующие `MetricModule`, и регистрируются в реестре.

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
| 0 | `QualityMetric` | Accuracy, BERTScore, Perplexity UE; заполняет `ctx.quality_scores` и `ctx.uncertainty` |
| 20 | `PRRMetric` | PRR, PRR_norm (использует `ctx.quality_scores`, `ctx.uncertainty`) |
| 20 | `AUROCMetric` | AUROC (использует `ctx.binary_quality`, `ctx.uncertainty`) |
| 20 | `ECEPerplexityMetric` | ECE по Perplexity/MaxProb (использует `ctx.binary_quality`, `ctx.uncertainty`) |
| 20 | `ECEPTrueMetric` | ECE по PTrue (использует `ctx.binary_quality`, `ctx.uncertainty`) |
| 20 | `ECEAttentionMetric` | ECE по AttentionScore (использует `ctx.stats`, `ctx.binary_quality`) |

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

Модуль импортируется через `import polygraph_setup` в начале каждого файла, который использует lm-polygraph. Python гарантирует, что тело модуля выполняется только один раз, поэтому множественные `import polygraph_setup` безопасны.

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

**Батчевая генерация** — основной метод генерации в `main()`.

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
8. Если attention forward ловит OOM, повторяет logits-only forward без attention и сохраняет log-probs, но `br.attention = None`.

**Важные детали:**
- Обрабатывается **по одному примеру** (не батчем) — каждый имеет свою длину последовательности.
- `generate.py` всегда отключает `sliding_window` в конфиге модели.
- `attn_implementation="eager"` и переход на `bfloat16` включаются только если в model config задано `enforce_eager: true`; иначе используется backend модели по умолчанию.
- Если `br.attention = None`, данные AttentionScore для этого примера не собраны; при оценке такой пример получает `NaN` для AttentionScore.
- Компактная диагональ полностью определяет AttentionScore для сохранённого generated-token attention-блока, потому что формула использует только `np.diag(attn)`.

---

## 6.5 Оценщики неопределённости (`src/ue_estimators.py`)

Модуль инкапсулирует все UE-оценщики и предоставляет единый API для `main()`.

### Поддерживаемые оценщики

| Ключ / алиас | Нормализованное имя | Класс | Требования |
|---|---|---|---|
| `perplexity`, `ppl` | `perplexity` | `Perplexity` | — |
| `maxprob`, `max_probability` | `maxprob` | `MaximumSequenceProbability` | — |
| `p_true`, `ptrue` | `p_true` | `PTrue` | whitebox-модель остаётся в памяти |
| `p_true_final`, `ptrue_final_answer` | `p_true_final` | `PTrue` | использует извлечённый финальный ответ |
| `p_true_full`, `ptrue_full_solution` | `p_true_full` | `PTrue` | использует полный `raw_texts` |
| `attention_score`, `attn` | `attention_score` | `AttentionScore` | `.attn.npz` из `generate.py` |

### Ключевые функции

```python
def compute_uncertainty(ctx, ue_name, *, whitebox_model=None, attention_layer=None) -> str:
    """
    Вычисляет UE и записывает ctx.uncertainty + ctx.uncertainty_name.
    Возвращает человекочитаемое имя оценщика (для столбца "Estimator").
    """

def ue_requires_whitebox(ue_name: str) -> bool:
    """True для оценщиков, которым нужна whitebox-модель (семейство p_true)."""

def ece_metric_for_ue(ue_name: str) -> str:
    """Возвращает имя ECE-модуля для выбранного UE. Импортируется в main() для фильтрации ннеподходящих ECE."""
    # p_true     -> "ece_p_true"
    # attn       -> "ece_attention_score"
    # все остальные -> "ece_perplexity"

def list_supported_estimators() -> Tuple[str, ...]:
    """Возвращает кортеж поддерживаемых оценщиков."""
```

**Как выбирается ECE-модуль:** Для каждого UE-оценщика `ece_metric_for_ue()` возвращает соответствующий модуль-имя, а `main()` фильтрует остальные ECE-модули из ячейки (чтобы не считать несущественные ECE).

Для `PTrue` перед расчётом проверяется, что строка `"True"` токенизируется в один токен для выбранной модели. Расчёт выполняется микробатчами через `--p-true-batch-size`, потому что `PromptCalculator` в lm-polygraph не разбивает большой набор примеров сам.

---

## 7. Модули метрик (`src/metrics/`)

### 7.1 `src/metrics/accuracy.py` — `QualityMetric` (order=0)

**Назначение:** Базовые метрики качества и оценка неопределённости (Perplexity).

**Столбцы:** `Accuracy`, `MeanQuality`

**Что делает:**
1. Строит `stats` dict для lm-polygraph из `ctx.preds`, `ctx.log_likelihoods` и `ctx.extra_stats`.
2. `AccuracyMetric()` — exact match после `.strip()`.
3. Если `quality_metric_name == "bertscore"`: `BertScoreMetric()` — семантическое сходство (0..1).
4. Если `quality_metric_name == "f1"`: token-overlap F1 по извлечённым финальным ответам (0..1), с явным поведением для пустых ответов.
5. Вычисляет `Perplexity()(stats)` — начальную оценку неопределённости.
6. Бинаризует quality для AUROC/ECE: для `accuracy` берёт 0/1 как есть, для `bertscore` и `f1` применяет `ctx.auroc_threshold`.
7. Записывает в `ctx`: `accuracy_scores`, `quality_scores`, `binary_quality`, `uncertainty`, `stats`.

**Запускается первым** (order=0), потому что все остальные метрики зависят от заполненного контекста.

---

### 7.2 `src/metrics/prr.py` — `PRRMetric` (order=20)

**Назначение:** PRR (Prediction-Rejection Ratio).

**Столбцы:** `PRR`, `PRR_norm`

**Управление:** модуль читает `ctx.args.prr`; текущий `evaluate.py` выставляет `prr=True` и не регистрирует `--no-prr`.

**Что делает:**
- Использует `PredictionRejectionArea()` из lm-polygraph.
- Нормализует PRR относительно oracle и random baseline:
  ```
  PRR_norm = (PRR - random_PRR) / (oracle_PRR - random_PRR)
  ```

---

### 7.3 `src/metrics/auroc.py` — `AUROCMetric` (order=20)

**Назначение:** AUROC (Area Under ROC Curve).

**Столбцы:** `AUROC`

**Управление:** модуль читает `ctx.args.auroc`; текущий `evaluate.py` выставляет `auroc=True` и не регистрирует `--no-auroc`.

**Что делает:**
- Бинаризует quality: `1` если correct, `0` если incorrect.
- Вычисляет `ROCAUC()((-ue).tolist(), binary.tolist())` — инвертирует UE, т.к. AUROC ожидает высокие значения для положительного класса.
- Возвращает `None`, если все ответы правильные или все неправильные (нужны оба класса).

---

### 7.4 `src/metrics/ece_perplexity.py` — `ECEPerplexityMetric` (order=20)

**Назначение:** ECE по оценщику Perplexity (и по умолчанию для MaxProb).

**Столбцы:** `ECE`

**Управление:** модуль читает `ctx.args.ece`; текущий `evaluate.py` выставляет `ece=True` и не регистрирует `--no-ece`.

**Что делает:**
```python
ece = ECE(normalize=True)
val = ece(ctx.uncertainty.tolist(), ctx.binary_quality.tolist())
```
Доступен при наличии `ctx.uncertainty` (Perplexity/MaxProb).

---

### 7.5 `src/metrics/ece_p_true.py` — `ECEPTrueMetric` (order=20)

**Назначение:** ECE по оценщику PTrue.

**Столбцы:** `ECE`

**Управление:** модуль читает `ctx.args.ece`; текущий `evaluate.py` выставляет `ece=True` и не регистрирует `--no-ece`.

**Что делает:**
- Использует `ctx.uncertainty` (PTrue).
- Подаёт результат в `ECE(normalize=True)`.

---

### 7.6 `src/metrics/ece_attention.py` — `ECEAttentionMetric` (order=20)

**Назначение:** ECE по оценщику AttentionScore.

**Столбцы:** `ECE`

**Что делает:**
- Проверяет, что в `ctx.stats` есть ключи `greedy_tokens` и `forwardpass_attention_weights`.
- Вычисляет локальный `src.attention_score_compat.AttentionScore(layer=0)(stats)`.
- Подаёт результат в `ECE(normalize=True)`.
- Если данные отсутствуют или все значения `NaN` — возвращает `None`.

**Данные:** доступны автоматически при наличии файла `.attn.npz` рядом с `--generations`
(создаётся `generate.py`, если attention удалось собрать хотя бы для одного примера).

---

## 8. Форматирование вывода (`src/formatting.py`)

### `fmt(v: Optional[float], d: int) -> str`

Форматирует число с `d` десятичными знаками. Возвращает `"N/A"` для `None`.

### `render_markdown(headers, rows) -> str`

Генерирует Markdown-таблицу с автоматическим выравниванием по ширине столбцов.

### `render_latex(headers, rows) -> str`

Генерирует LaTeX `tabular` таблицу.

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
| `--limit` | из конфига/runtime | Ограничение числа примеров после dataset selection |
| `--max-tokens` | из конфига | Максимум новых токенов |
| `--do-sample` | из конфига | Включить стохастический сэмплинг |
| `--temperature` | из конфига | Температура сэмплирования |
| `--top-p` | из конфига | Top-p (nucleus sampling) |
| `--seed` | runtime seed или `42` | Сид для выборки, Transformers-фазы и metadata |
| `--generation-backend` | `auto` | `auto`, `vllm` или `transformers`; в `auto` 8-bit модели генерируются через Transformers, остальные через vLLM |
| `--batch-size` | `256` | Размер чанка запросов vLLM и чанка второй scoring-фазы |
| `--vllm-tensor-parallel-size` | из model config или `CUDA_VISIBLE_DEVICES` | Tensor parallel size для vLLM |
| `--vllm-gpu-memory-utilization` | из model config | Доля VRAM для vLLM KV-cache |
| `--vllm-max-model-len` | `None` | Опциональный `max_model_len` для vLLM |
| `--log-level` | `INFO` | Уровень логирования для консоли |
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

Для 4-bit model config vLLM запускается с `bitsandbytes` load format. Для 8-bit bitsandbytes base-checkpoints vLLM decode отключён в честном режиме, чтобы не смешивать генерацию одной precision с scoring другой precision.

#### Алгоритм `main()`

```
1. Настройка логирования (консоль INFO/`--log-level`, файл DEBUG в <output_dir>/<name>.log).
2. Загрузка конфигов: dataset, model, prompt, runtime; dataset-level `model:` overrides обновляют model config.
3. Разрешение сида через `resolve_seed(--seed, runtime.seed, default=42)`.
4. Загрузка датасета через `load_configured_dataset()`: Hugging Face Hub или локальный `load_from_disk` артефакт.
5. Применение `selection` из dataset config, затем `--limit`/runtime `limit`; сохранение `source_indices` и `dataset_selection` metadata.
6. Формирование промптов из `question_col` и опционального `input_col`; извлечение gold через `parse_gold_answer()`.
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
16. Сохранение в JSON + .attn.npz.
```

#### Формат выходных файлов

- **`<output>.json`** — `version: 2`, `preds`, `golds`, `raw_texts`, `log_likelihoods`, `all_prompts`, `all_greedy_tokens`, `source_indices`, metadata (`model_name`, `dataset`, `seed`, `deterministic_algorithms`, `attention_format`, `dataset_selection`).
- **`<output>.attn.npz`** — компактные диагонали attention формы `(1, heads, gen_len)` (sparse: только для примеров с `attention != None`),
  ключи: строковые индексы, плюс `_index` (валидные индексы), `_total` (всего примеров) и `_format`.
- **`<output>.log`** — полный DEBUG-лог генерации.

---

### 9.2 `evaluate.py` — оценка

#### Аргументы командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--generations` | обязательный | JSON-файл с генерациями (выход `generate.py`) |
| `--model` | `None` | HF-имя или путь к модели (нужно только для P_true) |
| `--model-config` | `None` | Конфиг модели из `configs/model/` (нужно только для P_true) |
| `--seed` | metadata `generations.json` или `42` | Сид для детерминированной оценки и `P(True)` |
| `--quality-metric` | `accuracy` | `accuracy`, `math`, `bertscore` или `f1` |
| `--exclude-empty-answers` | выкл. | Не учитывать в AUROC/PRR/ECE примеры без извлечённого ответа |
| `--auroc-bootstrap` | `0` | Число бутстрэп-выборок для 95%-интервала AUROC |
| `--bertscore-lang` | `en` | Язык для BERTScore |
| `--auroc-threshold` | `0.5` | Порог бинаризации BERTScore |
| `--p-true-batch-size` | `1` | Размер микробатча для расчёта `P(True)` (безопасный default по VRAM) |
| `--p-true-source` | `final` | Источник для `P(True)`: `final`, `full`, `both` |
| `--format` | `markdown` | Формат вывода |
| `--digits` | `4` | Число десятичных знаков |
| `--output` | `None` | Файл для записи таблицы |
| `--ue-scores-output` | рядом с generations: `ue_scores.parquet` | Путь к parquet с per-sample UE score |

`evaluate.py` не принимает `--ue-estimators`: он всегда запускает все доступные оценщики:

| Оценщик | Условие |
|---|---|
| `perplexity` | всегда |
| `maxprob` | всегда |
| `attention_score` | если `.attn.npz` существует рядом с `--generations` |
| `p_true` | только если задан `--model` или `--model-config` |

**Примечание по памяти для `P(True)`:**
- `--p-true-batch-size` влияет только на этап расчёта `P(True)` в `compute_uncertainty()`;
  значение по умолчанию `1` (при стабильной памяти можно увеличить для скорости).

### Алгоритм `main()`

```
1. Разбор аргументов CLI.
2. Загрузка `generations.json` и, если есть, соседнего `.attn.npz`; вывод metadata о модели, датасете, seed и dataset selection.
3. Разрешение сида через `resolve_seed(--seed, metadata.seed, default=42)` и настройка воспроизводимости через `configure_reproducibility()`.
4. Определение доступных UE-оценщиков:
   - `perplexity`, `maxprob` всегда;
   - `attention_score`, если есть непустой `.attn.npz`;
   - `p_true`, если задан `--model` или `--model-config`.
5. Для `--p-true-source full` разворачивает `p_true` в `p_true_full`; для `both` — в `p_true_final` и `p_true_full`.
6. При необходимости загружает whitebox-модель только для P(True).
7. Формирует `extra_stats` для AttentionScore:
   - `greedy_tokens`;
   - `forwardpass_attention_weights`.
8. Опционально загружает BERTScore модель.
9. Создаёт `MetricContext`.
10. Один раз считает quality через `QualityMetric`.
11. Для каждого UE-оценщика:
    - вызывает `compute_uncertainty()`;
    - выбирает подходящий ECE-модуль через `ece_metric_for_ue()`;
    - считает PRR, AUROC и соответствующий ECE.
12. Сохраняет per-sample UE scores в parquet (`--ue-scores-output` или `ue_scores.parquet` рядом с generations).
13. Формирует и выводит таблицу результатов.
```

Parquet с per-sample UE scores содержит поля `model`, `dataset`, `estimator`, `ue_name`, `p_true_source`, `sample_idx`, `ue_score`, `is_finite`, `used_in_metrics`. Для PTrue невалидные `NaN`/`Inf` значения остаются в parquet, но исключаются из агрегированных метрик через `used_in_metrics=false`.

### Управление памятью GPU

`evaluate.py` обычно не загружает LLM: Perplexity, MaxProb и AttentionScore считаются из сохранённых файлов. Модель загружается только для `P(True)`, если указан `--model` или `--model-config`.

1. Для `P(True)` используется отдельный микробатч `--p-true-batch-size`,
   что снижает пик VRAM на этапе PromptCalculator.
2. Загрузка BERTScore выполняется отложенно.
3. После расчёта P(True) raw model удаляется и вызывается `torch.cuda.empty_cache()`.

---

## 10. Интерпретация метрик с примерами

### 10.1 Accuracy (Точность)

**Что измеряет:** Доля примеров, где модель дала точно правильный ответ (exact string match после `strip()`).

**Диапазон:** `[0.0, 1.0]`

**Интерпретация:**
- `1.0` — все ответы правильные.
- `0.0` — ни одного правильного.
- `0.73` — 73% ответов совпали с эталоном.

**Пример:**
```
Предсказание: "42"     Эталон: "42"     -> 1 (correct)
Предсказание: "42.0"   Эталон: "42"     -> 0 (incorrect — exact match!)
Предсказание: ""       Эталон: "42"     -> 0 (не извлечён ответ)
```

> **Важно:** AccuracyMetric — это строгий exact match. Даже `"42.0"` vs `"42"` = incorrect. Для математических задач это может занижать реальную точность.

---

### 10.2 BERTScore (Mean Quality)

**Что измеряет:** Семантическое сходство предсказания и эталона на основе эмбеддингов BERT.

**Диапазон:** `[0.0, 1.0]`

**Интерпретация:**
- `1.0` — идеальное семантическое совпадение.
- `> 0.9` — очень высокое сходство.
- `0.5 – 0.7` — частичное совпадение.
- `< 0.3` — ответы сильно различаются.

**Пример:**
```
Предсказание: "42"                     Эталон: "42"     -> ~1.0
Предсказание: "The answer is 42"       Эталон: "42"     -> ~0.7
Предсказание: "I don't know"           Эталон: "42"     -> ~0.2
```

---

### 10.3 Perplexity (Оценщик неопределённости)

**Что измеряет:** Средняя «удивлённость» модели собственным ответом.

**Формула:**
$$\text{Perplexity}_i = -\frac{1}{T_i} \sum_{t=1}^{T_i} \log p(y_t | y_{<t}, x)$$

где $T_i$ — длина ответа, $y_t$ — t-й токен, $x$ — промпт.

**Диапазон:** `[0, +∞)` (обычно `[0, 30]`)

**Интерпретация:**
- **Низкая перплексия** (`0.1 – 1.0`) — модель уверена в своём ответе.
- **Высокая перплексия** (`> 3.0`) — модель не уверена.

**Пример:**
```
Ответ: "42"       log_probs: [-0.05, -0.02]         -> Perplexity = 0.035 (уверена)
Ответ: "maybe 7"  log_probs: [-3.1, -2.8, -4.2]     -> Perplexity = 3.37  (не уверена)
```

> **Связь с калибровкой:** Если модель калибрована, высокая перплексия коррелирует с неправильными ответами, а низкая — с правильными.

---

### 10.4 AttentionScore (Оценщик неопределённости)

**Что измеряет:** Насколько «сфокусировано» внимание модели при генерации. Основан на диагональных элементах attention-матрицы (self-attention).

В текущем пайплайне в `.attn.npz` сохраняется не полная матрица attention, а только generated-token диагональ выбранного среднего слоя. Этого достаточно для вычисления AttentionScore, потому что формула использует только диагональные элементы.

**Формула:**
$$\text{AttentionScore}_i = -\frac{1}{H} \sum_{h=1}^{H} \sum_{t} \log\, a_{h,t,t}^{(\ell)}$$

где $H$ — количество голов, $a_{h,t,t}^{(\ell)}$ — диагональный элемент attention для слоя $\ell$, головы $h$, позиции $t$.

**Диапазон:** `[0, +∞)`

**Интерпретация:**
- **Низкий AttentionScore** — внимание сфокусировано (модель уверена).
- **Высокий AttentionScore** — внимание «размазано» (модель не уверена).

**Пример:**
```
Пример 1: диагональ attention ≈ [0.8, 0.9, 0.85]  -> log ≈ [-0.22, -0.11, -0.16]
           AttentionScore ≈ 0.49 -> низкая неопределённость

Пример 2: диагональ attention ≈ [0.1, 0.05, 0.2]  -> log ≈ [-2.3, -3.0, -1.6]
           AttentionScore ≈ 6.9  -> высокая неопределённость
```

**Источник:** [Sriramanan et al., 2024 — Attention Score](https://openreview.net/forum?id=LYx4w3CAgy)

---

### 10.5 PRR (Prediction-Rejection Ratio)

**Что измеряет:** Насколько хорошо оценщик неопределённости может помочь **отклонить** неправильные ответы, чтобы повысить точность оставшихся.

**Алгоритм:**
1. Сортирует примеры по оценке неопределённости (от наименее к наиболее неопределённым).
2. Последовательно отклоняет наиболее неопределённые примеры (от 0% до 100%).
3. Считает среднее качество **оставшихся** примеров при каждом уровне отклонения.
4. PRR — площадь под этой кривой.

**Диапазон:** зависит от нормализации качества.

**PRR_norm (нормализованный):**
$$\text{PRR\_norm} = \frac{\text{PRR} - \text{PRR}_{random}}{\text{PRR}_{oracle} - \text{PRR}_{random}}$$

**Диапазон PRR_norm:** `(-∞, 1.0]`

**Интерпретация:**
- `PRR_norm = 1.0` — идеальный оценщик (отклоняет сначала все неправильные).
- `PRR_norm = 0.0` — не лучше случайного отклонения.
- `PRR_norm < 0` — хуже случайного (инвертированная калибровка).

**Пример:**
```
5 примеров, точность = [1, 0, 1, 0, 1]
Перплексия = [0.5, 3.2, 0.8, 4.1, 0.3]

Сортировка по перплексии: [пример 4, 0, 2, 1, 3]  (UE: 0.3, 0.5, 0.8, 3.2, 4.1)
Точность в порядке:       [  1,   1, 1, 0, 0 ]

При отклонении 40% (2 самых неопределённых):
  Оставшиеся: [пример 4, 0, 2] -> точность = [1, 1, 1] -> среднее = 1.0

PRR_norm ≈ 0.8+ -> хороший оценщик, отклоняет неправильные первыми.
```

---

### 10.6 AUROC (Area Under ROC Curve)

**Что измеряет:** Способность оценщика неопределённости различать правильные и неправильные ответы (задача бинарной классификации).

**Формула:** Стандартный `roc_auc_score` из sklearn, где:
- Положительный класс: `quality = 1` (правильный ответ).
- Score: `-ue` (инвертированная неопределённость = уверенность).

**Диапазон:** `[0.0, 1.0]`

**Интерпретация:**
- `AUROC = 1.0` — идеальное разделение (все правильные answers имеют низкую UE).
- `AUROC = 0.5` — случайный оценщик (UE не коррелирует с качеством).
- `AUROC < 0.5` — инвертированная калибровка (модель более «уверена» в неправильных ответах).

**Пример:**
```
Пример   Accuracy   Perplexity
  A         1         0.3     (правильно, уверена)
  B         0         2.8     (неправильно, не уверена)
  C         1         0.5     (правильно, уверена)
  D         0         0.4     (неправильно, но уверена!)

AUROC ≈ 0.75 — пример D портит идеальное разделение.
Если бы D имела перплексию 3.0, AUROC ≈ 1.0.
```

> **Важно:** AUROC не вычисляется, если все ответы правильные или все неправильные (нужны оба класса).

---

### 10.7 ECE (Expected Calibration Error)

**Что измеряет:** Насколько хорошо **уверенность** моделей (оценщика) соответствует реальной вероятности правильного ответа.

**Алгоритм:**
1. Инвертирует неопределённость в «уверенность»: `confidence = -ue`.
2. Нормализует confidence в `[0, 1]` с помощью MinMaxScaler.
3. Разбивает на `n_bins=20` бинов по уровню уверенности.
4. Для каждого бина считает:
   - Средняя уверенность в бине: $\bar{c}_b$
   - Реальная доля правильных ответов в бине: $\bar{a}_b$
5. ECE = взвешенная сумма разностей:
$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} \cdot |\bar{a}_b - \bar{c}_b|$$

**Диапазон:** `[0.0, 1.0]`

**Интерпретация:**
- `ECE = 0.0` — **идеальная калибровка**: когда модель уверена на 80%, она правильна в 80% случаев.
- `ECE < 0.05` — отличная калибровка.
- `ECE = 0.05 – 0.15` — умеренная калибровка.
- `ECE > 0.15` — плохая калибровка; уверенность систематически не соответствует точности.

**Пример по бинам:**

```
Бин уверенности    Ср. уверенность    Реальная accuracy    |Разница|    Доля
  [0.0, 0.2)           0.12               0.05              0.07       20%
  [0.2, 0.4)           0.31               0.28              0.03       15%
  [0.4, 0.6)           0.52               0.50              0.02       25%
  [0.6, 0.8)           0.71               0.73              0.02       20%
  [0.8, 1.0]           0.91               0.95              0.04       20%

ECE = 0.20×0.07 + 0.15×0.03 + 0.25×0.02 + 0.20×0.02 + 0.20×0.04
    = 0.014 + 0.0045 + 0.005 + 0.004 + 0.008
    = 0.0355
```

В этом примере ECE = 0.036 — отличная калибровка.

**Три варианта ECE в проекте:**

| ECE-вариант | Оценщик UE | Модуль | Когда доступен |
|---|---|---|---|
| ECE (Perplexity/MaxProb) | Perplexity, MaxProb | `src/metrics/ece_perplexity.py` | Всегда |
| ECE (PTrue) | PTrue | `src/metrics/ece_p_true.py` | Если в `evaluate.py` задан `--model` или `--model-config` |
| ECE (AttentionScore) | AttentionScore | `src/metrics/ece_attention.py` | При наличии `.attn.npz` рядом с `--generations` |

---

## 11. Как добавить / убрать метрику

### Добавить новую метрику

1. Создать файл `src/metrics/<имя>.py`.
2. Определить класс, наследующий `MetricModule`:

```python
"""Пример: новая метрика Semantic Entropy."""
import src.polygraph_setup

from typing import Dict, List, Optional
from .base import MetricContext, MetricModule

class SemanticEntropyMetric(MetricModule):
    @property
    def name(self) -> str:
        return "semantic_entropy"

    @property
    def columns(self) -> List[str]:
        return ["ECE_SemEntropy"]

    @property
    def order(self) -> int:
        return 20  # после QualityMetric (order=0)

    def add_cli_args(self, parser) -> None:
        parser.add_argument("--num-samples", type=int, default=1,
                            help="Samples for Semantic Entropy (>1 enables).")
        parser.add_argument("--no-semantic-entropy", dest="semantic_entropy",
                            action="store_false")

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if not getattr(ctx.args, "semantic_entropy", True):
            return {"ECE_SemEntropy": None}
        # ... реализация ...
        return {"ECE_SemEntropy": value}
```

3. **Всё.** Модуль будет обнаружен автоматически, а его столбцы появятся в таблице, если runner вызывает этот модуль. `add_cli_args()` — только хук: текущий `evaluate.py` его не регистрирует, поэтому новые пользовательские флаги нужно отдельно подключить в `parse_args()`/runner.

### Убрать метрику

- **Удалить** файл: `rm src/metrics/ece_attention.py`
- **Или переименовать** с `_` префиксом: `mv src/metrics/ece_attention.py src/metrics/_ece_attention.py`

### Важные правила

| Правило | Описание |
|---|---|
| **order=0** | Зарезервирован для `QualityMetric` — заполняет базовый контекст. Не используйте для других метрик. |
| **Ключи `compute()`** | Должны совпадать с `columns`. |
| **CLI-доступ** | Через `ctx.args` (argparse.Namespace). |
| **Stats-доступ** | Через `ctx.stats` (lm-polygraph dict). |
| **None** | Если метрика не может быть вычислена — возвращайте `None` (отобразится как "N/A"). |

---

## 12. Полный пример запуска и разбор выходных данных

### Минимальный запуск (только Perplexity + MaxProb + AttentionScore):

```bash
# Шаг 1: генерация
python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --limit 100 \
  --output results/gsm8k_1_5b.json

# Шаг 2: оценка
python evaluate.py \
  --generations results/gsm8k_1_5b.json \
  --output results/gsm8k_1_5b_metrics.md
```

### Запуск с P_true (требует загрузки модели в `evaluate.py`):

```bash
CUDA_VISIBLE_DEVICES=0,1 python generate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --output results/gsm8k_1_5b.json

python evaluate.py \
  --generations results/gsm8k_1_5b.json \
  --quality-metric bertscore \
  --model-config qwen2_5_math_1_5b \
  --p-true-source both \
  --p-true-batch-size 1 \
  --output results/gsm8k_1_5b_metrics.md
```

### Batch-запуск всех моделей и датасетов:

```bash
bash scripts/run_all.sh
bash scripts/run_all.sh --limit 100           # лимит примеров
bash scripts/run_all.sh --skip-existing       # пропустить готовые JSON
bash scripts/run_all.sh --generation-backend transformers
bash scripts/run_all.sh --p-true-batch-size 4
```

### Пример выходной таблицы:

```
| Model                            | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 200 | Perplexity                 | 0.7300   | 0.8120      | 0.8410 | 0.0920 | 0.8120 | 0.6230   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 200 | MaximumSequenceProbability | 0.7300   | 0.8120      | 0.8350 | 0.0850 | 0.7980 | 0.5870   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 200 | AttentionScore (layer=0)   | 0.7300   | 0.8120      | 0.7500 | 0.1100 | 0.7000 | 0.4200   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | bertscore     | 200 | PTrue(final_answer)        | 0.7300   | 0.8120      | 0.8550 | 0.0770 | 0.8310 | 0.6510   |
```

### Интерпретация результатов:

- **Accuracy = 0.73** — модель правильно ответила на 73% задач GSM8K.
- **MeanQuality = 0.8120** — средний BERTScore (0.81 — высокое семантическое сходство).
- **PRR_norm = 0.623** — оценщик Perplexity значительно лучше случайного в задаче отклонения неправильных ответов (62.3% от oracle).
- **AUROC = 0.841** — хорошее разделение правильных/неправильных по уверенности.
- **ECE = 0.092** — умеренная калибровка; уверенность (Perplexity) немного систематически отклоняется от реальной точности.

### Сравнительная таблица: что хорошо, что плохо

| Метрика | Отлично | Хорошо | Умеренно | Плохо |
|---|---|---|---|---|
| Accuracy | > 0.90 | 0.70 – 0.90 | 0.50 – 0.70 | < 0.50 |
| PRR_norm | > 0.80 | 0.50 – 0.80 | 0.20 – 0.50 | < 0.20 |
| AUROC | > 0.90 | 0.75 – 0.90 | 0.60 – 0.75 | < 0.60 |
| ECE | < 0.03 | 0.03 – 0.08 | 0.08 – 0.15 | > 0.15 |

---

## Приложение: Диаграмма потока данных

```
┌────────────────┐    ┌──────────────┐    ┌────────────────┐
│  YAML Configs  │───>│  parse_args  │───>│  Resolved      │
│  (dataset,     │    │  + CLI args  │    │  Parameters    │
│  model, prompt)│    │  + metric    │    └───────┬────────┘
│                │    │    flags     │            │
└────────────────┘    └──────────────┘            │
                                                  ▼
                                    ┌──────────────────────┐
                                    │  Load Model +        │
                                    │  Tokenizer           │
                                    │  (HuggingFace)       │
                                    └──────────┬───────────┘
                                               │
                        ┌──────────────────────┼──────────────────┐
                        ▼                      ▼                  │
              ┌──────────────┐     ┌────────────────┐             │
              │src/          │     │src/            │             │
              │generation.py │     │generation.py   │             │
              │generate_     │     │_attach_attn_   │             │
              │batch()       │     │maps()          │             │
              └──────┬───────┘     └───────┬────────┘             │
                     │                     │                      │
                     ▼                     ▼                      │
              ┌─────────────┐    ┌──────────────┐                 │
              │src/         │    │  Attention   │                 │
              │answer_utils │    │  Maps        │                 │
              │boxed_       │    └──────┬───────┘                 │
              │content()    │           │                         │
              └──────┬──────┘           │                         │
                     │                  │                         │
                     ▼                  ▼                         │
              ┌───────────────────────────────┐                   │
              │  del model + empty_cache()    │                   │
              └───────────────┬───────────────┘                   │
                              │                                   │
                              ▼                                   │
              ┌───────────────────────────────┐                   │
              │       MetricContext           │ ◄─────────────────┘
              │  (preds, golds, log_probs,    │
              │   extra_stats, args)          │
              └───────────────┬───────────────┘
                              │
                ┌─────────────┼─────────────────────┐
                │             │                     │
                ▼             ▼                     ▼
       ┌──────────────┐ ┌──────────┐     ┌──────────────────┐
       │ QualityMetric│ │ PRR,     │     │ ECEAttention-    │
       │ (order=0)    │ │ AUROC,   │ ... │ Metric           │
       │ accuracy.py  │ │ ECEPerp  │     │ ece_attention.py │
       └──────┬───────┘ └────┬─────┘     └─────────┬────────┘
              │              │                     │
              │  ctx.quality_scores                │
              │  ctx.uncertainty                   │
              │  ctx.binary_quality                │
              └──────────────┼─────────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │src/formatting.py│
                    │render_markdown  │
                    │  / latex()      │
                    └───────┬─────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │  Output Table │
                    │  (MD / LaTeX) │
                    └───────────────┘
```
