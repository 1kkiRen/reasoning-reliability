# Детальная документация: пайплайн `run_and_evaluate.py`

## Оглавление

1. [Общее описание](#1-общее-описание)
2. [Архитектура и структура проекта](#2-архитектура-и-структура-проекта)
3. [Плагинная система метрик](#3-плагинная-система-метрик)
4. [Регистрация пакетов lm-polygraph](#4-регистрация-пакетов-lm-polygraph)
5. [Извлечение ответов (`src/answer_utils.py`)](#5-извлечение-ответов-srcanswer_utilspy)
6. [Генерация текста (`src/generation.py`)](#6-генерация-текста-srcgenerationpy)
7. [Модули метрик (`src/metrics/`)](#7-модули-метрик-srcmetrics)
8. [Форматирование вывода (`src/formatting.py`)](#8-форматирование-вывода-srcformattingpy)
9. [CLI и точка входа `main()` (`run_and_evaluate.py`)](#9-cli-и-точка-входа-main-run_and_evaluatepy)
10. [Интерпретация метрик с примерами](#10-интерпретация-метрик-с-примерами)
11. [Как добавить / убрать метрику](#11-как-добавить--убрать-метрику)
12. [Полный пример запуска и разбор выходных данных](#12-полный-пример-запуска-и-разбор-выходных-данных)

---

## 1. Общее описание

Проект реализует **end-to-end пайплайн** для оценки надёжности рассуждений языковых моделей:

1. Загружает языковую модель (HuggingFace Transformers) и датасет.
2. Генерирует ответы модели на математические задачи.
3. Извлекает финальные ответы из `\boxed{}` формата.
4. Вычисляет **метрики качества** (Accuracy, BERTScore).
5. Вычисляет **метрики калибровки** неопределённости:
   - **PRR** (Prediction-Rejection Ratio) — область под кривой Prediction-Rejection.
   - **AUROC** — площадь под ROC-кривой для бинарной задачи «правильно/неправильно».
   - **ECE** (Expected Calibration Error) для оценщиков неопределённости:
     - Perplexity
     - AttentionScore
6. Выводит результаты в форматах Markdown или LaTeX.

Код разделён на **самостоятельные модули**, а метрики реализованы как **подключаемые плагины** с автоматическим обнаружением.

---

## 2. Архитектура и структура проекта

### Файловая структура

```
run_and_evaluate.py          ← точка входа: CLI, загрузка модели/данных, оркестрация

src/                         ← основной пакет библиотеки
  __init__.py
  polygraph_setup.py         ← bootstrap lm-polygraph namespace packages
  config_loader.py           ← загрузка YAML-конфигов
  answer_utils.py            ← extract_boxed_content(), parse_gold_answer()
  formatting.py              ← render_markdown(), render_latex(), fmt()
  generation.py              ← generate_one(), generate_batch(), BatchResult, resolve_dtype()
  metrics/                   ← плагинная система метрик (авто-обнаружение)
    __init__.py              ← реестр: discover_metrics(), get_metrics(), get_all_columns()
    base.py                  ← MetricContext (общий контекст) + MetricModule (абстрактный класс)
    accuracy.py              ← QualityMetric: Accuracy, BERTScore, Perplexity UE  [order=0]
    prr.py                   ← PRRMetric: PRR, PRR_norm                           [order=20]
    auroc.py                 ← AUROCMetric: AUROC                                 [order=20]
    ece_perplexity.py        ← ECEPerplexityMetric: ECE (Perplexity/MaxProb)       [order=20]
    ece_p_true.py            ← ECEPTrueMetric: ECE (PTrue)                         [order=20]
    ece_attention.py         ← ECEAttentionMetric: ECE (AttentionScore)            [order=20]

configs/                     ← YAML-конфигурации
  dataset/                   ← gsm8k.yaml, math500.yaml
  model/                     ← qwen2_5_math_1_5b.yaml, qwen2_5_math_7b.yaml
  prompt/                    ← qwen_math.yaml
  runtime/                   ← default.yaml
  server/                    ← vllm_local.yaml

scripts/                     ← запускающие скрипты
  run_eval.sh                ← пример batch-запуска экспериментов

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
| `estimators.attention_score` | `AttentionScore` | Оценщик на основе attention-весов |
| `generation_metrics.accuracy` | `AccuracyMetric` | Метрика точности (exact match) |
| `generation_metrics.bert_score` | `BertScoreMetric` | Метрика BERTScore |
| `ue_metrics.pred_rej_area` | `PredictionRejectionArea` | PRR-метрика |
| `ue_metrics.roc_auc` | `ROCAUC` | AUROC-метрика |
| `ue_metrics.ece` | `ECE` | Expected Calibration Error |
| `ue_metrics.ue_metric` | `get_random_scores`, `normalize_metric` | Нормализация PRR |

### Конфигурационная система

Конфиги загружаются из `configs/` через `src/config_loader.py`:

```
configs/
├── dataset/      # gsm8k.yaml, math500.yaml — путь HF, колонки, лимиты
├── model/        # qwen2_5_math_1_5b.yaml — имя модели, dtype, параметры сэмплирования
├── prompt/       # qwen_math.yaml — шаблон промпта с {question}
├── runtime/      # default.yaml — seed, output_dir, limit
└── server/       # vllm_local.yaml — для серверного режима (не используется в этом скрипте)
```

Приоритет: **CLI-аргументы > dataset-level overrides > model config > defaults**.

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
    quality_metric_name: str            # "accuracy" | "bertscore"
    bert_scorer: Any                    # BertScoreMetric (или None)
    auroc_threshold: float              # порог бинаризации для BERTScore
    extra_stats: Optional[Dict]         # доп. статистика (attention, tokens)
    args: Any                           # argparse.Namespace (CLI-флаги)

    # --- lm-polygraph stats dict (строится однократно) ---
    stats: Dict[str, Any]

    # --- производные поля (заполняются модулями) ---
    accuracy: Optional[float]
    accuracy_scores: Optional[np.ndarray]
    quality_scores: Optional[np.ndarray]
    mean_quality: Optional[float]
    binary_quality: Optional[np.ndarray]
    uncertainty: Optional[np.ndarray]    # Perplexity UE
```

Модуль `QualityMetric` (order=0) запускается первым и заполняет `accuracy_scores`, `quality_scores`, `binary_quality`, `uncertainty`. Последующие модули (PRR, AUROC, ECE) используют эти поля.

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
_src = str(Path(__file__).resolve().parent / "lm-polygraph" / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
```

Модуль импортируется через `import polygraph_setup` в начале каждого файла, который использует lm-polygraph. Python гарантирует, что тело модуля выполняется только один раз, поэтому множественные `import polygraph_setup` безопасны.

Опциональные импорты (`AttentionScore`) обёрнуты в `try/except` — если зависимости недоступны, соответствующие метрики просто пропускаются.

---

## 5. Извлечение ответов (`src/answer_utils.py`)

### `extract_boxed_content(text: str) -> Optional[str]`

Извлекает содержимое из `\boxed{...}` в ответе модели. Использует ручной парсинг со счётчиком глубины вложенности фигурных скобок.

**Алгоритм:**
1. Находит маркер `\boxed` в тексте.
2. Ищет открывающую `{` после маркера.
3. Считает глубину вложенности `{}`.
4. Когда глубина возвращается к 0, возвращает содержимое.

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

### `parse_gold_answer(ds_cfg, row) -> str`

Универсальная функция. Если в конфиге dataset есть `solution_col` (как у MATH-500), возвращает содержимое `answer_col` напрямую. Иначе использует GSM8K-парсер.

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
    attention: Optional[np.ndarray] = None       # attention-карта (layers, heads, gen_len, gen_len)
```

---

### `generate_batch(model, tokenizer, prompts, ...) -> List[BatchResult]`

**Батчевая генерация** — основной метод генерации в `main()`.

**Параметры:**
- `collect_attention=True` — после генерации делает дополнительный forward pass для сбора attention-карт.

**Алгоритм:**
1. Применяет chat template ко всем промптам.
2. Токенизирует батч с **left-padding** (для корректной генерации).
3. Вызывает `model.generate()` с `output_scores=True`.
4. Для каждого примера:
   - Обрезает padding-токены из конца.
   - Извлекает log-probs из `scores` для каждого шага генерации.
5. Если `collect_attention=True`, вызывает `_attach_attention_maps()`.

---

### `_attach_attention_maps(model, tokenizer, prompts, results) -> List[BatchResult]`

**Сбор attention-карт** через отдельный forward pass.

**Зачем отдельный forward pass:** `model.generate()` не возвращает внимания по всей последовательности (промпт + генерация). Нужен полный forward pass по `prompt + generated_text`.

**Алгоритм (для каждого примера):**
1. Конкатенирует промпт и сгенерированный текст.
2. Токенизирует полную последовательность.
3. Выполняет `model(**enc_full, output_attentions=True)`.
4. Из `fwd.attentions` (tuple по слоям, каждый — `(batch, heads, seq, seq)`):
   - Стекает в 5D тензор `(layers, batch, heads, seq, seq)`.
   - Берёт только **средний слой** (для экономии RAM).
   - Вырезает attention только по сгенерированным токенам: `attn[:, :, prompt_len:, prompt_len:]`.
5. Проверяет валидность (NaN на диагонали, совпадение размерностей).

**Важные детали:**
- Обрабатывается **по одному примеру** (а не батчем), чтобы не получить OOM.
- При `--collect-attention` основной скрипт отключает `sliding_window` в конфиге модели и переключает на `eager` attention (иначе Qwen2.5 использует sliding window и внимание содержит NaN-ы за пределами окна).
- Автоматически переключается на `bfloat16` для надёжности (float16 может давать NaN в attention).

---

## 7. Модули метрик (`src/metrics/`)

### 7.1 `src/metrics/accuracy.py` — `QualityMetric` (order=0)

**Назначение:** Базовые метрики качества и оценка неопределённости (Perplexity).

**Столбцы:** `Accuracy`, `MeanQuality`

**Что делает:**
1. Строит `stats` dict для lm-polygraph из текстов генераций, `ctx.log_likelihoods` и `ctx.extra_stats`.
   Для `P(True)` в `greedy_texts` передаётся полная генерация (`ctx.raw_texts`), а не извлечённый boxed-ответ.
2. `AccuracyMetric()` — exact match после `.strip()`.
3. Если `quality_metric_name == "bertscore"`: `BertScoreMetric()` — семантическое сходство (0..1).
4. Вычисляет `Perplexity()(stats)` — оценка неопределённости.
5. Бинаризует quality (для AUROC/ECE).
6. Записывает в `ctx`: `accuracy_scores`, `quality_scores`, `binary_quality`, `uncertainty`, `stats`.

**Запускается первым** (order=0), потому что все остальные метрики зависят от заполненного контекста.

---

### 7.2 `src/metrics/prr.py` — `PRRMetric` (order=20)

**Назначение:** PRR (Prediction-Rejection Ratio).

**Столбцы:** `PRR`, `PRR_norm`

**CLI-флаги:** `--prr` / `--no-prr`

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

**CLI-флаги:** `--auroc` / `--no-auroc`

**Что делает:**
- Бинаризует quality: `1` если correct, `0` если incorrect.
- Вычисляет `ROCAUC()((-ue).tolist(), binary.tolist())` — инвертирует UE, т.к. AUROC ожидает высокие значения для положительного класса.
- Возвращает `None`, если все ответы правильные или все неправильные (нужны оба класса).

---

### 7.4 `src/metrics/ece_perplexity.py` — `ECEPerplexityMetric` (order=20)

**Назначение:** ECE по оценщику Perplexity (и по умолчанию для MaxProb).

**Столбцы:** `ECE`

**CLI-флаги:** `--ece` / `--no-ece`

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

**CLI-флаги:** `--ece` / `--no-ece`

**Что делает:**
- Использует `ctx.uncertainty` (PTrue).
- Подаёт результат в `ECE(normalize=True)`.

---

### 7.6 `src/metrics/ece_attention.py` — `ECEAttentionMetric` (order=20)

**Назначение:** ECE по оценщику AttentionScore.

**Столбцы:** `ECE`

**CLI-флаги:** `--attention-score` / `--no-attention-score`, `--collect-attention`

**Что делает:**
- Проверяет, что в `ctx.stats` есть ключи `greedy_tokens` и `forwardpass_attention_weights`.
- Вычисляет `AttentionScore(layer=0)(stats)`.
- Подаёт результат в `ECE(normalize=True)`.
- Если `AttentionScore` недоступен (не установлен) или данные отсутствуют — возвращает `None`.

**Требует** флага `--collect-attention` при запуске для сбора attention-карт.

---

## 8. Форматирование вывода (`src/formatting.py`)

### `fmt(v: Optional[float], d: int) -> str`

Форматирует число с `d` десятичными знаками. Возвращает `"N/A"` для `None`.

### `render_markdown(headers, rows) -> str`

Генерирует Markdown-таблицу с автоматическим выравниванием по ширине столбцов.

### `render_latex(headers, rows) -> str`

Генерирует LaTeX `tabular` таблицу.

---

## 9. CLI и точка входа `main()` (`run_and_evaluate.py`)

### Аргументы командной строки

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--dataset` | обязательный | Имя конфига датасета (`gsm8k`, `math500`) |
| `--model-config` | `qwen2_5_math_1_5b` | Имя конфига модели |
| `--prompt-config` | `qwen_math` | Имя конфига промпта |
| `--runtime-config` | `default` | Имя конфига рантайма |
| `--model` | из конфига | Переопределение имени/пути модели |
| `--dtype` | из конфига | Переопределение dtype |
| `--limit` | из конфига | Ограничение кол-ва примеров |
| `--max-tokens` | из конфига | Максимум новых токенов |
| `--do-sample` | из конфига | Использовать сэмплирование |
| `--temperature` | из конфига | Температура сэмплирования |
| `--top-p` | из конфига | Top-p (nucleus sampling) |
| `--seed` | `42` | Seed для воспроизводимости |
| `--quality-metric` | `accuracy` | `accuracy` или `bertscore` |
| `--bertscore-lang` | `en` | Язык для BERTScore |
| `--auroc-threshold` | `0.5` | Порог бинаризации BERTScore |
| `--ue-estimators` | `perplexity` | UE-оценщики (через запятую), например `perplexity,maxprob,p_true` |
| `--batch-size` | `32` | Размер батча |
| `--p-true-batch-size` | `1` | Размер микробатча для расчёта `P(True)` (безопасный по памяти дефолт; увеличивайте при запасе VRAM) |
| `--format` | `markdown` | Формат вывода |
| `--digits` | `4` | Число десятичных знаков |
| `--output` | `None` | Файл для записи таблицы |

**Флаги метрик** (регистрируются автоматически каждым модулем через `add_cli_args()`):

| Флаг | Описание |
|---|---|
| `--collect-attention` | Собирать attention-карты (нужно для ECE на AttentionScore) |
| `--attention-score` / `--no-attention-score` | Включить/выключить ECE на AttentionScore |
| `--prr` / `--no-prr` | Включить/выключить PRR |
| `--auroc` / `--no-auroc` | Включить/выключить AUROC |
| `--ece` / `--no-ece` | Включить/выключить ECE |

**Примечание по памяти для `P(True)`:**
- `--batch-size` влияет на этап генерации.
- `--p-true-batch-size` влияет только на этап расчёта `P(True)` в `compute_uncertainty()`;
  дефолт `1` минимизирует риск OOM, при достаточной памяти можно увеличить.

### Алгоритм `main()`

```
1. Разбор аргументов CLI
   - Каждый модуль метрик регистрирует свои флаги через add_cli_args()
2. Установка seed (Python, NumPy, Torch, CUDA)
3. Загрузка конфигов (dataset, model, prompt, runtime)
4. Объединение с CLI-overrides
5. Загрузка модели и токенизатора
   - При --collect-attention: отключает sliding_window, включает eager attention
6. Загрузка датасета с HuggingFace
7. Подготовка промптов из шаблона
8. Greedy-генерация батчами:
   - generate_batch() -> BatchResult (text, log_probs, attention...)
   - extract_boxed_content() -> извлечение ответа для quality-метрик
   - для `P(True)` используется полный `BatchResult.text` (через `raw_texts`)
9. Условное освобождение GPU:
   - если `p_true` не нужен: освобождает память сразу после генерации
   - если `p_true` нужен: оставляет модель до завершения UE-метрик
10. [Опционально] Загрузка BERTScore модели
11. Создание MetricContext
12. Последовательный запуск всех метрик (в порядке order):
    - QualityMetric (order=0) -> заполняет ctx
    - PRR, AUROC, ECE (order=20)
13. Формирование и вывод таблицы результатов
```

### Управление памятью GPU

Скрипт аккуратно управляет GPU:
1. Генерация (основная модель на GPU).
2. Если `p_true` **не нужен**: после генерации делает `del model` + `torch.cuda.empty_cache()`.
3. Если `p_true` **нужен**: держит модель до этапа UE, затем освобождает память после расчёта метрик.
4. Для `P(True)` используется отдельный микробатч `--p-true-batch-size`,
   что снижает пик VRAM на этапе PromptCalculator.
5. Загрузка BERTScore выполняется отложенно и не требует столько VRAM, как основная LLM.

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

**Два варианта ECE в проекте:**

| ECE-вариант | Оценщик UE | Модуль | Когда доступен |
|---|---|---|---|
| ECE-Perplexity | Perplexity | `src/metrics/ece_perplexity.py` | Всегда |
| ECE-PTrue | PTrue | `src/metrics/ece_p_true.py` | При `--ue-estimators` с `p_true` и доступной whitebox-модели |
| ECE (AttentionScore) | AttentionScore | `src/metrics/ece_attention.py` | При `--collect-attention` |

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

3. **Всё.** Модуль будет обнаружен автоматически, его столбцы появятся в таблице, а CLI-флаги — в `--help`.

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

### Минимальный запуск (только Perplexity):

```bash
python run_and_evaluate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --limit 100 \
  --batch-size 16
```

### Запуск с AttentionScore:

```bash
python run_and_evaluate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_1_5b \
  --limit 200 \
  --batch-size 8 \
  --collect-attention \
  --output results.txt
```

### Запуск с PTrue (с защитой от OOM):

```bash
python run_and_evaluate.py \
  --dataset gsm8k \
  --model-config qwen2_5_math_7b \
  --ue-estimators perplexity,maxprob,p_true \
  --p-true-batch-size 1 \
  --limit 100
```

### Запуск без PRR и AUROC:

```bash
python run_and_evaluate.py \
  --dataset math500 \
  --no-prr \
  --no-auroc
```

### Пример выходной таблицы:

```
| Model                            | Dataset | Quality  | N   | Estimator   | Accuracy | MeanQuality | AUROC  | ECE   | PRR    | PRR_norm |
| -------------------------------- | ------- | -------- | --- | ----------- | -------- | ----------- | ------ | ----- | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | accuracy | 200 | Perplexity | 0.7300   | 0.7300      | 0.8410 | 0.092 | 0.8120 | 0.6230   |
```

### Интерпретация результата:

- **Accuracy = 0.73** — модель правильно ответила на 73% задач GSM8K.
- **PRR_norm = 0.623** — оценщик Perplexity значительно лучше случайного в задаче отклонения неправильных ответов (62.3% от oracle).
- **AUROC = 0.841** — хорошее разделение правильных/неправильных по уверенности.
- **ECE = 0.092** — умеренная калибровка; уверенность (Perplexity) немного систематически отклоняется от реальной точности.
- **ECE = 0.145** — калибровка по attention хуже, чем по perplexity.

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
