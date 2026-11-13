"""
Подсчёт всех метрик неопределённости по сохранённым генерациям.

Поддерживаемые эстиматоры UE:
    - Perplexity                  (не требует модели)
    - MaximumSequenceProbability  (не требует модели)
    - AttentionScore              (не требует модели; нужны данные из generate.py с collect_attention)
    - P_true                      (требует модели — укажите --model или --model-config)
    - AnswerLength                (базовая линия: число токенов ответа)

Метрики для каждого эстиматора:
    - AUROC (и 95%-интервал при --auroc-bootstrap)
    - PRR / PRR_norm
    - ECE

Пример — только модели без модели (Perplexity, MaxProb, AttentionScore):
    python evaluate.py \\
        --generations results/gsm8k_7b.json \\
        --output results/gsm8k_7b_metrics.md

Пример — все четыре эстиматора (включая P_true):
    python evaluate.py \\
        --generations results/gsm8k_7b.json \\
        --model Qwen/Qwen2.5-Math-7B-Instruct \\
        --model-config qwen2_5_math_7b \\
        --p-true-batch-size 4 \\
        --output results/gsm8k_7b_metrics.md

Если при расчёте P_true на больших моделях возникает CUDA OOM,
используйте `--p-true-batch-size 1` (это значение по умолчанию).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# -- инициализация lm-polygraph (должна предшествовать импортам метрик) --
import src.polygraph_setup

from lm_polygraph.utils.model import WhiteboxModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config_loader import list_configs, load_model_config
from src.formatting import fmt, render_latex, render_markdown
from src.generation import resolve_dtype
from src.metrics import MetricContext, get_metrics
from src.reproducibility import DEFAULT_SEED, configure_reproducibility, resolve_seed
from src.ue_estimators import (
    P_TRUE_DEFAULT,
    P_TRUE_FINAL,
    P_TRUE_FULL,
    compute_uncertainty,
    ece_metric_for_ue,
    is_p_true_estimator,
    normalize_ue_name,
    ue_requires_whitebox,
)

# Эстиматоры в порядке вычисления.
ALL_ESTIMATORS: List[str] = [
    "perplexity",
    "maxprob",
    "attention_score",
    "p_true",
    "answer_length",
]


def _write_progress(progress_file: Optional[str], progress: float, message: str) -> None:
    """Записывает progress/message в JSON-файл для UI платформы. Best-effort, no-op если path не задан."""
    if not progress_file:
        return
    try:
        payload = {"progress": round(max(0.0, min(100.0, progress)), 2), "message": str(message)[:500]}
        Path(progress_file).write_text(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


def _expand_estimators_for_p_true_source(
    estimators: List[str],
    p_true_source: str,
) -> List[str]:
    expanded: List[str] = []
    for est in estimators:
        if normalize_ue_name(est) == P_TRUE_DEFAULT:
            if p_true_source == "full":
                expanded.append(P_TRUE_FULL)
            elif p_true_source == "both":
                expanded.extend([P_TRUE_FINAL, P_TRUE_FULL])
            else:
                expanded.append(P_TRUE_FINAL)
            continue
        expanded.append(est)
    return expanded


def _p_true_source_tag(ue_name: str) -> Optional[str]:
    name = normalize_ue_name(ue_name)
    if name == P_TRUE_FULL:
        return "full_solution"
    if name in {P_TRUE_DEFAULT, P_TRUE_FINAL}:
        return "final_answer"
    return None


def _default_ue_scores_output(args: argparse.Namespace) -> Path:
    if args.ue_scores_output:
        return Path(args.ue_scores_output)
    return Path(args.generations).with_name("ue_scores.parquet")


def _save_ue_scores_parquet(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"[WARN] UE scores: нет строк для сохранения -> {path}", file=sys.stderr)
        return

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        print(
            f"[WARN] UE scores: pyarrow недоступен, parquet не записан ({exc}).",
            file=sys.stderr,
        )
        return

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, str(path), compression="zstd")
    print(f"[SAVE] UE scores parquet: {path}", file=sys.stderr)


def _append_ue_rows(
    rows: List[Dict[str, Any]],
    *,
    model_name: str,
    dataset_name: str,
    estimator_label: str,
    ue_name: str,
    scores: Optional[np.ndarray],
    n_total: int,
    used_mask: Optional[np.ndarray],
) -> None:
    source_tag = _p_true_source_tag(ue_name)
    vec: Optional[np.ndarray] = None
    if scores is not None:
        vec = np.asarray(scores, dtype=np.float64)

    for i in range(n_total):
        score: Optional[float] = None
        is_finite = False
        if vec is not None and i < len(vec):
            val = float(vec[i])
            if np.isfinite(val):
                score = val
                is_finite = True
            else:
                score = val

        used_in_metrics = False
        if used_mask is not None and i < len(used_mask):
            used_in_metrics = bool(used_mask[i])
        elif is_p_true_estimator(ue_name):
            used_in_metrics = is_finite
        elif vec is not None:
            used_in_metrics = i < len(vec)

        rows.append(
            {
                "model": model_name,
                "dataset": dataset_name,
                "estimator": estimator_label,
                "ue_name": normalize_ue_name(ue_name),
                "p_true_source": source_tag,
                "sample_idx": i,
                "ue_score": score,
                "is_finite": is_finite,
                "used_in_metrics": used_in_metrics,
            }
        )

# ── загрузка генераций ───────────────────────────────────────────────────────

def _attn_path(generations_file: str) -> Path:
    return Path(generations_file).with_suffix(".attn.npz")


def load_generations(path: str) -> Dict[str, Any]:
    """Загружает генерации из JSON (+ .attn.npz, если есть)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    n = len(data["preds"])
    print(f"[LOAD] Загружено {n} примеров из {path}", file=sys.stderr)
    meta = data.get("metadata", {})
    print(f"[LOAD] Модель: {meta.get('model_name', '?')}, "
          f"датасет: {meta.get('dataset', '?')}, "
          f"seed: {meta.get('seed', '?')}", file=sys.stderr)
    dataset_selection = meta.get("dataset_selection") or {}
    source_indices = data.get("source_indices")
    if source_indices is not None:
        print(
            "[LOAD] Dataset selection: "
            f"{len(source_indices)}/{dataset_selection.get('original_size', '?')} samples, "
            f"type={dataset_selection.get('type', '?')}, "
            f"seed={dataset_selection.get('seed', '?')}",
            file=sys.stderr,
        )
        if len(source_indices) != n:
            raise ValueError(
                f"source_indices length mismatch: expected {n}, got {len(source_indices)}"
            )

    attn_path = _attn_path(path)
    if attn_path.exists():
        npz = np.load(str(attn_path), allow_pickle=False)
        total = int(npz["_total"][0])
        index = set(npz["_index"].tolist())
        all_attention: List[Optional[np.ndarray]] = [
            npz[str(i)] if i in index else None for i in range(total)
        ]
        attention_format = meta.get("attention_format")
        if "_format" in npz.files:
            fmt = npz["_format"]
            if getattr(fmt, "size", 0) > 0:
                attention_format = str(fmt.reshape(-1)[0])
        print(f"[LOAD] Карты внимания загружены из {attn_path} "
              f"({len(index)}/{total} непустых)", file=sys.stderr)
        if attention_format not in {None, "diag_generated_block"}:
            print(
                "[WARN] Attention artifact format is unexpected. "
                "regenerate with the current generate.py.",
                file=sys.stderr,
            )
    else:
        all_attention = [None] * n
        print(f"[LOAD] Файл .attn.npz не найден -> AttentionScore недоступен.", file=sys.stderr)

    data["all_attention"] = all_attention
    return data


# ── загрузка модели (только для P_true) ────────────────────────────────────

def load_whitebox_model(
    model_name: str,
    model_cfg: Dict[str, Any],
) -> Tuple[WhiteboxModel, Any]:
    """Загружает модель для P_true. Возвращает (WhiteboxModel, raw_model)."""
    print(f"Загрузка модели для P_true: {model_name} ...", file=sys.stderr)
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = model_cfg.get("dtype", "float16")
    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        torch_dtype=resolve_dtype(dtype),
        device_map="auto",
    )

    quantization = model_cfg.get("quantization")
    if quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=resolve_dtype(dtype),
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    raw_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    raw_model.eval()
    print(f"[TIMER] Модель загружена: {time.perf_counter() - t0:.2f}s", file=sys.stderr)

    whitebox = WhiteboxModel(model=raw_model, tokenizer=tokenizer, model_path=model_name)
    return whitebox, raw_model


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    available_models = list_configs("model")

    p = argparse.ArgumentParser(
        description=(
            "Вычисляет AUROC / PRR / ECE для всех UE-эстиматоров "
            "по сохранённым генерациям."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--generations", required=True, metavar="FILE",
        help="JSON-файл с генерациями (выход generate.py).",
    )

    # -- для P_true нужна модель --
    p.add_argument("--model", default=None,
                   help="HF-имя или путь к модели (нужно только для P_true).")
    p.add_argument("--model-config", default=None, choices=available_models,
                   help="Конфиг модели из configs/model/ (нужно только для P_true).")
    p.add_argument(
        "--p-true-batch-size",
        type=int,
        default=1,
        help="Размер микробатча для расчёта P(True) через PromptCalculator.",
    )
    p.add_argument(
        "--p-true-source",
        choices=["final", "full", "both"],
        default="final",
        help="Источник текста для P(True): final=только финальный ответ, full=полное решение, both=оба варианта.",
    )

    # -- качество --
    p.add_argument(
        "--quality-metric", choices=["accuracy", "math", "bertscore", "f1"], default="accuracy",
        help="Метрика качества: accuracy (exact match), math (сверка через sympy), bertscore или f1.",
    )
    p.add_argument(
        "--exclude-empty-answers", action="store_true",
        help="Не учитывать в AUROC/PRR/ECE примеры без извлечённого ответа (обычно обрезка по max_tokens).",
    )
    p.add_argument("--auroc-bootstrap", type=int, default=0,
                   help="Число бутстрэп-выборок для 95%%-интервала AUROC (0 — не считать).")
    p.add_argument("--auroc-threshold", type=float, default=0.5,
                   help="Порог бинаризации BERTScore для AUROC.")
    p.add_argument("--bertscore-lang", default="en",
                   help="Язык для BERTScore (например, 'en', 'ru').")

    # -- вывод --
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown",
                   help="Формат таблицы результатов.")
    p.add_argument("--digits", type=int, default=4, help="Знаков после запятой.")
    p.add_argument("--output", default=None, metavar="FILE",
                   help="Файл для записи таблицы (иначе выводится в stdout).")
    p.add_argument(
        "--ue-scores-output",
        default=None,
        metavar="FILE",
        help="Путь для parquet с покомпонентными UE-оценками (по умолчанию рядом с generations).",
    )
    p.add_argument(
        "--progress-file", default=None, metavar="FILE",
        help="Опц. путь к JSON-файлу для записи прогресса (для UI платформы).",
    )

    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for deterministic evaluation/P(True); defaults to the generations metadata seed.",
    )

    return p.parse_args()


# ── основная функция ─────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    import logging
    from service.platform_logging import configure, get_logger
    configure(level=logging.INFO)
    log = get_logger("evaluate")

    _write_progress(args.progress_file, 60.0, "Loading generations and preparing evaluation...")

    # -- загрузка генераций --
    gen_data = load_generations(args.generations)
    seed = resolve_seed(args.seed, gen_data.get("metadata", {}).get("seed"), default=DEFAULT_SEED)
    configure_reproducibility(seed)
    print(f"[SEED] {seed}; deterministic_algorithms=True", file=sys.stderr)

    preds: List[str]                       = gen_data["preds"]
    golds: List[str]                       = gen_data["golds"]
    log_likelihoods: List[List[float]]     = gen_data["log_likelihoods"]
    raw_texts: Optional[List[str]]         = gen_data.get("raw_texts")
    all_prompts: List[str]                 = gen_data["all_prompts"]
    all_greedy_tokens: List               = gen_data.get("all_greedy_tokens", [None] * len(preds))
    all_attention: List[Optional[np.ndarray]] = gen_data["all_attention"]
    answered = np.array([bool(str(p or "").strip()) for p in preds])
    if args.exclude_empty_answers:
        print(f"[FILTER] Без ответа: {int((~answered).sum())} из {len(preds)}, "
              "исключаются из AUROC/PRR/ECE.", file=sys.stderr)

    model_name: str = gen_data.get("metadata", {}).get("model_name", "unknown")
    dataset_name: str = gen_data.get("metadata", {}).get("dataset", "unknown")
    if args.p_true_source in {"full", "both"} and raw_texts is None:
        print(
            "[WARN] raw_texts отсутствуют в generations.json: "
            "PTrue(full_solution) будет недоступен.",
            file=sys.stderr,
        )

    # -- определяем, какие эстиматоры доступны --
    has_attention = any(x is not None for x in all_attention)
    estimators: List[str] = []
    skipped: List[str] = []

    for est in ALL_ESTIMATORS:
        if est == "attention_score":
            if not has_attention:
                print(
                    "[SKIP] attention_score: файл .attn.npz не найден или пуст. "
                    "Запустите generate.py с collect_attention=True.",
                    file=sys.stderr,
                )
                skipped.append(est)
                continue
        if est == "p_true":
            if args.model is None and args.model_config is None:
                print(
                    "[SKIP] p_true: модель не указана. "
                    "Укажите --model и/или --model-config для включения P_true.",
                    file=sys.stderr,
                )
                skipped.append(est)
                continue
        estimators.append(est)

    estimators = _expand_estimators_for_p_true_source(estimators, args.p_true_source)

    if not estimators:
        print("Нет доступных эстиматоров. Завершение.", file=sys.stderr)
        sys.exit(1)

    print(f"Активные эстиматоры: {estimators}", file=sys.stderr)
    if skipped:
        print(f"Пропущенные эстиматоры: {skipped}", file=sys.stderr)

    # -- загрузка модели для P_true (если нужна) --
    whitebox_model: Optional[WhiteboxModel] = None
    raw_model = None

    if any(ue_requires_whitebox(x) for x in estimators):
        if args.model_config:
            from src.config_loader import load_model_config
            p_true_model_cfg = load_model_config(args.model_config)
        else:
            p_true_model_cfg = {}

        p_true_model_name = args.model or p_true_model_cfg.get("name")
        if not p_true_model_name:
            print(
                "[SKIP] p_true: не удалось определить имя модели. "
                "Укажите --model явно.",
                file=sys.stderr,
            )
            estimators = [e for e in estimators if not ue_requires_whitebox(e)]
        else:
            try:
                whitebox_model, raw_model = load_whitebox_model(p_true_model_name, p_true_model_cfg)
            except Exception as exc:
                print(f"[SKIP] p_true: ошибка загрузки модели: {exc}", file=sys.stderr)
                estimators = [e for e in estimators if not ue_requires_whitebox(e)]

    if not estimators:
        print("Нет доступных эстиматоров после этапа инициализации. Завершение.", file=sys.stderr)
        sys.exit(1)

    # -- заглушка-аргументы для метрик (включаем всё) --
    fake_args = SimpleNamespace(
        auroc=True,
        prr=True,
        ece=True,
        attention_score=True,
        collect_attention=has_attention,
        _attention_score_layer=0,
        quality_metric=args.quality_metric,
        auroc_threshold=args.auroc_threshold,
        auroc_bootstrap=args.auroc_bootstrap,
        p_true_batch_size=args.p_true_batch_size,
    )

    # -- дополнительная статистика для attention --
    extra_stats: Dict[str, Any] = {}
    if has_attention:
        extra_stats["greedy_tokens"] = [
            np.array(t, dtype=np.int64) if t is not None else None
            for t in all_greedy_tokens
        ]
        extra_stats["forwardpass_attention_weights"] = all_attention

    bert_scorer = None
    if args.quality_metric == "bertscore":
        from lm_polygraph.generation_metrics.bert_score import BertScoreMetric

        t_bert = time.perf_counter()
        print("[LOAD] Загрузка BERTScore...", file=sys.stderr)
        bert_scorer = BertScoreMetric(lang=args.bertscore_lang)
        print(f"[TIMER] BERTScore: {time.perf_counter() - t_bert:.2f}s", file=sys.stderr)

    # -- базовый контекст --
    base_ctx = MetricContext(
        preds=preds,
        golds=golds,
        log_likelihoods=log_likelihoods,
        input_texts=all_prompts,
        raw_texts=raw_texts,
        quality_metric_name=args.quality_metric,
        bert_scorer=bert_scorer,
        auroc_threshold=args.auroc_threshold,
        extra_stats=extra_stats if extra_stats else None,
        args=fake_args,
        model=whitebox_model,
    )

    # -- вычисляем качество один раз --
    metrics = get_metrics()
    quality_metric = next((m for m in metrics if m.name == "quality"), None)
    if quality_metric is None:
        print("Ошибка: QualityMetric не найден в реестре метрик.", file=sys.stderr)
        sys.exit(1)

    t0 = time.perf_counter()
    quality_results = quality_metric.compute(base_ctx)
    print(f"[TIMER] QualityMetric: {time.perf_counter() - t0:.2f}s", file=sys.stderr)

    # Оставшиеся метрики.
    metrics_rest = [m for m in metrics if m is not quality_metric]

    # -- вычисляем метрики для каждого эстиматора --
    t_metrics_start = time.perf_counter()
    metric_columns: List[str] = []
    row_results_list: List[Dict[str, Optional[float]]] = []
    estimator_labels: List[str] = []
    n_used_list: List[int] = []
    ue_score_rows: List[Dict[str, Any]] = []

    for ue_idx, ue_name in enumerate(estimators):
        ctx = copy.copy(base_ctx)
        ctx.stats = dict(base_ctx.stats)
        ctx.uncertainty = None
        ctx.uncertainty_name = None
        ctx_for_metrics = ctx
        n_used = len(preds)
        used_mask_for_export: Optional[np.ndarray] = None

        _write_progress(args.progress_file, 65.0 + 25.0 * ue_idx / max(len(estimators), 1),
                        f"Evaluating UE: {ue_name} ({ue_idx + 1}/{len(estimators)})")

        try:
            t_ue = time.perf_counter()
            estimator_label = compute_uncertainty(
                ctx,
                ue_name,
                whitebox_model=whitebox_model,
                attention_layer=0 if has_attention else None,
            )
            print(f"[TIMER] UE '{ue_name}': {time.perf_counter() - t_ue:.2f}s", file=sys.stderr)
        except Exception as exc:
            print(f"[WARN] UE '{ue_name}' завершился с ошибкой: {exc}", file=sys.stderr)
            estimator_label = ue_name
            ctx.uncertainty = None

        ctx.estimator_name = estimator_label
        ue_scores_raw: Optional[np.ndarray] = None
        if ctx.uncertainty is not None:
            ue_scores_raw = np.asarray(ctx.uncertainty, dtype=np.float64)

        row_results: Dict[str, Optional[float]] = dict(quality_results)

        if is_p_true_estimator(ue_name):
            if ue_scores_raw is None:
                n_used = 0
                used_mask_for_export = np.zeros(len(preds), dtype=bool)
                print(
                    f"[WARN] PTrue '{estimator_label}': UE отсутствует, метрики будут N/A.",
                    file=sys.stderr,
                )
            else:
                paired_n = min(len(ue_scores_raw), len(preds))
                finite_mask = np.isfinite(ue_scores_raw[:paired_n])
                used_mask_for_export = np.zeros(len(preds), dtype=bool)
                used_mask_for_export[:paired_n] = finite_mask
                n_used = int(finite_mask.sum())
                dropped = int(paired_n - n_used)
                if len(ue_scores_raw) != len(preds):
                    print(
                        f"[WARN] PTrue '{estimator_label}': длина UE={len(ue_scores_raw)} "
                        f"не совпадает с N={len(preds)}. Используем первые {paired_n}.",
                        file=sys.stderr,
                    )
                if dropped > 0:
                    print(
                        f"[WARN] PTrue '{estimator_label}': найдено {dropped} "
                        f"невалидных (NaN/Inf) значений UE. Исключаем из метрик.",
                        file=sys.stderr,
                    )

                if n_used == 0:
                    ctx_for_metrics = copy.copy(ctx)
                    ctx_for_metrics.uncertainty = None
                elif dropped > 0 or paired_n != len(preds):
                    ctx_for_metrics = copy.copy(ctx)
                    ctx_for_metrics.uncertainty = ue_scores_raw[:paired_n][finite_mask]
                    if ctx.quality_scores is not None:
                        q = np.asarray(ctx.quality_scores, dtype=np.float64)[:paired_n]
                        ctx_for_metrics.quality_scores = q[finite_mask]
                    if ctx.binary_quality is not None:
                        b = np.asarray(ctx.binary_quality, dtype=np.float64)[:paired_n]
                        ctx_for_metrics.binary_quality = b[finite_mask]
        elif ue_scores_raw is not None:
            used_mask_for_export = np.ones(len(preds), dtype=bool)

        # Пустой ответ ошибочен тривиально: оценщик, который ловит только такие, измеряет длину.
        if (args.exclude_empty_answers and used_mask_for_export is not None
                and ctx_for_metrics.uncertainty is not None):
            keep = answered[used_mask_for_export]
            ctx_for_metrics = copy.copy(ctx_for_metrics)
            ctx_for_metrics.uncertainty = np.asarray(ctx_for_metrics.uncertainty, dtype=np.float64)[keep]
            if ctx_for_metrics.quality_scores is not None:
                ctx_for_metrics.quality_scores = np.asarray(ctx_for_metrics.quality_scores, dtype=np.float64)[keep]
            if ctx_for_metrics.binary_quality is not None:
                ctx_for_metrics.binary_quality = np.asarray(ctx_for_metrics.binary_quality, dtype=np.float64)[keep]
            used_mask_for_export = used_mask_for_export & answered
            n_used = int(keep.sum())

        _append_ue_rows(
            ue_score_rows,
            model_name=model_name,
            dataset_name=dataset_name,
            estimator_label=estimator_label,
            ue_name=ue_name,
            scores=ue_scores_raw,
            n_total=len(preds),
            used_mask=used_mask_for_export,
        )

        ece_name = ece_metric_for_ue(ue_name)
        metrics_for_ue = [
            m for m in metrics_rest
            if not m.name.startswith("ece_") or m.name == ece_name
        ]

        for metric in metrics_for_ue:
            t_m = time.perf_counter()
            result = metric.compute(ctx_for_metrics)
            print(
                f"[TIMER] {metric.__class__.__name__} ({ue_name}): "
                f"{time.perf_counter() - t_m:.2f}s",
                file=sys.stderr,
            )
            row_results.update(result)

        row_results_list.append(row_results)
        estimator_labels.append(estimator_label)
        n_used_list.append(n_used)
        for key in row_results:
            if key not in metric_columns:
                metric_columns.append(key)

    print(f"[TIMER] Все метрики: {time.perf_counter() - t_metrics_start:.2f}s", file=sys.stderr)

    # Освобождаем GPU после P_true.
    if raw_model is not None:
        del raw_model
        torch.cuda.empty_cache()
        print("GPU память освобождена.", file=sys.stderr)

    # -- таблица результатов --
    d = args.digits
    headers = ["Model", "Dataset", "QualityMetric", "N", "Estimator"] + metric_columns

    rows: List[List[str]] = []
    for estimator_label, row_results, n_used in zip(estimator_labels, row_results_list, n_used_list):
        row_values = [
            model_name,
            dataset_name,
            args.quality_metric,
            str(n_used),
            estimator_label,
        ]
        row_values += [fmt(row_results.get(col), d) for col in metric_columns]
        rows.append(row_values)

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # -- итоги в stderr --
    print(f"\n  Примеров: {len(preds)}", file=sys.stderr)
    for estimator_label, row_results, n_used in zip(estimator_labels, row_results_list, n_used_list):
        print(f"  Эстиматор: {estimator_label} (N_used={n_used})", file=sys.stderr)
        for col in metric_columns:
            print(f"    {col}: {fmt(row_results.get(col), 4)}", file=sys.stderr)
    print(file=sys.stderr)

    ue_scores_path = _default_ue_scores_output(args)
    _save_ue_scores_parquet(ue_scores_path, ue_score_rows)

    if args.output:
        Path(args.output).write_text(table + "\n")
        print(f"Таблица записана в {args.output}", file=sys.stderr)
    else:
        print(table)

    _write_progress(args.progress_file, 95.0, "Evaluation complete. Saving results...")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        import logging as _logging
        _logging.getLogger("evaluate").error("evaluate.main.failed", extra={"attributes": {"error.code": rc, "error.type": "SystemExit"}})
        raise
    except BaseException as e:
        import traceback as _tb
        import logging as _logging
        _logging.getLogger("evaluate").error(
            "evaluate.main.exception",
            extra={"attributes": {"error.type": type(e).__name__, "error.message": str(e)[:500], "traceback": _tb.format_exc()[:2000]}},
        )
        raise
