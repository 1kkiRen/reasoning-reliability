"""
Подсчёт всех метрик неопределённости по сохранённым генерациям.

Поддерживаемые эстиматоры UE:
    - Perplexity                  (не требует модели)
    - MaximumSequenceProbability  (не требует модели)
    - AttentionScore              (не требует модели; нужны данные из generate.py с collect_attention)
    - P_true                      (требует модели — укажите --model или --model-config)

Метрики для каждого эстиматора:
    - AUROC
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
        --p-true-batch-size 1 \\
        --output results/gsm8k_7b_metrics.md

По умолчанию используется `--p-true-batch-size=1` (минимальный риск OOM).
Увеличивайте значение только при достаточном запасе VRAM.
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
from src.ue_estimators import (
    compute_uncertainty,
    ece_metric_for_ue,
    normalize_ue_name,
    ue_requires_whitebox,
)

# Эстиматоры в порядке вычисления.
ALL_ESTIMATORS: List[str] = [
    "perplexity",
    "maxprob",
    "attention_score",
    "p_true",
]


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

    attn_path = _attn_path(path)
    if attn_path.exists():
        npz = np.load(str(attn_path), allow_pickle=False)
        total = int(npz["_total"][0])
        index = set(npz["_index"].tolist())
        all_attention: List[Optional[np.ndarray]] = [
            npz[str(i)] if i in index else None for i in range(total)
        ]
        print(f"[LOAD] Карты внимания загружены из {attn_path} "
              f"({len(index)}/{total} непустых)", file=sys.stderr)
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

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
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

    # -- качество --
    p.add_argument(
        "--quality-metric", choices=["accuracy", "bertscore"], default="accuracy",
        help="Метрика качества: accuracy или bertscore.",
    )
    p.add_argument(
        "--quality-source",
        choices=["preds", "raw_texts"],
        default="preds",
        help=(
            "Источник текстов для quality-метрики: "
            "'preds' (извлечённый финальный ответ) или 'raw_texts' (полная генерация)."
        ),
    )
    p.add_argument("--auroc-threshold", type=float, default=0.5,
                   help="Порог бинаризации BERTScore для AUROC.")

    # -- вывод --
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown",
                   help="Формат таблицы результатов.")
    p.add_argument("--digits", type=int, default=4, help="Знаков после запятой.")
    p.add_argument("--output", default=None, metavar="FILE",
                   help="Файл для записи таблицы (иначе выводится в stdout).")

    return p.parse_args()


# ── основная функция ─────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # -- загрузка генераций --
    gen_data = load_generations(args.generations)

    preds: List[str]                       = gen_data["preds"]
    raw_texts: List[str]                   = gen_data.get("raw_texts", preds)
    golds: List[str]                       = gen_data["golds"]
    log_likelihoods: List[List[float]]     = gen_data["log_likelihoods"]
    all_prompts: List[str]                 = gen_data["all_prompts"]
    all_greedy_tokens: List               = gen_data.get("all_greedy_tokens", [None] * len(preds))
    all_attention: List[Optional[np.ndarray]] = gen_data["all_attention"]

    model_name: str = gen_data.get("metadata", {}).get("model_name", "unknown")
    dataset_name: str = gen_data.get("metadata", {}).get("dataset", "unknown")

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

    if not estimators:
        print("Нет доступных эстиматоров. Завершение.", file=sys.stderr)
        sys.exit(1)

    print(f"Активные эстиматоры: {estimators}", file=sys.stderr)
    if skipped:
        print(f"Пропущенные эстиматоры: {skipped}", file=sys.stderr)

    # -- загрузка модели для P_true (если нужна) --
    whitebox_model: Optional[WhiteboxModel] = None
    raw_model = None

    if "p_true" in estimators:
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
            estimators.remove("p_true")
        else:
            try:
                whitebox_model, raw_model = load_whitebox_model(p_true_model_name, p_true_model_cfg)
            except Exception as exc:
                print(f"[SKIP] p_true: ошибка загрузки модели: {exc}", file=sys.stderr)
                estimators.remove("p_true")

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

    # -- базовый контекст --
    quality_raw_texts: Optional[List[str]]
    if args.quality_source == "raw_texts":
        quality_raw_texts = raw_texts
    else:
        quality_raw_texts = None

    base_ctx = MetricContext(
        preds=preds,
        golds=golds,
        log_likelihoods=log_likelihoods,
        input_texts=all_prompts,
        raw_texts=quality_raw_texts,
        quality_metric_name=args.quality_metric,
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

    for ue_name in estimators:
        ctx = copy.copy(base_ctx)
        ctx.stats = dict(base_ctx.stats)
        ctx.uncertainty = None
        ctx.uncertainty_name = None

        try:
            if normalize_ue_name(ue_name) == "p_true":
                # P(True) should evaluate the full generated answer, not extracted final span.
                ctx.stats["greedy_texts"] = raw_texts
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

        row_results: Dict[str, Optional[float]] = dict(quality_results)

        ece_name = ece_metric_for_ue(ue_name)
        metrics_for_ue = [
            m for m in metrics_rest
            if not m.name.startswith("ece_") or m.name == ece_name
        ]

        for metric in metrics_for_ue:
            t_m = time.perf_counter()
            result = metric.compute(ctx)
            print(
                f"[TIMER] {metric.__class__.__name__} ({ue_name}): "
                f"{time.perf_counter() - t_m:.2f}s",
                file=sys.stderr,
            )
            row_results.update(result)

        row_results_list.append(row_results)
        estimator_labels.append(estimator_label)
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
    for estimator_label, row_results in zip(estimator_labels, row_results_list):
        row_values = [
            model_name,
            dataset_name,
            args.quality_metric,
            str(len(preds)),
            estimator_label,
        ]
        row_values += [fmt(row_results.get(col), d) for col in metric_columns]
        rows.append(row_values)

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # -- итоги в stderr --
    print(f"\n  Примеров: {len(preds)}", file=sys.stderr)
    for estimator_label, row_results in zip(estimator_labels, row_results_list):
        print(f"  Эстиматор: {estimator_label}", file=sys.stderr)
        for col in metric_columns:
            print(f"    {col}: {fmt(row_results.get(col), 4)}", file=sys.stderr)
    print(file=sys.stderr)

    if args.output:
        Path(args.output).write_text(table + "\n")
        print(f"Таблица записана в {args.output}", file=sys.stderr)
    else:
        print(table)


if __name__ == "__main__":
    main()
