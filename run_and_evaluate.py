import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# -- инициализация lm-polygraph (должна предшествовать импортам метрик) ---
import src.polygraph_setup

from lm_polygraph.utils.model import WhiteboxModel

# -- модули проекта ---------------------------------------------------------
from src.answer_utils import extract_boxed_content, parse_gold_answer
from src.config_loader import (
    list_configs,
    load_dataset_config,
    load_model_config,
    load_prompt_config,
    load_runtime_config,
)
from src.dataset_selection import apply_dataset_selection
from src.formatting import fmt, render_latex, render_markdown
from src.generation import generate_batch, resolve_dtype
from src.metrics import MetricContext, get_metrics
from src.reproducibility import DEFAULT_SEED, configure_reproducibility, resolve_seed
from src.ue_estimators import (
    P_TRUE_DEFAULT,
    P_TRUE_FINAL,
    P_TRUE_FULL,
    compute_uncertainty,
    ece_metric_for_ue,
    is_p_true_estimator,
    list_supported_estimators,
    normalize_ue_name,
    ue_requires_whitebox,
)

QUALITY_METRICS = ["accuracy", "bertscore", "f1"]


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


def _default_ue_scores_output(
    args: argparse.Namespace,
    model_config_name: str,
    dataset_name: str,
) -> Path:
    if args.ue_scores_output:
        return Path(args.ue_scores_output)
    if args.output:
        out = Path(args.output)
        return out.with_name(f"{out.stem}_ue_scores.parquet")
    return Path("results") / model_config_name / dataset_name / "ue_scores.parquet"


def _save_ue_scores_parquet(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print(f"[WARN] UE scores: no rows to save -> {path}", file=sys.stderr)
        return
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except Exception as exc:
        print(
            f"[WARN] UE scores parquet not saved: pyarrow unavailable ({exc}).",
            file=sys.stderr,
        )
        return

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, str(path), compression="zstd")
    print(f"Saved UE scores parquet: {path}", file=sys.stderr)


def _selection_manifest_path(
    args: argparse.Namespace,
    model_config_name: str,
    dataset_name: str,
) -> Path:
    if args.output:
        out = Path(args.output)
        return out.with_name(f"{out.stem}_selection.json")
    ue_scores_path = _default_ue_scores_output(args, model_config_name, dataset_name)
    return ue_scores_path.with_name(f"{ue_scores_path.stem}_selection.json")


def _save_selection_manifest(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved dataset selection manifest: {path}", file=sys.stderr)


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
            score = val
            is_finite = bool(np.isfinite(val))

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


# -- интерфейс командной строки ---------------------------------------------

def parse_args() -> argparse.Namespace:
    available_datasets = list_configs("dataset")
    available_models = list_configs("model")
    available_prompts = list_configs("prompt")
    available_runtimes = list_configs("runtime")

    p = argparse.ArgumentParser(
        description="Generate answers + compute PRR/AUROC in one run.",
    )

    # -- селекторы конфигураций --
    p.add_argument(
        "--dataset", required=True, choices=available_datasets,
        help="Dataset config name (from configs/dataset/).",
    )
    p.add_argument(
        "--model-config", default="qwen2_5_math_1_5b",
        choices=available_models,
        help="Model config name (from configs/model/).",
    )
    p.add_argument(
        "--prompt-config", default="qwen_math",
        choices=available_prompts,
        help="Prompt config name (from configs/prompt/).",
    )
    p.add_argument(
        "--runtime-config", default="default",
        choices=available_runtimes,
        help="Runtime config name (from configs/runtime/).",
    )

    # -- переопределения CLI (имеют приоритет над значениями конфигурации) --
    p.add_argument("--model", default=None, help="Override model name/path.")
    p.add_argument("--dtype", default=None, help="Override dtype (float16/bfloat16/float32).")
    p.add_argument("--limit", type=int, default=None, help="Limit dataset examples.")
    p.add_argument("--max-tokens", type=int, default=None, help="Max new tokens.")
    p.add_argument("--do-sample", action="store_true", default=None, help="Force sampling.")
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    p.add_argument("--top-p", type=float, default=None, help="Top-p nucleus sampling.")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed; defaults to the runtime config seed.",
    )

    # -- настройки оценки --
    p.add_argument(
        "--quality-metric", choices=QUALITY_METRICS, default="accuracy",
        help="Quality metric: 'accuracy', 'bertscore' or 'f1'.",
    )
    p.add_argument(
        "--ue-estimators", type=str, default=None,
        help="Comma-separated UE estimators (e.g., 'perplexity,maxprob,p_true').",
    )
    p.add_argument("--bertscore-lang", default="en")
    p.add_argument(
        "--auroc-threshold", type=float, default=0.5,
        help="BERTScore binarization threshold for AUROC.",
    )
    p.add_argument("--batch-size", type=int, default=32, help="Batch size.")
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
        help="Источник текста для P(True): final=финальный ответ, full=полное решение, both=оба варианта.",
    )
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--output", type=str, default=None, help="Write table to file.")
    p.add_argument(
        "--ue-scores-output",
        type=str,
        default=None,
        help="Output parquet path for per-sample UE scores (default: auto path).",
    )

    # -- регистрация флагов для каждого модуля метрик --
    for metric in get_metrics():
        metric.add_cli_args(p)

    return p.parse_args()


def _parse_ue_estimators(raw: Optional[str]) -> List[str]:
    if raw is None:
        return ["perplexity"]
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if not items:
        supported = ", ".join(list_supported_estimators())
        raise ValueError(f"--ue-estimators пустой. Доступные: {supported}.")
    # Убираем дубликаты, сохраняя порядок.
    seen = set()
    result: List[str] = []
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


# -- основная функция -------------------------------------------------------

def main() -> None:
    args = parse_args()

    # -- воспроизводимость --

    # -- загрузка конфигураций --
    ds_cfg, ds_model_overrides = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model_config)
    prompt_cfg = load_prompt_config(args.prompt_config)
    runtime_cfg = load_runtime_config(args.runtime_config)

    model_cfg.update(ds_model_overrides)
    seed = resolve_seed(args.seed, runtime_cfg.get("seed"), default=DEFAULT_SEED)
    configure_reproducibility(seed)
    print(f"Seed set to {seed}. deterministic_algorithms=True", file=sys.stderr)

    # -- определение итоговых значений --
    model_name = args.model if args.model else model_cfg["name"]
    dtype = args.dtype if args.dtype else model_cfg.get("dtype", "float16")
    max_tokens = args.max_tokens if args.max_tokens else int(model_cfg.get("max_tokens", 512))
    do_sample = args.do_sample if args.do_sample is not None else bool(model_cfg.get("do_sample", False))
    temperature = args.temperature if args.temperature is not None else float(model_cfg.get("temperature", 0.6))
    top_p = args.top_p if args.top_p is not None else float(model_cfg.get("top_p", 0.95))
    limit = args.limit if args.limit is not None else runtime_cfg.get("limit")
    prompt_template = prompt_cfg["template"]

    # -- загрузка модели --
    t_model_start = time.perf_counter()
    print(f"Loading model {model_name} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Выбор стратегии размещения в зависимости от размера модели.
    # Небольшие модели (< 4B) работают быстрее на одном GPU, чем при pipeline-распараллеливании.
    _model_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    _n_params_b = getattr(_model_config, "num_parameters", None)
    if _n_params_b is None:
        _hs = getattr(_model_config, "hidden_size", 2048)
        _nl = getattr(_model_config, "num_hidden_layers", 28)
        _n_params_b = (_hs * _hs * _nl * 12) / 1e9
    _single_gpu = _n_params_b < 4

    if _single_gpu:
        _device_map = {"": 0}
        print(f"Model ~{_n_params_b:.1f}B params → placing on single GPU (faster).", file=sys.stderr)
    else:
        _device_map = "balanced"
        print(f"Model ~{_n_params_b:.1f}B params → balanced across GPUs.", file=sys.stderr)

    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=True,
        torch_dtype=resolve_dtype(dtype),
        device_map=_device_map,
    )

    quantization = model_cfg.get("quantization", None)
    if quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=resolve_dtype(dtype),
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        print("Using 4-bit (NF4) bitsandbytes quantization.", file=sys.stderr)
    elif quantization == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        print("Using 8-bit bitsandbytes quantization.", file=sys.stderr)

    collect_attention = getattr(args, "collect_attention", False)
    if collect_attention:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        config.sliding_window = None
        load_kwargs["config"] = config
        if bool(model_cfg.get("enforce_eager", False)):
            load_kwargs["attn_implementation"] = "eager"
        if bool(model_cfg.get("enforce_eager", False)) and load_kwargs["torch_dtype"] == torch.float16:
            print("NOTE: Switching to bfloat16 for reliable attention collection.", file=sys.stderr)
            load_kwargs["torch_dtype"] = torch.bfloat16
        if not bool(model_cfg.get("enforce_eager", False)):
            print("Using the model default attention backend for generation.", file=sys.stderr)

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    print(f"[TIMER] Model loading: {time.perf_counter() - t_model_start:.2f}s", file=sys.stderr)
    print(f"Model loaded on {model.device}.", file=sys.stderr)

    # -- загрузка датасета --
    t_ds_start = time.perf_counter()
    ds = load_dataset(ds_cfg["hf_path"], ds_cfg.get("hf_config"), split=ds_cfg["split"])
    ds, source_indices, dataset_selection = apply_dataset_selection(
        ds,
        ds_cfg,
        runtime_limit=limit,
        seed=seed,
    )
    print(f"[TIMER] Dataset loading: {time.perf_counter() - t_ds_start:.2f}s", file=sys.stderr)
    print(
        f"Dataset {args.dataset}: {len(ds)}/{dataset_selection['original_size']} examples "
        f"(selection={dataset_selection['type']}, seed={seed}).",
        file=sys.stderr,
    )

    # -- настройка токенизатора --
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    batch_size = args.batch_size
    want_attention = getattr(args, "attention_score", True) and collect_attention

    # -- генерация и сбор --
    preds: List[str] = []
    raw_texts: List[str] = []
    golds: List[str] = []
    log_likelihoods: List[List[float]] = []
    all_greedy_tokens: List[Optional[List[int]]] = []
    all_attention: List[Optional[np.ndarray]] = []

    all_prompts: List[str] = []
    all_golds: List[str] = []
    for row in ds:
        question = str(row.get(ds_cfg["question_col"], "") or "")
        all_prompts.append(prompt_template.format(question=question))
        all_golds.append(parse_gold_answer(ds_cfg, row))

    n_batches = math.ceil(len(all_prompts) / batch_size)
    t_gen_total = 0.0
    t_gen_start_all = time.perf_counter()
    for batch_idx in tqdm(range(n_batches), desc=f"Generating ({args.dataset})"):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(all_prompts))
        batch_prompts = all_prompts[start:end]

        t_batch_start = time.perf_counter()
        batch_results = generate_batch(
            model, tokenizer, batch_prompts, max_tokens,
            do_sample, temperature, top_p,
            collect_attention=collect_attention,
        )
        t_batch_elapsed = time.perf_counter() - t_batch_start
        t_gen_total += t_batch_elapsed
        print(
            f"[TIMER] Batch {batch_idx+1}/{n_batches}: {t_batch_elapsed:.2f}s "
            f"({len(batch_prompts)} examples, {t_batch_elapsed/len(batch_prompts):.2f}s/ex)",
            file=sys.stderr,
        )

        for j, br in enumerate(batch_results):
            pred = extract_boxed_content(br.text) or ""
            preds.append(pred)
            raw_texts.append(br.text)
            golds.append(all_golds[start + j])
            log_likelihoods.append(br.log_probs)
            all_greedy_tokens.append(br.token_ids)
            all_attention.append(br.attention)

    print(f"[TIMER] Total generation: {time.perf_counter() - t_gen_start_all:.2f}s", file=sys.stderr)

    # -- индекс слоя внимания --
    attention_score_layer: Optional[int] = None
    if want_attention:
        attention_score_layer = 0
    args._attention_score_layer = attention_score_layer

    # -- UE-оценщики для расчёта метрик --
    ue_list = _parse_ue_estimators(args.ue_estimators)
    ue_list = _expand_estimators_for_p_true_source(ue_list, args.p_true_source)
    multi_ue = args.ue_estimators is not None
    need_whitebox = any(ue_requires_whitebox(x) for x in ue_list)

    # -- очистка памяти GPU (если модель больше не нужна) --
    if not need_whitebox:
        print("Generation done. Freeing GPU memory...", file=sys.stderr)
        del model
        torch.cuda.empty_cache()
    else:
        print("Generation done. Keeping model for UE computation...", file=sys.stderr)

    # -- отложенная инициализация BERTScore --
    bert_scorer = None
    if args.quality_metric == "bertscore":
        from lm_polygraph.generation_metrics.bert_score import BertScoreMetric

        t_bert_start = time.perf_counter()
        print("Loading BERTScore model...", file=sys.stderr)
        bert_scorer = BertScoreMetric(lang=args.bertscore_lang)
        print(f"[TIMER] BERTScore model loading: {time.perf_counter() - t_bert_start:.2f}s", file=sys.stderr)

    # -- сбор дополнительных метрик для AttentionScore --
    extra_stats: Dict[str, Any] = {}
    if want_attention and any(x is not None for x in all_attention):
        extra_stats["greedy_tokens"] = [
            np.array(t, dtype=np.int64) if t is not None else None
            for t in all_greedy_tokens
        ]
        extra_stats["forwardpass_attention_weights"] = all_attention
        valid_count = sum(1 for x in all_attention if x is not None)
        print(
            f"AttentionScore statistics collected ({valid_count}/{len(all_attention)} valid).",
            file=sys.stderr,
        )
    elif want_attention:
        print(
            "WARNING: AttentionScore statistics not collected. "
            "ECE-AttentionScore will be None.",
            file=sys.stderr,
        )

    whitebox_model: Optional[WhiteboxModel] = None
    if need_whitebox:
        whitebox_model = WhiteboxModel(model=model, tokenizer=tokenizer, model_path=model_name)

    # -- запуск метрик --
    t_metrics_start = time.perf_counter()
    print("Computing metrics...", file=sys.stderr)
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
        args=args,
        model=whitebox_model,
    )

    metrics = get_metrics()
    quality_metric = next((m for m in metrics if m.name == "quality"), None)
    if quality_metric is None:
        raise RuntimeError("QualityMetric not found in metrics registry.")

    # Сначала считаем качество один раз.
    t_m = time.perf_counter()
    quality_results = quality_metric.compute(base_ctx)
    print(f"[TIMER] Metric {quality_metric.__class__.__name__}: {time.perf_counter() - t_m:.2f}s", file=sys.stderr)

    # Остальные метрики считаем для каждого UE-оценщика.
    metrics_rest = [m for m in metrics if m is not quality_metric]

    metric_columns: List[str] = []
    row_results_list: List[Dict[str, Optional[float]]] = []
    estimator_labels: List[str] = []
    n_used_list: List[int] = []
    ue_score_rows: List[Dict[str, Any]] = []

    for ue_name in ue_list:
        ctx = copy.copy(base_ctx)
        ctx.stats = dict(base_ctx.stats)
        ctx.uncertainty = None
        ctx.uncertainty_name = None
        ctx_for_metrics = ctx
        n_used = len(preds)
        used_mask_for_export: Optional[np.ndarray] = None

        try:
            estimator_label = compute_uncertainty(
                ctx,
                ue_name,
                whitebox_model=whitebox_model,
                attention_layer=attention_score_layer,
            )
        except Exception as exc:
            print(f"WARNING: UE '{ue_name}' failed: {exc}", file=sys.stderr)
            estimator_label = ue_name
            ctx.uncertainty = None
            ctx.uncertainty_name = ue_name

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
                    f"WARNING: PTrue '{estimator_label}' UE unavailable; metrics set to N/A.",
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
                        f"WARNING: PTrue '{estimator_label}' UE length={len(ue_scores_raw)} "
                        f"!= N={len(preds)}. Using first {paired_n}.",
                        file=sys.stderr,
                    )
                if dropped > 0:
                    print(
                        f"WARNING: PTrue '{estimator_label}' has {dropped} NaN/Inf UE values. "
                        "They will be excluded from metrics.",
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

        _append_ue_rows(
            ue_score_rows,
            model_name=model_name,
            dataset_name=args.dataset,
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
            print(f"[TIMER] Metric {metric.__class__.__name__}: {time.perf_counter() - t_m:.2f}s", file=sys.stderr)
            row_results.update(result)

        row_results_list.append(row_results)
        estimator_labels.append(estimator_label)
        n_used_list.append(n_used)
        for key in row_results.keys():
            if key not in metric_columns:
                metric_columns.append(key)

    print(f"[TIMER] Total metrics: {time.perf_counter() - t_metrics_start:.2f}s", file=sys.stderr)

    if need_whitebox:
        print("Metrics done. Freeing GPU memory...", file=sys.stderr)
        del model
        torch.cuda.empty_cache()

    # -- генерация таблицы --
    d = args.digits
    headers = ["Model", "Dataset", "Quality", "N"]
    if multi_ue:
        headers.append("Estimator")
    headers += metric_columns

    rows: List[List[str]] = []
    for estimator_label, row_results, n_used in zip(estimator_labels, row_results_list, n_used_list):
        row_values = [model_name, args.dataset, args.quality_metric, str(n_used)]
        if multi_ue:
            row_values.append(estimator_label)
        row_values += [fmt(row_results.get(col), d) for col in metric_columns]
        rows.append(row_values)

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # -- итоги --
    n_correct = sum(1 for p, g in zip(preds, golds) if p.strip() == g.strip())
    print(f"\n  Examples: {len(preds)}, Correct (exact): {n_correct}", file=sys.stderr)
    for estimator_label, row_results, n_used in zip(estimator_labels, row_results_list, n_used_list):
        if multi_ue:
            print(f"  Estimator: {estimator_label} (N_used={n_used})", file=sys.stderr)
        for col in metric_columns:
            val = row_results.get(col)
            print(f"  {col}: {fmt(val, 4)}", file=sys.stderr)
    print(file=sys.stderr)

    ue_scores_path = _default_ue_scores_output(args, args.model_config, args.dataset)
    _save_ue_scores_parquet(ue_scores_path, ue_score_rows)

    selection_manifest = {
        "version": 1,
        "metadata": {
            "model_name": model_name,
            "dataset": args.dataset,
            "seed": seed,
            "dataset_selection": dataset_selection,
        },
        "source_indices": source_indices,
    }
    _save_selection_manifest(
        _selection_manifest_path(args, args.model_config, args.dataset),
        selection_manifest,
    )

    if args.output:
        Path(args.output).write_text(table + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(table)


if __name__ == "__main__":
    main()
