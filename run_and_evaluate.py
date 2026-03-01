import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ── bootstrap lm-polygraph (must precede metric imports) ───────────────────
import src.polygraph_setup

from lm_polygraph.generation_metrics.bert_score import BertScoreMetric

# ── project modules ────────────────────────────────────────────────────────
from src.answer_utils import extract_boxed_content, parse_gold_answer
from src.config_loader import (
    list_configs,
    load_dataset_config,
    load_model_config,
    load_prompt_config,
    load_runtime_config,
)
from src.formatting import fmt, render_latex, render_markdown
from src.generation import generate_batch, resolve_dtype
from src.metrics import MetricContext, get_all_columns, get_metrics

QUALITY_METRICS = ["accuracy", "bertscore"]


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    available_datasets = list_configs("dataset")
    available_models = list_configs("model")
    available_prompts = list_configs("prompt")
    available_runtimes = list_configs("runtime")

    p = argparse.ArgumentParser(
        description="Generate answers + compute PRR/AUROC in one run.",
    )

    # ── config selectors ──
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

    # ── CLI overrides (take precedence over config values) ──
    p.add_argument("--model", default=None, help="Override model name/path.")
    p.add_argument("--dtype", default=None, help="Override dtype (float16/bfloat16/float32).")
    p.add_argument("--limit", type=int, default=None, help="Limit dataset examples.")
    p.add_argument("--max-tokens", type=int, default=None, help="Max new tokens.")
    p.add_argument("--do-sample", action="store_true", default=None, help="Force sampling.")
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    p.add_argument("--top-p", type=float, default=None, help="Top-p nucleus sampling.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")

    # ── evaluation settings ──
    p.add_argument(
        "--quality-metric", choices=QUALITY_METRICS, default="accuracy",
        help="Quality metric: 'accuracy' or 'bertscore'.",
    )
    p.add_argument("--bertscore-lang", default="en")
    p.add_argument(
        "--auroc-threshold", type=float, default=0.5,
        help="BERTScore binarization threshold for AUROC.",
    )
    p.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--output", type=str, default=None, help="Write table to file.")

    # ── let each metric module register its own flags ──
    for metric in get_metrics():
        metric.add_cli_args(p)

    return p.parse_args()


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── reproducibility ──
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"Seed set to {args.seed}.", file=sys.stderr)

    # ── load configs ──
    ds_cfg, ds_model_overrides = load_dataset_config(args.dataset)
    model_cfg = load_model_config(args.model_config)
    prompt_cfg = load_prompt_config(args.prompt_config)
    runtime_cfg = load_runtime_config(args.runtime_config)

    model_cfg.update(ds_model_overrides)

    # ── resolve final values ──
    model_name = args.model if args.model else model_cfg["name"]
    dtype = args.dtype if args.dtype else model_cfg.get("dtype", "float16")
    max_tokens = args.max_tokens if args.max_tokens else int(model_cfg.get("max_tokens", 512))
    do_sample = args.do_sample if args.do_sample is not None else bool(model_cfg.get("do_sample", False))
    temperature = args.temperature if args.temperature is not None else float(model_cfg.get("temperature", 0.6))
    top_p = args.top_p if args.top_p is not None else float(model_cfg.get("top_p", 0.95))
    limit = args.limit if args.limit is not None else runtime_cfg.get("limit")
    prompt_template = prompt_cfg["template"]

    # ── load model ──
    t_model_start = time.perf_counter()
    print(f"Loading model {model_name} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Check model size to decide placement strategy.
    # Small models (< 15B) are faster on a single GPU than split via pipeline parallelism.
    _model_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    _n_params_b = getattr(_model_config, "num_parameters", None)
    if _n_params_b is None:
        # Rough estimate: hidden_size^2 * num_layers * 12 (typical transformer ratio)
        _hs = getattr(_model_config, "hidden_size", 2048)
        _nl = getattr(_model_config, "num_hidden_layers", 28)
        _n_params_b = (_hs * _hs * _nl * 12) / 1e9
    _single_gpu = _n_params_b < 4  # fits comfortably on one A100-40GB in bf16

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

    collect_attention = getattr(args, "collect_attention", False)
    if collect_attention:
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        config.sliding_window = None
        load_kwargs["config"] = config
        load_kwargs["attn_implementation"] = "eager"
        if load_kwargs["torch_dtype"] == torch.float16:
            print("NOTE: Switching to bfloat16 for reliable attention collection.", file=sys.stderr)
            load_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    print(f"[TIMER] Model loading: {time.perf_counter() - t_model_start:.2f}s", file=sys.stderr)
    print(f"Model loaded on {model.device}.", file=sys.stderr)

    # ── load dataset ──
    t_ds_start = time.perf_counter()
    ds = load_dataset(ds_cfg["hf_path"], ds_cfg.get("hf_config"), split=ds_cfg["split"])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    print(f"[TIMER] Dataset loading: {time.perf_counter() - t_ds_start:.2f}s", file=sys.stderr)
    print(f"Dataset {args.dataset}: {len(ds)} examples.", file=sys.stderr)

    # ── prepare tokenizer ──
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    batch_size = args.batch_size
    want_attention = getattr(args, "attention_score", True) and collect_attention

    # ── generate + collect ──
    preds: List[str] = []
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
            golds.append(all_golds[start + j])
            log_likelihoods.append(br.log_probs)
            all_greedy_tokens.append(br.token_ids)
            all_attention.append(br.attention)

    print(f"[TIMER] Total generation: {time.perf_counter() - t_gen_start_all:.2f}s", file=sys.stderr)

    # ── attention layer index (for AttentionScore) ──
    attention_score_layer: Optional[int] = None
    if want_attention:
        attention_score_layer = 0
    # Store on args so metric modules can access it
    args._attention_score_layer = attention_score_layer

    # ── free GPU ──
    print("Generation done. Freeing GPU memory...", file=sys.stderr)
    del model
    torch.cuda.empty_cache()

    # ── BERTScore init (lazy) ──
    bert_scorer = None
    if args.quality_metric == "bertscore":
        t_bert_start = time.perf_counter()
        print("Loading BERTScore model...", file=sys.stderr)
        bert_scorer = BertScoreMetric(lang=args.bertscore_lang)
        print(f"[TIMER] BERTScore model loading: {time.perf_counter() - t_bert_start:.2f}s", file=sys.stderr)

    # ── build extra_stats for AttentionScore ──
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

    # ── run metric plug-ins ──
    t_metrics_start = time.perf_counter()
    print("Computing metrics...", file=sys.stderr)
    ctx = MetricContext(
        preds=preds,
        golds=golds,
        log_likelihoods=log_likelihoods,
        quality_metric_name=args.quality_metric,
        bert_scorer=bert_scorer,
        auroc_threshold=args.auroc_threshold,
        extra_stats=extra_stats if extra_stats else None,
        args=args,
    )

    all_results: Dict[str, Optional[float]] = {}
    for metric in get_metrics():
        t_m = time.perf_counter()
        result = metric.compute(ctx)
        print(f"[TIMER] Metric {metric.__class__.__name__}: {time.perf_counter() - t_m:.2f}s", file=sys.stderr)
        all_results.update(result)
    print(f"[TIMER] Total metrics: {time.perf_counter() - t_metrics_start:.2f}s", file=sys.stderr)

    # ── build table ──
    d = args.digits
    metric_columns = get_all_columns()
    headers = ["Model", "Dataset", "Quality", "N"] + metric_columns
    row_values = [model_name, args.dataset, args.quality_metric, str(len(preds))]
    row_values += [fmt(all_results.get(col), d) for col in metric_columns]
    rows = [row_values]

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # ── summary ──
    n_correct = sum(1 for p, g in zip(preds, golds) if p.strip() == g.strip())
    print(f"\n  Examples: {len(preds)}, Correct (exact): {n_correct}", file=sys.stderr)
    for col in metric_columns:
        val = all_results.get(col)
        print(f"  {col}: {fmt(val, 4)}", file=sys.stderr)
    print(file=sys.stderr)

    if args.output:
        Path(args.output).write_text(table + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(table)


if __name__ == "__main__":
    main()
