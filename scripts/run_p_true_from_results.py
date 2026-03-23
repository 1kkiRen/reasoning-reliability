"""
Run P(True)-only evaluation for every generations.json under results/.

Outputs:
    results/<model>/<dataset>/p-true.md
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

# Ensure project root is importable when running as:
#   python scripts/run_p_true_from_results.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate as eval_script
from src.config_loader import list_configs, load_model_config
from src.formatting import fmt, render_latex, render_markdown
from src.metrics import MetricContext, get_metrics
from src.ue_estimators import compute_uncertainty, ece_metric_for_ue


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute P(True)-only metrics for all results/*/*/generations.json.",
    )
    p.add_argument(
        "--results-dir",
        default="results",
        help="Root directory with model/dataset subfolders.",
    )
    p.add_argument(
        "--p-true-batch-size",
        type=int,
        default=1,
        help="Microbatch size for P(True) computation.",
    )
    p.add_argument(
        "--quality-metric",
        choices=["accuracy", "bertscore"],
        default="accuracy",
        help="Quality metric to report alongside P(True)-based UE metrics.",
    )
    p.add_argument(
        "--quality-source",
        choices=["preds", "raw_texts"],
        default="preds",
        help=(
            "Source texts for quality computation: "
            "'preds' (extracted final answers) or 'raw_texts' (full generations)."
        ),
    )
    p.add_argument(
        "--auroc-threshold",
        type=float,
        default=0.5,
        help="BERTScore binarization threshold for AUROC.",
    )
    p.add_argument(
        "--format",
        choices=["markdown", "latex"],
        default="markdown",
        help="Output table format.",
    )
    p.add_argument(
        "--digits",
        type=int,
        default=4,
        help="Decimal digits in output.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        default=False,
        help="Skip folders that already contain p-true.md.",
    )
    return p.parse_args()


def discover_generations(results_dir: Path) -> List[Path]:
    files = sorted(results_dir.rglob("generations.json"))
    return [f for f in files if f.is_file()]


def resolve_model(
    model_dir_name: str,
    gen_data: Dict[str, Any],
    available_models: set[str],
) -> Tuple[Optional[str], Dict[str, Any]]:
    if model_dir_name in available_models:
        cfg = load_model_config(model_dir_name)
        model_name = cfg.get("name")
        if model_name:
            return str(model_name), cfg

    model_name = gen_data.get("metadata", {}).get("model_name")
    if model_name:
        return str(model_name), {}

    return None, {}


def build_base_context(
    gen_data: Dict[str, Any],
    *,
    quality_metric: str,
    quality_source: str,
    auroc_threshold: float,
    p_true_batch_size: int,
    whitebox_model: Any,
) -> Tuple[MetricContext, bool, List[str]]:
    preds: List[str] = gen_data["preds"]
    raw_texts: List[str] = gen_data.get("raw_texts", preds)
    golds: List[str] = gen_data["golds"]
    log_likelihoods: List[List[float]] = gen_data["log_likelihoods"]
    all_prompts: List[str] = gen_data["all_prompts"]
    all_greedy_tokens: List = gen_data.get("all_greedy_tokens", [None] * len(preds))
    all_attention: List[Optional[np.ndarray]] = gen_data["all_attention"]

    has_attention = any(x is not None for x in all_attention)

    fake_args = SimpleNamespace(
        auroc=True,
        prr=True,
        ece=True,
        attention_score=True,
        collect_attention=has_attention,
        _attention_score_layer=0,
        quality_metric=quality_metric,
        auroc_threshold=auroc_threshold,
        p_true_batch_size=p_true_batch_size,
    )

    extra_stats: Dict[str, Any] = {}
    if has_attention:
        extra_stats["greedy_tokens"] = [
            np.array(t, dtype=np.int64) if t is not None else None
            for t in all_greedy_tokens
        ]
        extra_stats["forwardpass_attention_weights"] = all_attention

    quality_raw_texts: Optional[List[str]]
    if quality_source == "raw_texts":
        quality_raw_texts = raw_texts
    else:
        quality_raw_texts = None

    ctx = MetricContext(
        preds=preds,
        golds=golds,
        log_likelihoods=log_likelihoods,
        input_texts=all_prompts,
        raw_texts=quality_raw_texts,
        quality_metric_name=quality_metric,
        auroc_threshold=auroc_threshold,
        extra_stats=extra_stats if extra_stats else None,
        args=fake_args,
        model=whitebox_model,
    )
    return ctx, has_attention, raw_texts


def compute_p_true_table(
    gen_file: Path,
    args: argparse.Namespace,
    available_models: set[str],
) -> str:
    gen_data = eval_script.load_generations(str(gen_file))
    model_dir_name = gen_file.parent.parent.name
    model_name, model_cfg = resolve_model(model_dir_name, gen_data, available_models)
    if not model_name:
        raise RuntimeError(
            f"Cannot resolve model for {gen_file}. "
            "Need matching configs/model/<name>.yaml or metadata.model_name."
        )

    whitebox_model, raw_model = eval_script.load_whitebox_model(model_name, model_cfg)
    try:
        base_ctx, has_attention, raw_texts_for_ptrue = build_base_context(
            gen_data,
            quality_metric=args.quality_metric,
            quality_source=args.quality_source,
            auroc_threshold=args.auroc_threshold,
            p_true_batch_size=args.p_true_batch_size,
            whitebox_model=whitebox_model,
        )

        metrics = get_metrics()
        quality_metric = next((m for m in metrics if m.name == "quality"), None)
        if quality_metric is None:
            raise RuntimeError("QualityMetric not found in metrics registry.")

        quality_results = quality_metric.compute(base_ctx)
        metrics_rest = [m for m in metrics if m is not quality_metric]

        ctx = copy.copy(base_ctx)
        ctx.stats = dict(base_ctx.stats)
        ctx.uncertainty = None
        ctx.uncertainty_name = None
        # P(True) always uses full generation text.
        ctx.stats["greedy_texts"] = raw_texts_for_ptrue

        try:
            estimator_label = compute_uncertainty(
                ctx,
                "p_true",
                whitebox_model=whitebox_model,
                attention_layer=0 if has_attention else None,
            )
        except Exception as exc:
            print(f"[WARN] UE 'p_true' failed for {gen_file}: {exc}", file=sys.stderr)
            estimator_label = "p_true"
            ctx.uncertainty = None
            ctx.uncertainty_name = "p_true"

        ctx.estimator_name = estimator_label
        row_results: Dict[str, Optional[float]] = dict(quality_results)

        ece_name = ece_metric_for_ue("p_true")
        metrics_for_ue = [
            m for m in metrics_rest
            if not m.name.startswith("ece_") or m.name == ece_name
        ]
        for metric in metrics_for_ue:
            row_results.update(metric.compute(ctx))

        model_label: str = gen_data.get("metadata", {}).get("model_name", "unknown")
        dataset_label: str = gen_data.get("metadata", {}).get("dataset", "unknown")
        n = len(gen_data["preds"])

        metric_columns = list(row_results.keys())
        headers = ["Model", "Dataset", "QualityMetric", "N", "Estimator"] + metric_columns
        row_values = [
            model_label,
            dataset_label,
            args.quality_metric,
            str(n),
            estimator_label,
        ] + [fmt(row_results.get(col), args.digits) for col in metric_columns]

        rows = [row_values]
        if args.format == "latex":
            return render_latex(headers, rows)
        return render_markdown(headers, rows)
    finally:
        del raw_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise SystemExit(f"Results directory not found: {results_dir}")

    gen_files = discover_generations(results_dir)
    if not gen_files:
        raise SystemExit(f"No generations.json found under: {results_dir}")

    available_models = set(list_configs("model"))
    done = 0
    failed = 0
    skipped = 0

    with tqdm(gen_files, desc="PTrue eval", unit="file") as pbar:
        for gen_file in pbar:
            out_path = gen_file.parent / "p-true.md"
            if args.skip_existing and out_path.exists():
                tqdm.write(f"[SKIP] {out_path}")
                skipped += 1
                pbar.set_postfix(done=done, skipped=skipped, failed=failed)
                continue

            tqdm.write(f"[RUN ] {gen_file}")
            try:
                table = compute_p_true_table(gen_file, args, available_models)
                out_path.write_text(table + "\n", encoding="utf-8")
                tqdm.write(f"[ OK ] {out_path}")
                done += 1
            except Exception as exc:
                tqdm.write(f"[FAIL] {gen_file}: {exc}")
                failed += 1
            pbar.set_postfix(done=done, skipped=skipped, failed=failed)

    print(
        f"Finished. done={done}, skipped={skipped}, failed={failed}, total={len(gen_files)}",
        file=sys.stderr,
    )

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
