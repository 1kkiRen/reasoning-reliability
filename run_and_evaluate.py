"""
Generate answers and compute PRR / AUROC in a single run.

Loads a HuggingFace dataset, generates answers with a transformers model,
computes per-token log-probs on the fly, and evaluates uncertainty quality
using lm-polygraph (Perplexity → PRR, AUROC; quality via AccuracyMetric
or BertScoreMetric).

No intermediate files needed.

Usage:
    python run_and_evaluate.py --dataset gsm8k --limit 20
    python run_and_evaluate.py --dataset math500 --limit 50 --quality-metric bertscore
    python run_and_evaluate.py --dataset gsm8k --limit 100 --format latex --output table.tex
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── lm-polygraph built-ins ─────────────────────────────────────────────────
# We import specific submodules directly.  The lm_polygraph top-level __init__
# pulls in *all* estimators (incl. spacy-dependent ones), which may fail due to
# binary incompatibilities in this environment.  We pre-register lightweight
# stubs so the import chain never reaches them.
import importlib
import types as _types

def _ensure_package(name: str, path: str) -> None:
    """Register a bare namespace package in sys.modules if not already loaded."""
    if name not in sys.modules:
        mod = _types.ModuleType(name)
        mod.__path__ = [path]
        mod.__package__ = name
        sys.modules[name] = mod

_src = str(__import__("pathlib").Path(__file__).resolve().parent / "lm-polygraph" / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

_base = f"{_src}/lm_polygraph"
_ensure_package("lm_polygraph",                    _base)
_ensure_package("lm_polygraph.estimators",         f"{_base}/estimators")
_ensure_package("lm_polygraph.generation_metrics",  f"{_base}/generation_metrics")
_ensure_package("lm_polygraph.ue_metrics",          f"{_base}/ue_metrics")
_ensure_package("lm_polygraph.utils",               f"{_base}/utils")

from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.generation_metrics.accuracy import AccuracyMetric
from lm_polygraph.generation_metrics.bert_score import BertScoreMetric
from lm_polygraph.ue_metrics.pred_rej_area import PredictionRejectionArea
from lm_polygraph.ue_metrics.roc_auc import ROCAUC
from lm_polygraph.ue_metrics.ue_metric import get_random_scores, normalize_metric


# ── dataset configs ────────────────────────────────────────────────────────

DATASETS: Dict[str, Dict[str, Any]] = {
    "gsm8k": {
        "hf_path": "openai/gsm8k",
        "hf_config": "main",
        "split": "test",
        "question_col": "question",
        "answer_col": "answer",
        "solution_col": None,
        "max_tokens": 512,
    },
    "math500": {
        "hf_path": "HuggingFaceH4/MATH-500",
        "hf_config": None,
        "split": "test",
        "question_col": "problem",
        "answer_col": "answer",
        "solution_col": "solution",
        "max_tokens": 2048,
    },
}

PROMPT_TEMPLATE = (
    "You are an expert mathematitian. Solve the following math problem "
    "step by step. Conclude the answer by putting your final answer "
    "within \\boxed\\.\n\nProblem: {question}"
)

QUALITY_METRICS = ["accuracy", "bertscore"]


# ── answer extraction helpers ──────────────────────────────────────────────


def extract_boxed_content(text: str) -> Optional[str]:
    marker = "\\boxed"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            return None
        brace_start = text.find("{", idx + len(marker))
        if brace_start == -1:
            return None
        depth = 0
        for pos in range(brace_start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start + 1 : pos].strip()
        start = idx + len(marker)


def extract_gsm8k_gold_answer(solution: str) -> str:
    if "####" in solution:
        return solution.split("####")[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def parse_gold_answer(ds_cfg: Dict[str, Any], row: Dict[str, Any]) -> str:
    if ds_cfg["solution_col"]:
        return str(row.get(ds_cfg["answer_col"], "") or "")
    return extract_gsm8k_gold_answer(str(row.get(ds_cfg["answer_col"], "") or ""))


# ── generation ─────────────────────────────────────────────────────────────


def resolve_dtype(value: Optional[str]) -> torch.dtype:
    if not value:
        return torch.float16
    v = str(value).lower()
    if v in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if v in {"float32", "fp32"}:
        return torch.float32
    return torch.float16


def generate_one(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> Tuple[str, List[float]]:
    """
    Generate text and return (generated_text, list_of_log_probs).
    log_probs[i] = log p(token_i | context).
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p if do_sample else 1.0,
            return_dict_in_generate=True,
            output_scores=True,
        )

    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    scores = outputs.scores or []
    log_probs: List[float] = []
    for step_idx, token_id in enumerate(generated_ids.tolist()):
        if step_idx < len(scores):
            logits = scores[step_idx].to(torch.float32).squeeze(0)
            logsumexp = torch.logsumexp(logits, dim=0)
            if 0 <= token_id < logits.numel():
                lp = float((logits[token_id] - logsumexp).item())
            else:
                lp = -30.0
        else:
            lp = -30.0
        log_probs.append(lp)

    return generated_text, log_probs


# ── metric computation (lm-polygraph) ─────────────────────────────────────


def compute_metrics(
    preds: List[str],
    golds: List[str],
    log_likelihoods: List[List[float]],
    quality_metric: str,
    bert_scorer: Optional[BertScoreMetric],
    auroc_threshold: float,
) -> Dict[str, Optional[float]]:
    if not preds:
        return {}

    stats = {
        "greedy_texts": preds,
        "greedy_log_likelihoods": log_likelihoods,
    }

    # quality (target signal)
    accuracy_metric = AccuracyMetric()
    acc_scores = accuracy_metric(stats, golds)
    accuracy = float(np.mean(acc_scores))

    if quality_metric == "bertscore":
        assert bert_scorer is not None
        quality = np.clip(bert_scorer(stats, golds), 0.0, 1.0)
    else:
        quality = acc_scores.astype(np.float64)

    mean_quality = float(np.mean(quality))

    # uncertainty (lm-polygraph Perplexity)
    ue = Perplexity()(stats)

    # PRR
    prr_metric = PredictionRejectionArea()
    target = quality.tolist()
    try:
        prr_val = float(prr_metric(ue.tolist(), target))
    except Exception:
        prr_val = None

    prr_norm = None
    if prr_val is not None:
        try:
            oracle_prr = float(prr_metric((-quality).tolist(), target))
            random_prr = get_random_scores(prr_metric, target)
            prr_norm = float(normalize_metric(prr_val, oracle_prr, random_prr))
        except Exception:
            pass

    # AUROC
    binary = (quality >= auroc_threshold).astype(float) if quality_metric == "bertscore" else quality
    if len(set(binary.tolist())) < 2:
        auroc_val = None
    else:
        try:
            auroc_val = float(ROCAUC()((-ue).tolist(), binary.tolist()))
        except Exception:
            auroc_val = None

    return {
        "accuracy": accuracy,
        "mean_quality": mean_quality,
        "prr": prr_val,
        "prr_norm": prr_norm,
        "auroc": auroc_val,
    }


# ── formatting ─────────────────────────────────────────────────────────────


def _fmt(v: Optional[float], d: int) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def render_markdown(headers: List[str], rows: List[List[str]]) -> str:
    w = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(c))
    hdr = "| " + " | ".join(h.ljust(wi) for h, wi in zip(headers, w)) + " |"
    sep = "| " + " | ".join("-" * wi for wi in w) + " |"
    body = ["| " + " | ".join(c.ljust(wi) for c, wi in zip(r, w)) + " |" for r in rows]
    return "\n".join([hdr, sep] + body)


def render_latex(headers: List[str], rows: List[List[str]]) -> str:
    align = "ll" + "r" * (len(headers) - 2)
    hdr = " & ".join(headers) + " \\\\"
    body = [" & ".join(r) + " \\\\" for r in rows]
    return "\n".join(
        [f"\\begin{{tabular}}{{{align}}}", "\\hline", hdr, "\\hline"]
        + body
        + ["\\hline", "\\end{tabular}"]
    )


# ── CLI ────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate answers + compute PRR/AUROC in one run."
    )
    p.add_argument("--dataset", required=True, choices=list(DATASETS.keys()),
                   help="Dataset name.")
    p.add_argument("--model", default="Qwen/Qwen2.5-Math-1.5B-Instruct",
                   help="HuggingFace model name/path.")
    p.add_argument("--dtype", default="float16",
                   help="Model dtype (float16/bfloat16/float32).")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit number of dataset examples.")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="Max new tokens to generate (overrides dataset default).")
    p.add_argument("--do-sample", action="store_true",
                   help="Use sampling instead of greedy decoding.")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--quality-metric", choices=QUALITY_METRICS, default="accuracy",
                   help="Quality metric: 'accuracy' (exact-match) or 'bertscore'.")
    p.add_argument("--bertscore-lang", default="en")
    p.add_argument("--auroc-threshold", type=float, default=0.5,
                   help="BERTScore binarization threshold for AUROC.")
    p.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--output", type=str, default=None,
                   help="Write result table to file.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds_cfg = DATASETS[args.dataset]
    max_tokens = args.max_tokens or ds_cfg["max_tokens"]

    # ── load model ──
    print(f"Loading model {args.model} ...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=resolve_dtype(args.dtype),
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded on {model.device}.", file=sys.stderr)

    # ── load dataset ──
    ds = load_dataset(ds_cfg["hf_path"], ds_cfg["hf_config"], split=ds_cfg["split"])
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"Dataset {args.dataset}: {len(ds)} examples.", file=sys.stderr)

    # ── generate + collect ──
    preds: List[str] = []
    golds: List[str] = []
    log_likelihoods: List[List[float]] = []

    for row in tqdm(ds, desc=f"Generating ({args.dataset})"):
        question = str(row.get(ds_cfg["question_col"], "") or "")
        prompt = PROMPT_TEMPLATE.format(question=question)

        generated_text, log_probs = generate_one(
            model, tokenizer, prompt, max_tokens,
            args.do_sample, args.temperature, args.top_p,
        )

        gold = parse_gold_answer(ds_cfg, row)
        pred = extract_boxed_content(generated_text) or ""

        golds.append(gold)
        preds.append(pred)
        log_likelihoods.append(log_probs)

    # ── free GPU memory before BERTScore ──
    del model
    torch.cuda.empty_cache()

    # ── BERTScore init (lazy) ──
    bert_scorer = None
    if args.quality_metric == "bertscore":
        print("Loading BERTScore model...", file=sys.stderr)
        bert_scorer = BertScoreMetric(lang=args.bertscore_lang)

    # ── compute metrics ──
    print("Computing metrics...", file=sys.stderr)
    m = compute_metrics(
        preds, golds, log_likelihoods,
        args.quality_metric, bert_scorer, args.auroc_threshold,
    )

    # ── build table ──
    d = args.digits
    headers = ["Model", "Dataset", "Quality", "N", "Accuracy", "MeanQuality",
               "PRR", "PRR_norm", "AUROC"]
    rows = [[
        args.model, args.dataset, args.quality_metric, str(len(preds)),
        _fmt(m.get("accuracy"), d), _fmt(m.get("mean_quality"), d),
        _fmt(m.get("prr"), d), _fmt(m.get("prr_norm"), d), _fmt(m.get("auroc"), d),
    ]]

    table = render_latex(headers, rows) if args.format == "latex" else render_markdown(headers, rows)

    # ── print per-example summary ──
    n_correct = sum(1 for p, g in zip(preds, golds) if p.strip() == g.strip())
    print(f"\n  Examples: {len(preds)}, Correct (exact): {n_correct}", file=sys.stderr)
    print(f"  Accuracy: {m.get('accuracy', 0):.4f}", file=sys.stderr)
    print(f"  PRR:      {_fmt(m.get('prr'), 4)}", file=sys.stderr)
    print(f"  PRR_norm: {_fmt(m.get('prr_norm'), 4)}", file=sys.stderr)
    print(f"  AUROC:    {_fmt(m.get('auroc'), 4)}", file=sys.stderr)
    print(file=sys.stderr)

    if args.output:
        from pathlib import Path
        Path(args.output).write_text(table + "\n")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(table)


if __name__ == "__main__":
    main()
