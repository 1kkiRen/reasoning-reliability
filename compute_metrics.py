from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from calibration_metrics import normalize_answer



def load_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}") from exc


def load_parquet(path: Path) -> Iterable[Dict[str, object]]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: pyarrow.\n"
            "Install it (e.g. `pip install pyarrow`) to read Parquet results."
        ) from exc

    parquet_file = pq.ParquetFile(path)
    for row_group in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(row_group)
        for record in table.to_pylist():
            yield record


def load_records(path: Path) -> Iterable[Dict[str, object]]:
    if path.suffix.lower() == ".parquet":
        return load_parquet(path)
    return load_jsonl(path)


@dataclass
class ECEBinAccumulator:
    num_bins: int
    bin_totals: np.ndarray
    bin_correct: np.ndarray
    bin_conf: np.ndarray
    total: int = 0

    @classmethod
    def create(cls, num_bins: int) -> "ECEBinAccumulator":
        if num_bins <= 0:
            raise ValueError("num_bins must be positive")
        return cls(
            num_bins=num_bins,
            bin_totals=np.zeros(num_bins, dtype=float),
            bin_correct=np.zeros(num_bins, dtype=float),
            bin_conf=np.zeros(num_bins, dtype=float),
            total=0,
        )

    def add(self, conf: float, corr: float) -> None:
        conf = float(np.clip(conf, 0.0, 1.0))
        corr = float(corr)
        idx = min(int(conf * self.num_bins), self.num_bins - 1)
        self.bin_totals[idx] += 1.0
        self.bin_correct[idx] += corr
        self.bin_conf[idx] += conf
        self.total += 1

    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        nonzero = self.bin_totals > 0
        acc = np.zeros(self.num_bins, dtype=float)
        avg_conf = np.zeros(self.num_bins, dtype=float)
        acc[nonzero] = self.bin_correct[nonzero] / self.bin_totals[nonzero]
        avg_conf[nonzero] = self.bin_conf[nonzero] / self.bin_totals[nonzero]
        weights = self.bin_totals / float(self.total)
        return float(np.sum(weights * np.abs(acc - avg_conf)))


def _encode_tokens(tokenizer: Any, text: str) -> List[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _find_last_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> Optional[int]:
    if not needle:
        return None
    n = len(needle)
    if n > len(haystack):
        return None
    needle_list = list(needle)
    for start in range(len(haystack) - n, -1, -1):
        if haystack[start : start + n] == needle_list:
            return start
    return None


def _geometric_mean_prob(probs: Sequence[float]) -> float:
    if not probs:
        return 0.0
    if any(p <= 0.0 for p in probs):
        return 0.0
    mean_log = sum(math.log(p) for p in probs) / float(len(probs))
    return float(math.exp(mean_log))


@dataclass
class MetricsAccumulator:
    ece_bins: Dict[int, ECEBinAccumulator]
    token_ece: ECEBinAccumulator
    wtoken_bin_sums: np.ndarray
    token_positions: int = 0
    example_count: int = 0
    example_correct: int = 0
    brier_sum: float = 0.0

    def add_record(self, record: Dict[str, Any], tokenizer: Any) -> None:
        gold_answer = str(record.get("gold_answer", "") or "")
        pred_answer = str(record.get("final_answer", "") or "")
        if not pred_answer.strip():
            corr = 0.0
        else:
            corr = 1.0 if normalize_answer(pred_answer) == normalize_answer(gold_answer) else 0.0

        steps = record.get("steps") or []
        chosen_ids: List[int] = []
        for step in steps:
            try:
                chosen_ids.append(int(step.get("chosen_token_id")))
            except Exception:
                chosen_ids.append(-1)

        # Align steps to the final answer span for final-answer confidence.
        gold_answer_token_ids = _encode_tokens(tokenizer, gold_answer)
        pred_answer_token_ids = _encode_tokens(tokenizer, pred_answer)
        start = _find_last_subsequence(chosen_ids, pred_answer_token_ids)
        if start is None:
            start = max(0, len(chosen_ids) - len(pred_answer_token_ids))

        answer_steps = list(steps[start : start + len(pred_answer_token_ids)]) if steps else []
        gold_answer_len = len(gold_answer_token_ids)
        if len(answer_steps) < gold_answer_len:
            answer_steps = answer_steps + [None] * (gold_answer_len - len(answer_steps))
        else:
            answer_steps = answer_steps[:gold_answer_len]

        # Final-answer confidence: geometric mean of per-token chosen probs over the aligned answer span.
        answer_token_probs: List[float] = []
        for st in answer_steps:
            if st is None:
                continue
            try:
                answer_token_probs.append(float(st.get("chosen_prob", 0.0)))
            except Exception:
                continue
        conf = float(np.clip(_geometric_mean_prob(answer_token_probs), 0.0, 1.0))
        if not pred_answer.strip():
            conf = 0.0

        self.example_count += 1
        self.example_correct += int(corr)
        self.brier_sum += float((conf - corr) ** 2)
        for acc in self.ece_bins.values():
            acc.add(conf, corr)

        # Token-level metrics over gold solution tokens and full generated sequence.
        gold_solution = str(record.get("gold_solution", "") or "")
        generated_text = str(record.get("model_generated_text", "") or "")
        gold_solution_token_ids = _encode_tokens(tokenizer, gold_solution)
        generated_token_ids = _encode_tokens(tokenizer, generated_text)
        start = _find_last_subsequence(chosen_ids, generated_token_ids)
        if start is None:
            start = max(0, len(chosen_ids) - len(generated_token_ids))

        solution_steps = list(steps[start : start + len(generated_token_ids)]) if steps else []
        gold_solution_len = len(gold_solution_token_ids)
        if len(solution_steps) < gold_solution_len:
            solution_steps = solution_steps + [None] * (gold_solution_len - len(solution_steps))
        else:
            solution_steps = solution_steps[:gold_solution_len]

        for idx in range(gold_solution_len):
            st = solution_steps[idx]
            if st is None:
                self.token_ece.add(0.0, 0.0)
                self.token_positions += 1
                continue

            try:
                tconf = float(st.get("chosen_prob", 0.0))
                pred_id = int(st.get("chosen_token_id"))
            except Exception:
                self.token_ece.add(0.0, 0.0)
                self.token_positions += 1
                continue

            tcorr = 1.0 if pred_id == int(gold_solution_token_ids[idx]) else 0.0
            self.token_ece.add(tconf, tcorr)
            self.token_positions += 1

            # Weighted token-level ECE uses saved top-k probabilities or full vocab probs if available.
            topk = st.get("topk")
            if topk:
                for entry in topk:
                    try:
                        prob = float(entry.get("prob", 0.0))
                        if prob <= 0.0:
                            continue
                        prob = float(np.clip(prob, 0.0, 1.0))
                        token_id = int(entry.get("token_id"))
                    except Exception:
                        continue
                    bcorr = 1.0 if token_id == int(gold_solution_token_ids[idx]) else 0.0
                    b = min(int(prob * self.token_ece.num_bins), self.token_ece.num_bins - 1)
                    self.wtoken_bin_sums[b] += prob * (bcorr - prob)
            else:
                # Fall back to full probability vectors if present (e.g., Parquet outputs).
                probs = st.get("probs")
                if probs is None:
                    continue
                try:
                    prob_arr = np.asarray(probs, dtype=float)
                except Exception:
                    continue
                if prob_arr.ndim != 1 or prob_arr.size == 0:
                    continue
                mask = prob_arr > 0.0
                if not np.any(mask):
                    continue
                token_ids = np.nonzero(mask)[0]
                token_probs = prob_arr[mask]
                token_probs = np.clip(token_probs, 0.0, 1.0)
                gold_id = int(gold_solution_token_ids[idx])
                bcorr = (token_ids == gold_id).astype(float)
                bins = np.minimum(
                    (token_probs * self.token_ece.num_bins).astype(int),
                    self.token_ece.num_bins - 1,
                )
                contrib = token_probs * (bcorr - token_probs)
                bin_sums = np.bincount(
                    bins,
                    weights=contrib,
                    minlength=self.token_ece.num_bins,
                )
                self.wtoken_bin_sums[: len(bin_sums)] += bin_sums

    def compute(self) -> Dict[str, float]:
        if self.example_count == 0:
            return {
                "accuracy": 0.0,
                "brier": 0.0,
                **{f"ece_{b}": 0.0 for b in self.ece_bins.keys()},
                "t_ece": 0.0,
                "wt_t_ece": 0.0,
            }
        accuracy = float(self.example_correct / float(self.example_count))
        brier = float(self.brier_sum / float(self.example_count))
        token_ece = float(self.token_ece.compute())
        wt_t_ece = 0.0 if self.token_positions == 0 else float(
            np.sum(np.abs(self.wtoken_bin_sums)) / float(self.token_positions)
        )
        return {
            "accuracy": accuracy,
            **{f"ece_{b}": self.ece_bins[b].compute() for b in self.ece_bins.keys()},
            "brier": brier,
            "t_ece": token_ece,
            "wt_t_ece": wt_t_ece,
        }


def render_markdown(headers: List[str], rows: List[List[str]]) -> str:
    numeric_cols = set(range(2, len(headers)))
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def format_cell(value: str, width: int, is_numeric: bool) -> str:
        return value.rjust(width) if is_numeric else value.ljust(width)

    header_line = "| " + " | ".join(
        format_cell(headers[idx], widths[idx], idx in numeric_cols) for idx in range(len(headers))
    ) + " |"
    sep_line = "| " + " | ".join(
        ("-" * max(3, widths[idx] - 1) + ":" if idx in numeric_cols else ":" + "-" * max(3, widths[idx] - 1))
        for idx in range(len(headers))
    ) + " |"
    body_lines = [
        "| "
        + " | ".join(
            format_cell(row[idx], widths[idx], idx in numeric_cols) for idx in range(len(headers))
        )
        + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line] + body_lines)


def render_latex(headers: List[str], rows: List[List[str]]) -> str:
    align = "l" * 2 + "r" * (len(headers) - 2)
    header_line = " & ".join(headers) + " \\\\"
    body_lines = [" & ".join(row) + " \\\\" for row in rows]
    lines = [
        "\\begin{tabular}{" + align + "}",
        "\\hline",
        header_line,
        "\\hline",
        *body_lines,
        "\\hline",
        "\\end{tabular}",
    ]
    return "\n".join(lines)


def format_metric(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def build_rows(
    metrics_by_model: Dict[str, Dict[str, Dict[str, float] | None]],
    digits: int,
) -> List[List[str]]:
    rows: List[List[str]] = []
    for model in sorted(metrics_by_model.keys()):
        for dataset in sorted(metrics_by_model[model].keys()):
            metrics = metrics_by_model[model][dataset]
            if metrics is None:
                rows.append(
                    [
                        model,
                        dataset,
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                        "NA",
                        "",
                        "",
                    ]
                )
                continue
            rows.append(
                [
                    model,
                    dataset,
                    format_metric(metrics["accuracy"], digits),
                    format_metric(metrics["ece_5"], digits),
                    format_metric(metrics["ece_10"], digits),
                    format_metric(metrics["ece_15"], digits),
                    format_metric(metrics["brier"], digits),
                    format_metric(metrics["t_ece"], digits),
                    format_metric(metrics["wt_t_ece"], digits),
                ]
            )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute ECE and Brier metrics for results JSONL files.")
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="JSONL result files. Defaults to results/gsm8k.jsonl and results/math500.jsonl if present.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "latex"],
        default="markdown",
        help="Output table format.",
    )
    parser.add_argument(
        "--digits",
        type=int,
        default=4,
        help="Number of decimal places for metrics.",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default="Qwen/Qwen2.5-Math-1.5B-Instruct",
        help="HF model id/path used to load the tokenizer for token-level metrics.",
    )
    parser.add_argument(
        "--tokenizer-cache-dir",
        type=str,
        default=None,
        help="Cache directory for the HF tokenizer (overrides HF_HOME/TRANSFORMERS_CACHE).",
    )
    parser.add_argument(
        "--tokenizer-local-only",
        action="store_true",
        help="Do not download tokenizer files; use local cache only.",
    )
    parser.add_argument(
        "--token-bins",
        type=int,
        default=10,
        help="Number of bins for token-level ECE metrics (T-ECE and WT-T-ECE).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N records per file (debugging).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bins = [5, 10, 15]
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency: transformers.\n"
            "Install it (e.g. `pip install transformers`) and re-run to compute token-level metrics."
        ) from exc

    cache_dir = args.tokenizer_cache_dir or os.environ.get("TRANSFORMERS_CACHE") or os.environ.get("HF_HOME")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_model,
        trust_remote_code=True,
        cache_dir=cache_dir,
        local_files_only=args.tokenizer_local_only,
    )

    if args.files:
        file_paths = args.files
    else:
        results_dir = Path("results")
        file_paths = [str(path) for path in sorted(results_dir.glob("*.parquet"))]
    metrics_by_model: Dict[str, Dict[str, Dict[str, float] | None]] = {}

    for path_str in file_paths:
        path = Path(path_str)
        if not path.exists():
            print(f"Warning: missing results file: {path}", file=sys.stderr)
            continue

        per_group: Dict[Tuple[str, str], MetricsAccumulator] = {}
        for idx, record in enumerate(load_records(path), 1):
            if args.limit is not None and idx > args.limit:
                break

            dataset = str(record.get("dataset", "unknown") or "unknown")
            model = str(record.get("model_name", "unknown") or "unknown")
            key = (model, dataset)
            if key not in per_group:
                per_group[key] = MetricsAccumulator(
                    ece_bins={b: ECEBinAccumulator.create(b) for b in bins},
                    token_ece=ECEBinAccumulator.create(int(args.token_bins)),
                    wtoken_bin_sums=np.zeros(int(args.token_bins), dtype=float),
                )
            per_group[key].add_record(record, tokenizer)

        for (model, dataset), acc in per_group.items():
            metrics_by_model.setdefault(model, {})
            metrics_by_model[model][dataset] = acc.compute()

    headers = [
        "Model",
        "Dataset",
        "Accuracy",
        "ECE@5",
        "ECE@10",
        "ECE@15",
        "Brier",
        "T-ECE",
        "WT-T-ECE",
    ]
    rows = build_rows(metrics_by_model, args.digits)

    if args.format == "latex":
        print(render_latex(headers, rows))
    else:
        print(render_markdown(headers, rows))


if __name__ == "__main__":
    main()
