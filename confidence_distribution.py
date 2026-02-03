from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Sequence

import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt


DEFAULT_FILES: Dict[str, Dict[str, str]] = {
    "qwen1.5b": {
        "GSM8K": "results/qwen1.5b_gsm8k.jsonl",
        "MATH": "results/qwen1.5b_math.jsonl",
    },
    "qwen7b": {
        "GSM8K": "results/qwen7b_gsm8k.jsonl",
        #"MATH": "results/qwen7b_math.jsonl",
    },
}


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


def extract_confidence(records: Sequence[Dict[str, object]], key: str = "confidence") -> np.ndarray:
    conf = np.array([float(record[key]) for record in records], dtype=float)
    return np.clip(conf, 0.0, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze confidence distributions from results JSONL files.")
    parser.add_argument("--bins", type=int, default=200, help="Number of points for KDE evaluation.")
    parser.add_argument(
        "--output_dir",
        default="confidence_plots",
        help="Directory to write per-model/dataset plots.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="DPI for the saved plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for model, datasets in DEFAULT_FILES.items():
        for dataset, path_str in datasets.items():
            path = Path(path_str)
            if not path.exists():
                print(f"Warning: missing results file for {model} {dataset}: {path}", file=sys.stderr)
                continue

            records = list(load_jsonl(path))
            conf = extract_confidence(records, key="confidence")
            if conf.size == 0:
                print(f"Warning: no confidence values for {model} {dataset}", file=sys.stderr)
                continue

            sns.set_theme(style="whitegrid")
            fig, ax = plt.subplots(figsize=(5.5, 3.5))
            sns.kdeplot(conf, ax=ax, fill=True, bw_adjust=0.8, clip=(0.0, 1.0))
            ax.set_title(f"{model} | {dataset}")
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Density")
            ax.set_xlim(0.0, 1.0)
            ax.grid(True, linewidth=0.5, alpha=0.6)
            plt.tight_layout()

            safe_model = model.replace("/", "_")
            safe_dataset = dataset.replace("/", "_")
            output_path = output_dir / f"{safe_model}_{safe_dataset}_confidence.pdf"
            fig.savefig(output_path, dpi=args.dpi, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved seaborn plot to: {output_path}")


if __name__ == "__main__":
    main()
