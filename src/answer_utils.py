"""
Answer-extraction helpers shared between generation and evaluation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def extract_boxed_content(text: str) -> Optional[str]:
    r"""Extract the content of the last ``\boxed{…}`` block in *text*."""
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
    """Extract the numeric answer after ``####`` in GSM8K solutions."""
    if "####" in solution:
        return solution.split("####")[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def parse_gold_answer(ds_cfg: Dict[str, Any], row: Dict[str, Any]) -> str:
    """Return the gold-standard answer string from a dataset row."""
    if ds_cfg["solution_col"]:
        return str(row.get(ds_cfg["answer_col"], "") or "")
    return extract_gsm8k_gold_answer(str(row.get(ds_cfg["answer_col"], "") or ""))
