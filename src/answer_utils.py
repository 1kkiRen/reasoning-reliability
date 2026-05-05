"""
Вспомогательные функции извлечения ответов, используемые при генерации и оценке.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def extract_boxed_content(text: str) -> Optional[str]:
    r"""Извлекает содержимое последнего блока \boxed{...} из text."""
    marker = r"\boxed{"
    start = 0
    last_content: Optional[str] = None

    while True:
        idx = text.find(marker, start)
        if idx == -1:
            return last_content

        brace_start = idx + len(marker) - 1  # позиция символа '{'
        depth = 0

        for pos in range(brace_start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    last_content = text[brace_start + 1:pos].strip()
                    start = pos + 1
                    break
        else:
            return last_content


def extract_gsm8k_gold_answer(solution: str) -> str:
    """Извлекает числовой ответ после ``####`` в решениях GSM8K."""
    if "####" in solution:
        return solution.split("####")[-1].strip()
    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _raw_gold_value(row: Dict[str, Any], col: str) -> str:
    return str(row.get(col, "") or "").strip()


def parse_gold_answer(ds_cfg: Dict[str, Any], row: Dict[str, Any]) -> str:
    """Возвращает эталонный ответ из строки датасета."""
    gold_col = str(ds_cfg.get("gold_col") or ds_cfg.get("answer_col") or "").strip()
    gold_parser = str(ds_cfg.get("gold_parser") or "identity").strip().lower()
    if not gold_col:
        raise ValueError("Dataset config must define 'gold_col' or 'answer_col'.")

    raw = _raw_gold_value(row, gold_col)

    if gold_parser == "identity":
        return raw

    if gold_parser == "gsm8k_hash":
        return extract_gsm8k_gold_answer(raw)

    if gold_parser == "boxed":
        parsed = extract_boxed_content(raw)
        if parsed is None:
            raise ValueError(
                f"Could not extract boxed gold answer from column '{gold_col}'."
            )
        return parsed.strip()

    raise ValueError(f"Unknown gold_parser: {gold_parser}")
