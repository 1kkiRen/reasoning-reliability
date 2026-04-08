"""
Вспомогательные функции извлечения ответов, используемые при генерации и оценке.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def extract_boxed_content(text: str) -> Optional[str]:
    r"""Извлекает содержимое последнего блока ``\boxed{…}`` из *text*."""
    marker = "\\boxed"
    start = 0
    last_content: Optional[str] = None

    while True:
        idx = text.find(marker, start)
        if idx == -1:
            return last_content
        brace_start = text.find("{", idx + len(marker))
        if brace_start == -1:
            return last_content
        depth = 0
        for pos in range(brace_start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    last_content = text[brace_start + 1 : pos].strip()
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


def parse_gold_answer(ds_cfg: Dict[str, Any], row: Dict[str, Any]) -> str:
    """Возвращает эталонный ответ из строки датасета."""
    if ds_cfg["solution_col"]:
        return str(row.get(ds_cfg["answer_col"], "") or "")
    return extract_gsm8k_gold_answer(str(row.get(ds_cfg["answer_col"], "") or ""))
