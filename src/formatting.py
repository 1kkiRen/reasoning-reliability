"""
Вспомогательные функции форматирования вывода: таблицы Markdown и LaTeX.
"""

from __future__ import annotations

from typing import List, Optional


def fmt(v: Optional[float], d: int) -> str:
    """Форматирует число с плавающей точкой до *d* знаков после запятой, или ``'N/A'`` при ``None``."""
    return "N/A" if v is None else f"{v:.{d}f}"


def render_markdown(headers: List[str], rows: List[List[str]]) -> str:
    w = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(c))
    hdr = "| " + " | ".join(h.ljust(wi) for h, wi in zip(headers, w)) + " |"
    sep = "| " + " | ".join("-" * wi for wi in w) + " |"
    body = [
        "| " + " | ".join(c.ljust(wi) for c, wi in zip(r, w)) + " |"
        for r in rows
    ]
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
