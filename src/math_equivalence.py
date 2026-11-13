"""
Сверка математических ответов по смыслу, а не по точному совпадению строк.

Ответ и эталон очищаются от оформления (``\\text{}``, единицы, ``$``, ``\\dfrac``),
затем сравниваются через sympy. Ответы из нескольких частей сравниваются
как кортежи, если оба в скобках, иначе как мультимножества.
"""

from __future__ import annotations

import re
import signal
from typing import Any, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)
_PARSE_TIMEOUT_S = 3
_SIMPLIFY_TIMEOUT_S = 5

_UNITS = (
    r"(?:dollars?|cents?|units?|degrees?|minutes?|hours?|seconds?|inches|inch|feet|foot"
    r"|miles?|mph|meters?|km|cm|mm|m|kg|g|years?|days?|weeks?|pounds?|percent|square|sq"
    r"|grade|th|st|nd|rd)"
)
_REPLACEMENTS = (
    ("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
    ("^\\circ", ""), ("^{\\circ}", ""), ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""),
    ("\\,", ""), ("\\!", ""), ("\\;", ""), ("\\ ", " "), ("\\cdot", "*"), ("\\times", "*"),
    ("°", ""), ('"', ""), ("\\infty", "oo"), ("≤", "\\le"), ("\\leq", "\\le"), ("\\geq", "\\ge"),
)


class _Timeout(Exception):
    pass


def _raise_timeout(*_: Any) -> None:
    raise _Timeout()


def _clean(text: Any) -> str:
    """Убирает оформление, не влияющее на значение ответа."""
    x = str(text or "").strip()
    x = re.sub(r"\\(?:text|mathrm|textbf|mbox|operatorname)\s*\{([^{}]*)\}", r"\1", x)
    for old, new in _REPLACEMENTS:
        x = x.replace(old, new)
    # Вариант ответа: "(B)" и "B." -> "B".
    x = re.sub(r"^\(?([A-Ea-e])\)?\.?$", lambda m: m.group(1).upper(), x.strip())
    # "x = 5", "x \in [0, 1]" -> правая часть.
    x = re.sub(r"^\s*[a-zA-Z]\s*(?:\\in|=)\s*", "", x)
    # Разделители тысяч: "1,000" -> "1000".
    if re.fullmatch(r"\s*-?\d{1,3}(,\s*\d{3})+(\.\d+)?\s*", x):
        x = x.replace(",", "")
    x = re.sub(r"_\{?\d+\}?$", "", x.strip())
    if re.search(_UNITS + r"\s*\^", x):
        x = re.sub(r"\s*\^\s*\{?2\}?\s*$", "", x)
    x = re.sub(r"(?<=[\d)}])\s*" + _UNITS + r"(?:\^\{?\d\}?)?\.?$", "", x.strip())
    return x.strip().rstrip(".").strip()


def _latex_to_sympy(x: str) -> str:
    """Переводит частые LaTeX-конструкции в синтаксис sympy."""
    for _ in range(6):
        y = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", x)
        y = re.sub(r"\\frac\s*(\d)\s*(\d)", r"((\1)/(\2))", y)
        y = re.sub(r"\\frac\s*(\d)\s*\{([^{}]+)\}", r"((\1)/(\2))", y)
        y = re.sub(r"\\frac\s*\{([^{}]+)\}\s*(\d)", r"((\1)/(\2))", y)
        y = re.sub(r"\\sqrt\s*\[(\d+)\]\s*\{([^{}]+)\}", r"((\2)**(1/(\1)))", y)
        y = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"(sqrt(\1))", y)
        y = re.sub(r"\\sqrt\s*(\d)", r"(sqrt(\1))", y)
        y = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", y)
        if y == x:
            break
        x = y
    x = x.replace("\\pi", "pi").replace("^", "**").replace("{", "(").replace("}", ")")
    return re.sub(r"\\(sin|cos|tan|ln|log)", r"\1", x)


def _to_sympy(x: str) -> Optional[sp.Expr]:
    """Разбирает выражение; None, если оно не разбирается или содержит отношения."""
    expr = _latex_to_sympy(x)
    if re.search(r"[\\_=<>]|\band\b", expr) or len(expr) > 120:
        return None
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(_PARSE_TIMEOUT_S)
    try:
        return sp.sympify(parse_expr(expr, transformations=_TRANSFORMATIONS, evaluate=True))
    except BaseException:
        return None
    finally:
        signal.alarm(0)


def _same_value(a: str, b: str) -> bool:
    if a == b:
        return True
    va, vb = _to_sympy(a), _to_sympy(b)
    if va is None or vb is None:
        return False
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(_SIMPLIFY_TIMEOUT_S)
    try:
        diff = sp.simplify(va - vb)
        return diff == 0 or abs(complex(sp.N(diff))) < 1e-9
    except BaseException:
        return False
    finally:
        signal.alarm(0)


def _split_top_level(x: str) -> List[str]:
    """Делит по запятым верхнего уровня, не заходя в скобки."""
    parts, depth, current = [], 0, ""
    for ch in x:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return [p.strip() for p in parts]


def _expand_alternatives(x: str) -> List[str]:
    m = re.match(r"^(.*?)\\pm(.*)$", x)
    if m:
        return [m.group(1) + "+" + m.group(2), m.group(1) + "-" + m.group(2)]
    return _split_top_level(x)


def is_equivalent(pred: Any, gold: Any) -> bool:
    """Совпадает ли ответ модели с эталоном по значению."""
    a, b = _clean(pred), _clean(gold)
    if not a:
        return False
    if a.lower().replace(" ", "") == b.lower().replace(" ", ""):
        return True
    if _same_value(a, b):
        return True
    if b and a[0] == b[0] and a[-1] == b[-1] and a[0] in "([" and a[-1] in ")]":
        left, right = _split_top_level(a[1:-1]), _split_top_level(b[1:-1])
        return len(left) == len(right) and all(_same_value(x, y) for x, y in zip(left, right))
    left, right = _expand_alternatives(a), _expand_alternatives(b)
    if len(left) == len(right) > 1:
        rest = list(right)
        for x in left:
            match = next((y for y in rest if _same_value(x, y)), None)
            if match is None:
                return False
            rest.remove(match)
        return True
    return False
