"""
Инициализация пространств имён lm-polygraph для импорта
из встроенной директории ``lm-polygraph/src``.

Импортируйте этот модуль **перед** любыми импортами ``from lm_polygraph …``.
Python гарантирует однократное выполнение тела модуля, поэтому многократный
``import polygraph_setup`` безопасен и не несёт накладных расходов.
"""

import sys
import types as _types
from pathlib import Path


def _ensure_package(name: str, path: str) -> None:
    """Регистрирует пространство имён в *sys.modules*, если оно ещё не загружено."""
    if name not in sys.modules:
        mod = _types.ModuleType(name)
        mod.__path__ = [path]
        mod.__package__ = name
        sys.modules[name] = mod


_src = str(Path(__file__).resolve().parent.parent / "lm-polygraph" / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

_base = f"{_src}/lm_polygraph"
_ensure_package("lm_polygraph",                    _base)
_ensure_package("lm_polygraph.estimators",         f"{_base}/estimators")
_ensure_package("lm_polygraph.generation_metrics", f"{_base}/generation_metrics")
_ensure_package("lm_polygraph.ue_metrics",         f"{_base}/ue_metrics")
_ensure_package("lm_polygraph.utils",              f"{_base}/utils")
