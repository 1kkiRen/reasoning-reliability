"""
Bootstrap lm-polygraph namespace packages so they can be imported
from the vendored ``lm-polygraph/src`` directory.

Import this module **before** any ``from lm_polygraph …`` imports.
Python guarantees a module body executes only once, so multiple
``import polygraph_setup`` statements are safe and cheap.
"""

import sys
import types as _types
from pathlib import Path


def _ensure_package(name: str, path: str) -> None:
    """Register a bare namespace package in *sys.modules* if not already loaded."""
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
