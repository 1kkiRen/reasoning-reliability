"""
Metric plug-in registry with automatic discovery.

All ``.py`` files in this package (except ``base.py``) are scanned for
:class:`~metrics.base.MetricModule` subclasses.  To add a new metric,
simply drop a new module here — no registration boilerplate needed.
To disable a metric, rename the file (e.g. add a ``_`` prefix) or delete it.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from pathlib import Path
from typing import List

from .base import MetricContext, MetricModule

logger = logging.getLogger(__name__)

_registry: List[MetricModule] = []
_discovered = False


def discover_metrics() -> None:
    """Import every sibling module and collect MetricModule subclasses."""
    global _discovered
    if _discovered:
        return

    package_dir = Path(__file__).resolve().parent
    for finder, module_name, is_pkg in pkgutil.iter_modules([str(package_dir)]):
        if module_name in ("base",):
            continue
        try:
            module = importlib.import_module(f".{module_name}", package=__name__)
        except Exception as exc:
            logger.warning("Failed to import metric module %s: %s", module_name, exc)
            continue

        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, MetricModule)
                and attr is not MetricModule
            ):
                _registry.append(attr())

    _discovered = True


def get_metrics() -> List[MetricModule]:
    """Return all discovered metrics sorted by :pyattr:`MetricModule.order`."""
    discover_metrics()
    return sorted(_registry, key=lambda m: m.order)


def get_all_columns() -> List[str]:
    """Aggregate column names across all registered metrics (in order)."""
    cols: List[str] = []
    for m in get_metrics():
        cols.extend(m.columns)
    return cols
