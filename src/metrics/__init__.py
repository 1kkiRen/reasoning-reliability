"""
Реестр подключаемых метрик с автоматическим обнаружением.

Все файлы ``.py`` в этом пакете (кроме ``base.py``) сканируются на наличие
подклассов :class:`~metrics.base.MetricModule`. Чтобы добавить новую метрику,
достаточно положить новый модуль сюда — регистрация не требуется.
Чтобы отключить метрику, переименуйте файл (например, добавьте префикс ``_``) или удалите его.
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
    """Импортирует все соседние модули и собирает подклассы MetricModule."""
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
    """Возвращает все найденные метрики, отсортированные по :pyattr:`MetricModule.order`."""
    discover_metrics()
    return sorted(_registry, key=lambda m: m.order)


def get_all_columns() -> List[str]:
    """Собирает имена столбцов всех зарегистрированных метрик (в порядке приоритета)."""
    cols: List[str] = []
    for m in get_metrics():
        cols.extend(m.columns)
    return cols
