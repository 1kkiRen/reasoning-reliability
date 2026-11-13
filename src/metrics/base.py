"""
Базовые классы для системы подключаемых метрик.

Чтобы создать новую метрику:
  1. Создайте новый файл ``.py`` внутри пакета ``metrics/``.
  2. Определите класс, унаследованный от :class:`MetricModule`.
  3. Реализуйте обязательные свойства и методы.
  4. Готово — реестр обнаружит его автоматически.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


# -- общий контекст, передаваемый в каждую метрику --------------------------

@dataclass
class MetricContext:
    """Общее хранилище данных, разделяемое между всеми модулями метрик.

    *Входные данные* устанавливаются исполнителем до запуска метрик.
    *Производные поля* (``quality_scores``, ``uncertainty``, …) заполняются
    метриками ранних стадий для повторного использования последующими.
    """

    # --- входные данные (устанавливаются в процессе запуска) ---
    preds: List[str]
    golds: List[str]
    log_likelihoods: List[List[float]]
    input_texts: Optional[List[str]] = None     # исходные промпты (нужны для некоторых UE)
    raw_texts: Optional[List[str]] = None       # полные сгенерированные решения (для PTrue full_solution)
    quality_metric_name: str = "accuracy"       # "accuracy" | "math" | "bertscore" | "f1"
    bert_scorer: Any = None
    auroc_threshold: float = 0.5
    extra_stats: Optional[Dict[str, Any]] = None
    args: Any = None                            # argparse.Namespace (параметры CLI)
    model: Any = None                           # модель (если нужна UE-оценщику)

    # --- словарь статистики lm-polygraph (создается единожды, используется совместно) ---
    stats: Dict[str, Any] = field(default_factory=dict)

    # --- производные поля (заполняются модулями метрик) ---
    accuracy: Optional[float] = None
    accuracy_scores: Optional[np.ndarray] = None
    quality_scores: Optional[np.ndarray] = None
    mean_quality: Optional[float] = None
    binary_quality: Optional[np.ndarray] = None
    uncertainty: Optional[np.ndarray] = None    # оценка неопределённости по перплексии
    uncertainty_name: Optional[str] = None      # имя используемого оценщика UE (например, Perplexity)
    estimator_name: Optional[str] = None        # человекочитаемое имя UE для вывода


# -- абстрактный модуль метрики ---------------------------------------------

class MetricModule(ABC):
    """Интерфейс, который должна реализовывать каждая подключаемая метрика."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Уникальное читаемое имя, например ``'prr'``."""
        ...

    @property
    @abstractmethod
    def columns(self) -> List[str]:
        """Заголовок(и) столбца(ов), добавляемых метрикой в таблицу результатов."""
        ...

    @abstractmethod
    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        """Вычисляет метрику. Возвращает ``{имя_столбца: значение}``."""
        ...

    # -- дополнительные хуки -------------------------------------------------------

    def add_cli_args(self, parser) -> None:
        """Регистрирует флаги CLI (вызывается при разборе аргументов)."""

    @property
    def order(self) -> int:
        """Приоритет выполнения (меньшее значение — раньше выполняется).

        Рекомендуемые диапазоны:
            0  — метрики качества / базовая статистика
           10  — оценки неопределённости
           20  — метрики оценивания (PRR, AUROC, ECE, …)
        """
        return 20
