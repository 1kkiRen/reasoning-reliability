"""
Base classes for the pluggable metric system.

To create a new metric:
  1. Create a new ``.py`` file inside the ``metrics/`` package.
  2. Define a class that inherits from :class:`MetricModule`.
  3. Implement the required properties and methods.
  4. That's it – the registry discovers it automatically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


# ── shared context passed to every metric ──────────────────────────────────

@dataclass
class MetricContext:
    """Read/write bag of data shared across all metric modules.

    *Inputs* are set by the runner before any metric runs.
    *Derived fields* (``quality_scores``, ``uncertainty``, …) are populated
    by earlier-stage metrics so that later ones can reuse them.
    """

    # --- inputs (set by the runner) ---
    preds: List[str]
    golds: List[str]
    log_likelihoods: List[List[float]]
    quality_metric_name: str = "accuracy"       # "accuracy" | "bertscore"
    bert_scorer: Any = None
    auroc_threshold: float = 0.5
    extra_stats: Optional[Dict[str, Any]] = None
    args: Any = None                            # argparse.Namespace

    # --- lm-polygraph stats dict (built once, shared) ---
    stats: Dict[str, Any] = field(default_factory=dict)

    # --- derived fields (populated by metric modules) ---
    accuracy: Optional[float] = None
    accuracy_scores: Optional[np.ndarray] = None
    quality_scores: Optional[np.ndarray] = None
    mean_quality: Optional[float] = None
    binary_quality: Optional[np.ndarray] = None
    uncertainty: Optional[np.ndarray] = None    # Perplexity UE


# ── abstract metric module ─────────────────────────────────────────────────

class MetricModule(ABC):
    """Interface that every pluggable metric must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique human-readable name, e.g. ``'prr'``."""
        ...

    @property
    @abstractmethod
    def columns(self) -> List[str]:
        """Column header(s) this metric adds to the result table."""
        ...

    @abstractmethod
    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        """Run the metric. Return ``{column_name: value}``."""
        ...

    # -- optional hooks -------------------------------------------------------

    def add_cli_args(self, parser) -> None:
        """Register any CLI flags (called during argument parsing)."""

    @property
    def order(self) -> int:
        """Execution priority (lower runs first).

        Suggested ranges:
            0  – quality / base statistics
           10  – uncertainty estimators
           20  – evaluation metrics (PRR, AUROC, ECE, …)
        """
        return 20
