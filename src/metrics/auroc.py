"""
Метрика AUROC (площадь под ROC-кривой).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

import src.polygraph_setup

from lm_polygraph.ue_metrics.roc_auc import ROCAUC

from .base import MetricContext, MetricModule

logger = logging.getLogger(__name__)


class AUROCMetric(MetricModule):

    @property
    def name(self) -> str:
        return "auroc"

    @property
    def columns(self) -> List[str]:
        return ["AUROC", "AUROC_low", "AUROC_high"]

    def add_cli_args(self, parser) -> None:
        parser.add_argument(
            "--auroc", action="store_true", default=True,
            help="Compute AUROC metric (default: True).",
        )
        parser.add_argument(
            "--no-auroc", dest="auroc", action="store_false",
            help="Skip AUROC metric computation.",
        )

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if ctx.args and not getattr(ctx.args, "auroc", True):
            return {"AUROC": None}
        if ctx.binary_quality is None or ctx.uncertainty is None:
            return {"AUROC": None}

        binary = ctx.binary_quality
        if len(set(binary.tolist())) < 2:
            return {"AUROC": None}

        try:
            val = float(ROCAUC()((-ctx.uncertainty).tolist(), binary.tolist()))
        except Exception as exc:
            logger.warning("AUROC computation failed: %s", exc)
            val = None

        n_boot = int(getattr(ctx.args, "auroc_bootstrap", 0) or 0)
        if val is None or n_boot <= 0:
            return {"AUROC": val}
        low, high = self._bootstrap_ci(ctx.uncertainty, binary, n_boot)
        return {"AUROC": val, "AUROC_low": low, "AUROC_high": high}

    @staticmethod
    def _bootstrap_ci(uncertainty: np.ndarray, binary: np.ndarray, n_boot: int):
        """95%-интервал AUROC по бутстрэпу примеров."""
        rng = np.random.default_rng(0)
        ue = -np.asarray(uncertainty, dtype=np.float64)
        target = np.asarray(binary, dtype=np.float64)
        values = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(target), len(target))
            if target[idx].min() == target[idx].max():
                continue
            values.append(float(ROCAUC()(ue[idx].tolist(), target[idx].tolist())))
        if not values:
            return None, None
        low, high = np.percentile(values, [2.5, 97.5])
        return float(low), float(high)
