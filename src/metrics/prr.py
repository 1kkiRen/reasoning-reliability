"""
Метрика PRR (отношение прогнозов к отклонениям).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import src.polygraph_setup
from lm_polygraph.ue_metrics.pred_rej_area import PredictionRejectionArea
from lm_polygraph.ue_metrics.ue_metric import get_random_scores, normalize_metric

from .base import MetricContext, MetricModule

logger = logging.getLogger(__name__)


class PRRMetric(MetricModule):
    def __init__(self) -> None:
        self._columns = ["PRR", "PRR_norm"]

    @property
    def name(self) -> str:
        return "prr"

    @property
    def columns(self) -> List[str]:
        return self._columns

    def add_cli_args(self, parser) -> None:
        parser.add_argument(
            "--prr", action="store_true", default=True,
            help="Compute PRR metric (default: True).",
        )
        parser.add_argument(
            "--no-prr", dest="prr", action="store_false",
            help="Skip PRR metric computation.",
        )

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        ue_name = getattr(ctx, "uncertainty_name", None) or "uncertainty"
        prr_key = f"PRR_{ue_name}"
        prr_norm_key = f"PRR_norm_{ue_name}"
        self._columns = [prr_key, prr_norm_key]

        if ctx.args and not getattr(ctx.args, "prr", True):
            return {prr_key: None, prr_norm_key: None}
        if ctx.quality_scores is None or ctx.uncertainty is None:
            return {prr_key: None, prr_norm_key: None}

        prr_metric = PredictionRejectionArea()
        target = ctx.quality_scores.tolist()
        ue = ctx.uncertainty

        prr_val: Optional[float] = None
        prr_norm: Optional[float] = None

        try:
            prr_val = float(prr_metric(ue.tolist(), target))
        except Exception:
            prr_val = None

        if prr_val is not None:
            try:
                oracle = float(prr_metric((-ctx.quality_scores).tolist(), target))
                random = get_random_scores(prr_metric, target)
                prr_norm = float(normalize_metric(prr_val, oracle, random))
            except Exception:
                pass

        return {prr_key: prr_val, prr_norm_key: prr_norm}
