"""
Метрика PRR (отношение прогнозов к отклонениям).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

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
        if ctx.args and not getattr(ctx.args, "prr", True):
            return {"PRR": None, "PRR_norm": None}
        if ctx.quality_scores is None or ctx.uncertainty is None:
            return {"PRR": None, "PRR_norm": None}
        # PRR is not informative when target quality is constant (all-correct/all-wrong).
        # In this case lm-polygraph returns a fixed 0.5 regardless of estimator ranking.
        if len(ctx.quality_scores) < 2 or np.isclose(
            float(np.min(ctx.quality_scores)),
            float(np.max(ctx.quality_scores)),
        ):
            logger.warning("PRR skipped: quality_scores are constant.")
            return {"PRR": None, "PRR_norm": None}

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

        return {"PRR": prr_val, "PRR_norm": prr_norm}
