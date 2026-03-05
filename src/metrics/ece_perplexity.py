"""
Метрика ECE (ожидаемая ошибка калибровки) — оценка на основе Perplexity.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import src.polygraph_setup

from lm_polygraph.ue_metrics.ece import ECE

from .base import MetricContext, MetricModule

logger = logging.getLogger(__name__)


class ECEPerplexityMetric(MetricModule):

    @property
    def name(self) -> str:
        return "ece_perplexity"

    @property
    def columns(self) -> List[str]:
        return ["ECE"]

    def add_cli_args(self, parser) -> None:
        parser.add_argument(
            "--ece", action="store_true", default=True,
            help="Compute ECE metric (default: True).",
        )
        parser.add_argument(
            "--no-ece", dest="ece", action="store_false",
            help="Skip ECE metric computation.",
        )

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if ctx.args and not getattr(ctx.args, "ece", True):
            return {"ECE": None}
        if ctx.binary_quality is None or ctx.uncertainty is None:
            return {"ECE": None}
        # Этот модуль используется как ECE по умолчанию (Perplexity/MaxProb).
        if (ctx.uncertainty_name or "") == "PTrue":
            return {"ECE": None}

        try:
            ece = ECE(normalize=True)
            val = float(ece(ctx.uncertainty.tolist(), ctx.binary_quality.tolist()))
        except Exception as exc:
            logger.warning("ECE computation failed: %s", exc)
            val = None

        return {"ECE": val}
