"""
Метрика ECE (ожидаемая ошибка калибровки) — оценка на основе перплексии.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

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
        return ["ECE_Perplexity"]

    def add_cli_args(self, parser) -> None:
        parser.add_argument(
            "--ece", action="store_true", default=True,
            help="Compute ECE (Perplexity) metric (default: True).",
        )
        parser.add_argument(
            "--no-ece", dest="ece", action="store_false",
            help="Skip ECE (Perplexity) metric computation.",
        )

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if ctx.args and not getattr(ctx.args, "ece", True):
            return {"ECE_Perplexity": None}
        if ctx.binary_quality is None or ctx.uncertainty is None:
            return {"ECE_Perplexity": None}

        try:
            ece = ECE(normalize=True)
            val = float(ece(ctx.uncertainty.tolist(), ctx.binary_quality.tolist()))
        except Exception as exc:
            logger.warning("Perplexity ECE computation failed: %s", exc)
            val = None

        return {"ECE_Perplexity": val}
