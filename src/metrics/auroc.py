"""
AUROC (Area Under Receiver-Operating-Characteristic) metric.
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
        return ["AUROC"]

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

        return {"AUROC": val}
