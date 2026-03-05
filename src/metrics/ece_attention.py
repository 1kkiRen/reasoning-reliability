"""
Метрика ECE (ожидаемая ошибка калибровки) — оценка на основе AttentionScore.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

import src.polygraph_setup

from .base import MetricContext, MetricModule

logger = logging.getLogger(__name__)

# Отложенный импорт — может быть недоступен в некоторых окружениях.
try:
    from lm_polygraph.estimators.attention_score import AttentionScore
    from lm_polygraph.ue_metrics.ece import ECE
    _AVAILABLE = True
except Exception:
    _AVAILABLE = False


class ECEAttentionMetric(MetricModule):

    @property
    def name(self) -> str:
        return "ece_attention_score"

    @property
    def columns(self) -> List[str]:
        return ["ECE"]

    def add_cli_args(self, parser) -> None:
        parser.add_argument(
            "--collect-attention", action="store_true", default=False,
            help="Collect attention maps via a separate forward pass "
                 "(required for AttentionScore ECE).",
        )
        parser.add_argument(
            "--attention-score", action="store_true", default=True,
            help="Compute AttentionScore ECE (default: True).",
        )
        parser.add_argument(
            "--no-attention-score", dest="attention_score",
            action="store_false",
            help="Skip AttentionScore ECE computation.",
        )

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if ctx.args and not getattr(ctx.args, "attention_score", True):
            return {"ECE": None}
        if not _AVAILABLE:
            return {"ECE": None}
        if ctx.binary_quality is None:
            return {"ECE": None}

        try:
            # Если UE уже посчитан как AttentionScore — используем его.
            if ctx.uncertainty is not None and (ctx.uncertainty_name or "").startswith("AttentionScore"):
                ue = ctx.uncertainty
            else:
                required_keys = {"greedy_tokens", "forwardpass_attention_weights"}
                if not required_keys.issubset(ctx.stats):
                    return {"ECE": None}
                layer = getattr(ctx.args, "_attention_score_layer", None) if ctx.args else None
                est = AttentionScore(layer=layer)
                ue = est(ctx.stats)

            if np.all(np.isnan(ue)):
                logger.warning("AttentionScore produced all-NaN scores; ECE set to None.")
                return {"ECE": None}

            ece = ECE(normalize=True)
            val = float(ece(ue.tolist(), ctx.binary_quality.tolist()))
        except Exception as exc:
            logger.warning("AttentionScore ECE computation failed: %s", exc)
            val = None

        return {"ECE": val}
