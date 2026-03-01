"""
Quality metric: accuracy & BERTScore + Perplexity uncertainty estimator.

This module runs at *order 0* because every other metric depends on the
quality scores and uncertainty estimates it writes into :class:`MetricContext`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

import src.polygraph_setup

from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.generation_metrics.accuracy import AccuracyMetric
from lm_polygraph.generation_metrics.bert_score import BertScoreMetric

from .base import MetricContext, MetricModule


class QualityMetric(MetricModule):
    """Compute accuracy, quality scores, and Perplexity uncertainty.

    Populates ``ctx.accuracy_scores``, ``ctx.quality_scores``,
    ``ctx.binary_quality``, ``ctx.uncertainty``, and the ``ctx.stats`` dict
    so that downstream metrics can reuse them.
    """

    @property
    def name(self) -> str:
        return "quality"

    @property
    def columns(self) -> List[str]:
        return ["Accuracy", "MeanQuality"]

    @property
    def order(self) -> int:
        return 0  # must run first

    # ------------------------------------------------------------------

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if not ctx.preds:
            return {"Accuracy": None, "MeanQuality": None}

        # build lm-polygraph stats dict
        ctx.stats = {
            "greedy_texts": ctx.preds,
            "greedy_log_likelihoods": ctx.log_likelihoods,
        }
        if ctx.extra_stats:
            ctx.stats.update(ctx.extra_stats)

        # accuracy
        acc_metric = AccuracyMetric()
        acc_scores = acc_metric(ctx.stats, ctx.golds)
        ctx.accuracy_scores = acc_scores
        ctx.accuracy = float(np.mean(acc_scores))

        # quality (accuracy or bertscore)
        if ctx.quality_metric_name == "bertscore":
            assert ctx.bert_scorer is not None
            quality = np.clip(ctx.bert_scorer(ctx.stats, ctx.golds), 0.0, 1.0)
        else:
            quality = acc_scores.astype(np.float64)

        ctx.quality_scores = quality
        ctx.mean_quality = float(np.mean(quality))

        # binary quality (used by AUROC / ECE)
        if ctx.quality_metric_name == "bertscore":
            ctx.binary_quality = (quality >= ctx.auroc_threshold).astype(float)
        else:
            ctx.binary_quality = quality

        # Perplexity uncertainty
        ctx.uncertainty = Perplexity()(ctx.stats)

        return {
            "Accuracy": ctx.accuracy,
            "MeanQuality": ctx.mean_quality,
        }
