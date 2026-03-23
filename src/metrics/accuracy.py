"""
Метрика качества: accuracy и BERTScore + оценка неопределённости по перплексии.

Этот модуль выполняется с *приоритетом 0*, так как все остальные метрики
зависят от оценок качества и неопределённости, которые он записывает в :class:`MetricContext`.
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
    """Вычисляет точность, оценки качества и неопределённость по перплексии.

    Заполняет ``ctx.accuracy_scores``, ``ctx.quality_scores``,
    ``ctx.binary_quality``, ``ctx.uncertainty`` и словарь ``ctx.stats``
    для последующего использования другими метриками.
    """

    @property
    def name(self) -> str:
        return "quality"

    @property
    def columns(self) -> List[str]:
        return ["Accuracy", "MeanQuality"]

    @property
    def order(self) -> int:
        return 0  # должно выполняться первым

    # ------------------------------------------------------------------

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if not ctx.preds:
            return {"Accuracy": None, "MeanQuality": None}

        # создание словаря статистики lm-polygraph
        greedy_texts = ctx.raw_texts if ctx.raw_texts is not None else ctx.preds
        ctx.stats = {
            "greedy_texts": greedy_texts,
            "greedy_log_likelihoods": ctx.log_likelihoods,
        }
        if ctx.extra_stats:
            ctx.stats.update(ctx.extra_stats)
        if ctx.input_texts is not None:
            ctx.stats["input_texts"] = ctx.input_texts
        if ctx.model is not None:
            ctx.stats["model"] = ctx.model

        # точность
        acc_metric = AccuracyMetric()
        acc_scores = acc_metric(ctx.stats, ctx.golds)
        ctx.accuracy_scores = acc_scores
        ctx.accuracy = float(np.mean(acc_scores))

        # качество (accuracy или bertscore)
        if ctx.quality_metric_name == "bertscore":
            assert ctx.bert_scorer is not None
            quality = np.clip(ctx.bert_scorer(ctx.stats, ctx.golds), 0.0, 1.0)
        else:
            quality = acc_scores.astype(np.float64)

        ctx.quality_scores = quality
        ctx.mean_quality = float(np.mean(quality))

        # бинарное качество (используется для AUROC / ECE)
        if ctx.quality_metric_name == "bertscore":
            ctx.binary_quality = (quality >= ctx.auroc_threshold).astype(float)
        else:
            ctx.binary_quality = quality

        # неопределенность (Perplexity)
        perp = Perplexity()
        ctx.uncertainty = perp(ctx.stats)
        ctx.uncertainty_name = str(perp)

        return {
            "Accuracy": ctx.accuracy,
            "MeanQuality": ctx.mean_quality,
        }
