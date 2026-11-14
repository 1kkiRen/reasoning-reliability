"""
Метрика качества: accuracy, BERTScore, F1 или сверка math + оценка неопределённости по перплексии.

Этот модуль выполняется с *приоритетом 0*, так как все остальные метрики
зависят от оценок качества и неопределённости, которые он записывает в :class:`MetricContext`.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

import src.polygraph_setup

from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.generation_metrics.accuracy import AccuracyMetric

from src.math_equivalence import is_equivalent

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

    @staticmethod
    def _normalize_text(text: Any) -> str:
        s = str(text or "").strip().lower()
        return re.sub(r"\s+", " ", s)

    @classmethod
    def _tokenize_for_f1(cls, text: Any) -> List[str]:
        s = cls._normalize_text(text)
        if not s:
            return []
        # Unicode letters include Cyrillic; retain separate numbers and math symbols.
        return re.findall(r"\d+\.\d+|\d+|[^\W\d_]+|[^\w\s]", s)

    @classmethod
    def _f1_one(cls, pred: Any, gold: Any) -> float:
        pred_tokens = cls._tokenize_for_f1(pred)
        gold_tokens = cls._tokenize_for_f1(gold)

        # Explicit empty-answer behavior:
        # - both empty => perfect agreement
        # - one empty  => complete mismatch
        if not pred_tokens and not gold_tokens:
            return 1.0
        if not pred_tokens or not gold_tokens:
            return 0.0

        overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if overlap <= 0:
            return 0.0

        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        denom = precision + recall
        if denom <= 0:
            return 0.0
        return float(2.0 * precision * recall / denom)

    @classmethod
    def _f1_scores(cls, preds: List[str], golds: List[str]) -> np.ndarray:
        n = min(len(preds), len(golds))
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            out[i] = cls._f1_one(preds[i], golds[i])
        return out

    def compute(self, ctx: MetricContext) -> Dict[str, Optional[float]]:
        if not ctx.preds:
            return {"Accuracy": None, "MeanQuality": None}

        # создание словаря статистики lm-polygraph
        ctx.stats = {
            "greedy_texts": ctx.preds,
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
        if ctx.quality_metric_name == "math":
            # exact match считает ошибкой "5/9" против "\frac{5}{9}"
            acc_scores = np.array(
                [float(is_equivalent(p, g)) for p, g in zip(ctx.preds, ctx.golds)]
            )
        ctx.accuracy_scores = acc_scores
        ctx.accuracy = float(np.mean(acc_scores))

        # качество (accuracy, math, bertscore или f1)
        if ctx.quality_metric_name == "bertscore":
            assert ctx.bert_scorer is not None
            quality = np.clip(ctx.bert_scorer(ctx.stats, ctx.golds), 0.0, 1.0)
        elif ctx.quality_metric_name == "f1":
            quality = self._f1_scores(ctx.preds, ctx.golds)
        else:
            quality = acc_scores.astype(np.float64)

        ctx.quality_scores = quality
        ctx.mean_quality = float(np.mean(quality))

        # бинарное качество (используется для AUROC / ECE)
        if ctx.quality_metric_name in {"bertscore", "f1"}:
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
