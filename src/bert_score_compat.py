"""Use BERTScore F1 while retaining the vendored scorer's configuration."""
from __future__ import annotations

import src.polygraph_setup
from lm_polygraph.generation_metrics.bert_score import BertScoreMetric as _BertScoreMetric


class BertScoreMetric(_BertScoreMetric):
    """The upstream wrapper selects precision; the benchmark uses F1."""

    def __str__(self) -> str:
        return "BertScoreF1"

    def __call__(self, stats, target_texts):
        # BERTScorer.score returns (precision, recall, F1), one value per answer.
        _, _, f1 = self.scorer.score(stats["greedy_texts"], target_texts)
        return f1.cpu().numpy()
