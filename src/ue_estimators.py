from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np

import src.polygraph_setup

from lm_polygraph.estimators.attention_score import AttentionScore
from lm_polygraph.estimators.max_probability import MaximumSequenceProbability
from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.estimators.p_true import PTrue
from lm_polygraph.stat_calculators.prompt import PromptCalculator
from lm_polygraph.utils.model import WhiteboxModel

try:
    from typing import TYPE_CHECKING
    if TYPE_CHECKING:
        from src.metrics.base import MetricContext
except Exception:
    MetricContext = None  # type: ignore

logger = logging.getLogger(__name__)


_ALIASES: Dict[str, str] = {
    "perplexity": "perplexity",
    "ppl": "perplexity",
    "maxprob": "maxprob",
    "max_probability": "maxprob",
    "maximum_sequence_probability": "maxprob",
    "p_true": "p_true",
    "ptrue": "p_true",
    "attention_score": "attention_score",
    "attn": "attention_score",
}


def normalize_ue_name(name: str) -> str:
    key = (name or "").strip().lower()
    return _ALIASES.get(key, key)


def list_supported_estimators() -> Tuple[str, ...]:
    return tuple(sorted(set(_ALIASES.values())))


def ue_requires_whitebox(ue_name: str) -> bool:
    return normalize_ue_name(ue_name) in {"p_true"}


def ece_metric_for_ue(ue_name: str) -> str:
    """
    Возвращает имя ECE-модуля, который должен быть активен для выбранного UE.
    """
    name = normalize_ue_name(ue_name)
    if name == "p_true":
        return "ece_p_true"
    if name == "attention_score":
        return "ece_attention_score"
    return "ece_perplexity"


def compute_uncertainty(
    ctx: "MetricContext",
    ue_name: str,
    *,
    whitebox_model: Optional[WhiteboxModel] = None,
    attention_layer: Optional[int] = None,
) -> str:
    """
    Рассчитывает UE для выбранного оценщика и записывает в ctx.
    Возвращает человекочитаемое имя оценщика (для колонки Estimator).
    """
    name = normalize_ue_name(ue_name)

    if name == "perplexity":
        est = Perplexity()
        ctx.uncertainty = est(ctx.stats)
        ctx.uncertainty_name = str(est)
        return str(est)

    if name == "maxprob":
        est = MaximumSequenceProbability()
        ctx.uncertainty = est(ctx.stats)
        ctx.uncertainty_name = str(est)
        return str(est)

    if name == "p_true":
        if whitebox_model is None:
            raise ValueError("PTrue требует whitebox-модель.")
        if ctx.input_texts is None:
            raise ValueError("PTrue требует input_texts в контексте.")

        # PromptCalculator использует input_texts и greedy_texts.
        ctx.stats["input_texts"] = ctx.input_texts
        if "p_true" not in ctx.stats:
            calc = PromptCalculator()
            ctx.stats.update(calc(ctx.stats, ctx.input_texts, whitebox_model))

        est = PTrue()
        ctx.uncertainty = est(ctx.stats)
        ctx.uncertainty_name = str(est)
        return str(est)

    if name == "attention_score":
        required = {"greedy_tokens", "forwardpass_attention_weights"}
        if not required.issubset(ctx.stats):
            logger.warning("AttentionScore недоступен: нет attention-статистики.")
            ctx.uncertainty = None
            ctx.uncertainty_name = "AttentionScore"
            return "AttentionScore"

        est = AttentionScore(layer=attention_layer)
        ue = est(ctx.stats)
        if np.all(np.isnan(ue)):
            logger.warning("AttentionScore дал все NaN; UE будет None.")
            ctx.uncertainty = None
        else:
            ctx.uncertainty = ue
        ctx.uncertainty_name = str(est)
        return str(est)

    supported = ", ".join(list_supported_estimators())
    raise ValueError(f"Неизвестный UE-оценщик '{ue_name}'. Доступные: {supported}.")
