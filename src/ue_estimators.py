from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

import src.polygraph_setup

from lm_polygraph.estimators.max_probability import MaximumSequenceProbability
from lm_polygraph.estimators.perplexity import Perplexity
from lm_polygraph.estimators.p_true import PTrue
from lm_polygraph.stat_calculators.prompt import PromptCalculator
from lm_polygraph.utils.model import WhiteboxModel
from src.attention_score_compat import AttentionScore

try:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from src.metrics.base import MetricContext
except Exception:
    MetricContext = None  # type: ignore

logger = logging.getLogger(__name__)

P_TRUE_DEFAULT = "p_true"
P_TRUE_FINAL = "p_true_final"
P_TRUE_FULL = "p_true_full"
_P_TRUE_NAMES = {P_TRUE_DEFAULT, P_TRUE_FINAL, P_TRUE_FULL}


_ALIASES: Dict[str, str] = {
    "perplexity": "perplexity",
    "ppl": "perplexity",
    "maxprob": "maxprob",
    "max_probability": "maxprob",
    "maximum_sequence_probability": "maxprob",
    "p_true": P_TRUE_DEFAULT,
    "ptrue": P_TRUE_DEFAULT,
    "p_true_final": P_TRUE_FINAL,
    "ptrue_final": P_TRUE_FINAL,
    "p_true_final_answer": P_TRUE_FINAL,
    "ptrue_final_answer": P_TRUE_FINAL,
    "p_true_full": P_TRUE_FULL,
    "ptrue_full": P_TRUE_FULL,
    "p_true_full_solution": P_TRUE_FULL,
    "ptrue_full_solution": P_TRUE_FULL,
    "attention_score": "attention_score",
    "attn": "attention_score",
    "answer_length": "answer_length",
    "length": "answer_length",
}


def normalize_ue_name(name: str) -> str:
    key = (name or "").strip().lower()
    return _ALIASES.get(key, key)


def list_supported_estimators() -> Tuple[str, ...]:
    return tuple(sorted(set(_ALIASES.values())))


def is_p_true_estimator(ue_name: str) -> bool:
    return normalize_ue_name(ue_name) in _P_TRUE_NAMES


def ue_requires_whitebox(ue_name: str) -> bool:
    return is_p_true_estimator(ue_name)


def ece_metric_for_ue(ue_name: str) -> str:
    """
    Возвращает имя ECE-модуля, который должен быть активен для выбранного UE.
    """
    name = normalize_ue_name(ue_name)
    if name == "answer_length":
        return ""  # длина не вероятность, ECE не считаем
    if name in _P_TRUE_NAMES:
        return "ece_p_true"
    if name == "attention_score":
        return "ece_attention_score"
    return "ece_perplexity"


def _compute_p_true_batched(
    input_texts: List[str],
    greedy_texts: List[str],
    whitebox_model: WhiteboxModel,
    batch_size: int,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError(f"Некорректный --p-true-batch-size: {batch_size}. Должен быть > 0.")
    if len(input_texts) != len(greedy_texts):
        raise ValueError(
            "PTrue требует одинаковое число input_texts и greedy_texts: "
            f"{len(input_texts)} vs {len(greedy_texts)}."
        )

    calc = PromptCalculator()
    parts: List[np.ndarray] = []
    total = len(input_texts)

    # Прогресс-бар для этапа P(True): показывает ход обработки по примерам.
    with tqdm(total=total, desc="P(True)", unit="sample") as pbar:
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_inputs = input_texts[start:end]
            batch_greedy = greedy_texts[start:end]
            batch_stats = {
                "input_texts": batch_inputs,
                "greedy_texts": batch_greedy,
            }
            part = calc(batch_stats, batch_inputs, whitebox_model)["p_true"]
            parts.append(np.asarray(part))
            pbar.update(end - start)

    if not parts:
        return np.array([], dtype=np.float32)
    return np.concatenate(parts, axis=0)


def _validate_p_true_expected_token(whitebox_model: WhiteboxModel) -> None:
    tokenizer = whitebox_model.tokenizer
    token_ids = tokenizer(["True"])["input_ids"][0]
    filtered = [
        tid
        for tid in token_ids
        if tid != tokenizer.eos_token_id and tid != tokenizer.bos_token_id
    ]
    if len(filtered) != 1:
        raise ValueError(
            "PTrue требует, чтобы строка 'True' токенизировалась в 1 токен "
            f"(получено {len(filtered)}: {filtered})."
        )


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

    if name in _P_TRUE_NAMES:
        if whitebox_model is None:
            raise ValueError("PTrue требует whitebox-модель.")
        if ctx.input_texts is None:
            raise ValueError("PTrue требует input_texts в контексте.")
        _validate_p_true_expected_token(whitebox_model)

        # PromptCalculator в lm-polygraph не делает микробатчинг внутри.
        # На больших датасетах это может вызвать OOM на 7B+ моделях, поэтому чанкуем явно.
        ctx.stats["input_texts"] = ctx.input_texts
        if name == P_TRUE_FULL:
            greedy_texts = ctx.raw_texts
            estimator_label = "PTrue(full_solution)"
            if greedy_texts is None:
                raise ValueError(
                    "PTrue(full_solution) требует raw_texts в контексте "
                    "(полные сгенерированные решения)."
                )
        else:
            greedy_texts = ctx.stats.get("greedy_texts")
            estimator_label = (
                "PTrue(final_answer)" if name == P_TRUE_FINAL else "PTrue"
            )
            if greedy_texts is None:
                raise ValueError("PTrue требует greedy_texts в статистике контекста.")

        if len(greedy_texts) != len(ctx.input_texts):
            raise ValueError(
                "PTrue требует одинаковую длину input_texts и source_texts: "
                f"{len(ctx.input_texts)} vs {len(greedy_texts)}."
            )

        p_true_bs = int(getattr(ctx.args, "p_true_batch_size", 1) or 1)
        ctx.stats["p_true"] = _compute_p_true_batched(
            input_texts=ctx.input_texts,
            greedy_texts=list(greedy_texts),
            whitebox_model=whitebox_model,
            batch_size=p_true_bs,
        )

        est = PTrue()
        ctx.uncertainty = est(ctx.stats)
        ctx.uncertainty_name = str(est)
        return estimator_label

    if name == "answer_length":
        # Базовая линия: оценщик полезен, если обходит число токенов ответа.
        ctx.uncertainty = np.array([len(x) for x in ctx.log_likelihoods], dtype=np.float64)
        ctx.uncertainty_name = "AnswerLength"
        return "AnswerLength"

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
