from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ModelPrediction:
    text: str
    pred_answer: Optional[str] = None
    confidence: Optional[float] = None
    token_logprobs: Optional[Sequence[float]] = None
    top_logprobs: Optional[Sequence[Dict[str, float]]] = None


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def _ensure_bins(num_bins: int) -> None:
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")


def _clamp_confidence(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _prediction_answer(prediction: ModelPrediction) -> str:
    if prediction.pred_answer is None:
        raise ValueError("Prediction is missing pred_answer for final-answer metrics")
    return prediction.pred_answer


def _prediction_confidence(prediction: ModelPrediction) -> float:
    if prediction.confidence is not None:
        return _clamp_confidence(prediction.confidence)
    if prediction.token_logprobs:
        return _clamp_confidence(_geometric_mean_prob(prediction.token_logprobs))
    raise ValueError("Prediction is missing confidence and token_logprobs")


def _geometric_mean_prob(token_logprobs: Sequence[float]) -> float:
    if not token_logprobs:
        return 0.0
    mean_logprob = sum(token_logprobs) / len(token_logprobs)
    return exp(mean_logprob)


def expected_calibration_error(
    num_bins: int, confidences: Sequence[float], correctness: Sequence[float]
) -> float:
    _ensure_bins(num_bins)
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have the same length")
    if len(confidences) == 0:
        return 0.0
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=float)

    bin_idx = np.minimum((conf * num_bins).astype(int), num_bins - 1)
    bin_totals = np.bincount(bin_idx, minlength=num_bins)
    bin_correct = np.bincount(bin_idx, weights=corr, minlength=num_bins)
    bin_conf = np.bincount(bin_idx, weights=conf, minlength=num_bins)

    nonzero = bin_totals > 0
    acc = np.zeros(num_bins, dtype=float)
    avg_conf = np.zeros(num_bins, dtype=float)
    acc[nonzero] = bin_correct[nonzero] / bin_totals[nonzero]
    avg_conf[nonzero] = bin_conf[nonzero] / bin_totals[nonzero]

    weights = bin_totals / conf.size
    return float(np.sum(weights * np.abs(acc - avg_conf)))


def vanilla_ece(
    num_bins: int,
    predictions: Sequence[ModelPrediction],
    gold_answers: Sequence[str],
    normalizer=normalize_answer,
) -> float:
    if len(predictions) != len(gold_answers):
        raise ValueError("predictions and gold_answers must have the same length")

    confidences = []
    correctness = []
    for idx in range(len(predictions)):
        pred = predictions[idx]
        gold = gold_answers[idx]
        pred_answer = normalizer(_prediction_answer(pred))
        gold_answer = normalizer(gold)
        confidences.append(_prediction_confidence(pred))
        correctness.append(1.0 if pred_answer == gold_answer else 0.0)

    return expected_calibration_error(num_bins, confidences, correctness)


def brier_score(
    predictions: Sequence[ModelPrediction],
    gold_answers: Sequence[str],
    normalizer=normalize_answer,
) -> float:
    if len(predictions) != len(gold_answers):
        raise ValueError("predictions and gold_answers must have the same length")
    if not predictions:
        return 0.0

    confidences = []
    correctness = []
    for idx in range(len(predictions)):
        pred = predictions[idx]
        gold = gold_answers[idx]
        pred_answer = normalizer(_prediction_answer(pred))
        gold_answer = normalizer(gold)
        confidences.append(_prediction_confidence(pred))
        correctness.append(1.0 if pred_answer == gold_answer else 0.0)

    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=float)
    return float(np.mean((conf - corr) ** 2))


def token_level_ece_legacy(
    num_bins: int,
    predictions: Sequence[ModelPrediction],
    gold_answers: Sequence[str],
    tokenizer: object,
) -> float:
    """
    Token-level ECE for legacy outputs that store per-token logprobs on the prediction object.

    Notes:
    - This compares token IDs from `prediction.text` vs the tokenized `gold_answers`.
    - For the new JSONL format with `steps` + `topk`, use `token_level_ece_from_steps_records`.

    Check review-literature for a detailed explanation
    """
    if len(predictions) != len(gold_answers):
        raise ValueError("predictions and gold_answers must have the same length")

    token_confidences = []
    token_correctness = []

    for pred, gold in zip(predictions, gold_answers):
        pred_tokens = _encode_tokens(tokenizer, pred.text)
        gold_tokens = _encode_tokens(tokenizer, gold)
        confidences = list(_token_confidences(pred))

        gold_len = len(gold_tokens)
        if len(confidences) < gold_len:
            confidences.extend([0.0] * (gold_len - len(confidences)))
        else:
            confidences = confidences[:gold_len]

        if len(pred_tokens) < gold_len:
            pred_tokens = list(pred_tokens) + [None] * (gold_len - len(pred_tokens))
        else:
            pred_tokens = pred_tokens[:gold_len]

        for idx in range(gold_len):
            token_confidences.append(confidences[idx])
            token_correctness.append(1.0 if pred_tokens[idx] == gold_tokens[idx] else 0.0)

    return expected_calibration_error(num_bins, token_confidences, token_correctness)


def token_level_ece(
    num_bins: int,
    records: Iterable[Dict[str, Any]],
    tokenizer: object,
    *,
    pred_answer_key: str = "model_generated_text",
    gold_answer_key: str = "gold_solution",
    steps_key: str = "steps",
) -> float:
    """
    Token-level ECE (T-ECE) for the new JSONL format produced by `generate_one_with_steps`.

    Alias for `token_level_ece_from_steps_records` (kept for backwards API stability in this repo).
    """
    return token_level_ece_from_steps_records(
        num_bins,
        records,
        tokenizer,
        pred_answer_key=pred_answer_key,
        gold_answer_key=gold_answer_key,
        steps_key=steps_key,
    )


def token_level_ece_from_steps_records(
    num_bins: int,
    records: Iterable[Dict[str, Any]],
    tokenizer: object,
    *,
    pred_answer_key: str = "model_generated_text",
    gold_answer_key: str = "gold_solution",
    steps_key: str = "steps",
) -> float:
    """
    Token-level ECE (T-ECE) for the new JSONL format produced by `generate_one_with_steps`.

    For each example i and each token position t (aligned to the tokenized gold solution):
      - confidence = P_i,t(chosen token) taken from `steps[t]["chosen_prob"]` on the *generated span*
      - correctness = 1 if chosen_token_id == gold_token_id at that position else 0

    We align steps to the predicted span by locating the tokenized `model_generated_text` as a
    subsequence of the generated token ids (`steps[*].chosen_token_id`). If not found, we fall
    back to using the last `len(predicted_tokens)` steps.
    """
    token_confidences: list[float] = []
    token_correctness: list[float] = []

    for record in records:
        aligned = _align_answer_steps(
            record,
            tokenizer,
            pred_answer_key=pred_answer_key,
            gold_answer_key=gold_answer_key,
            steps_key=steps_key,
        )
        gold_token_ids = aligned["gold_token_ids"]
        answer_steps = aligned["answer_steps"]

        gold_len = len(gold_token_ids)
        for idx in range(gold_len):
            step = answer_steps[idx] if idx < len(answer_steps) else None
            if step is None:
                token_confidences.append(0.0)
                token_correctness.append(0.0)
                continue

            conf = _clamp_confidence(float(step.get("chosen_prob", 0.0)))
            pred_id = step.get("chosen_token_id")
            token_confidences.append(conf)
            token_correctness.append(1.0 if int(pred_id) == int(gold_token_ids[idx]) else 0.0)

    return expected_calibration_error(num_bins, token_confidences, token_correctness)


def weighted_token_level_ece(
    num_bins: int,
    records: Iterable[Dict[str, Any]],
    tokenizer: object,
    *,
    pred_answer_key: str = "model_generated_text",
    gold_answer_key: str = "gold_solution",
    steps_key: str = "steps",
) -> float:
    return weighted_token_level_ece_from_steps_records(
        num_bins,
        records,
        tokenizer,
        pred_answer_key=pred_answer_key,
        gold_answer_key=gold_answer_key,
        steps_key=steps_key,
    )


def weighted_token_level_ece_from_steps_records(
    num_bins: int,
    records: Iterable[Dict[str, Any]],
    tokenizer: object,
    *,
    pred_answer_key: str = "model_generated_text",
    gold_answer_key: str = "gold_solution",
    steps_key: str = "steps",
) -> float:
    r"""
    Weighted Token-level ECE (wT-ECE) for the new JSONL format with saved top-k probabilities.

    Following the definition (using bins I_b over probability values):

      - For each example i and token position t, we have a (partial) distribution P_{i,t}(y)
        from the saved top-k list: `steps[*]["topk"]`.
      - For each candidate token y with probability p = P_{i,t}(y), define correctness
            C_{i,t}(y) = 1[y == y*_{i,t}],
        where y*_{i,t} is the gold token id at that position.

    The metric is computed as:

        wT-ECE = (1/L) * sum_{b=1..M} | sum_{i,t} sum_{y: p in I_b} p * (C_{i,t}(y) - p) |

    where L is the total number of gold-solution token positions across all examples.

    Notes:
    - We use only the saved top-k probabilities (no renormalization, no "other" bucket).
    - Steps are aligned to the predicted span using the same logic as T-ECE.
    """
    _ensure_bins(num_bins)
    bin_sums = np.zeros(num_bins, dtype=float)
    total_positions = 0

    for record in records:
        aligned = _align_answer_steps(
            record,
            tokenizer,
            pred_answer_key=pred_answer_key,
            gold_answer_key=gold_answer_key,
            steps_key=steps_key,
        )
        gold_token_ids = aligned["gold_token_ids"]
        answer_steps = aligned["answer_steps"]

        gold_len = len(gold_token_ids)
        total_positions += gold_len

        for idx in range(gold_len):
            step = answer_steps[idx] if idx < len(answer_steps) else None
            if step is None:
                continue

            gold_id = int(gold_token_ids[idx])
            topk = step.get("topk") or []
            for entry in topk:
                try:
                    token_id = int(entry.get("token_id"))
                    prob = _clamp_confidence(float(entry.get("prob", 0.0)))
                except (TypeError, ValueError):
                    continue

                if prob <= 0.0:
                    continue
                corr = 1.0 if token_id == gold_id else 0.0
                b = min(int(prob * num_bins), num_bins - 1)
                bin_sums[b] += prob * (corr - prob)

    if total_positions == 0:
        return 0.0
    return float(np.sum(np.abs(bin_sums)) / float(total_positions))
    

def _encode_tokens(tokenizer: object, text: str) -> Sequence[int]:
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)

def _token_confidences(prediction: ModelPrediction) -> Iterable[float]:
    if prediction.top_logprobs:
        for idx, entry in enumerate(prediction.top_logprobs):
            if entry:
                yield _clamp_confidence(exp(max(entry.values())))
            elif prediction.token_logprobs and idx < len(prediction.token_logprobs):
                yield _clamp_confidence(exp(prediction.token_logprobs[idx]))
            else:
                yield 0.0
        return

    if prediction.token_logprobs:
        for logprob in prediction.token_logprobs:
            yield _clamp_confidence(exp(logprob))
        return

    raise ValueError("Prediction is missing top_logprobs and token_logprobs")


def _find_last_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> Optional[int]:
    if not needle:
        return None
    n = len(needle)
    if n > len(haystack):
        return None
    for start in range(len(haystack) - n, -1, -1):
        if haystack[start : start + n] == list(needle):
            return start
    return None


def _align_answer_steps(
    record: Dict[str, Any],
    tokenizer: object,
    *,
    pred_answer_key: str,
    gold_answer_key: str,
    steps_key: str,
) -> Dict[str, Any]:
    gold_answer = str(record.get(gold_answer_key, "") or "")
    pred_answer = str(record.get(pred_answer_key, "") or "")

    gold_token_ids = list(_encode_tokens(tokenizer, gold_answer))
    pred_token_ids = list(_encode_tokens(tokenizer, pred_answer))

    steps = record.get(steps_key) or []
    try:
        chosen_ids = [int(step.get("chosen_token_id")) for step in steps]
    except Exception:
        chosen_ids = []

    start = _find_last_subsequence(chosen_ids, pred_token_ids)
    if start is None:
        start = max(0, len(chosen_ids) - len(pred_token_ids))

    answer_steps = list(steps[start : start + len(pred_token_ids)]) if steps else []

    # Pad/trim the aligned steps to gold length for consistent per-position alignment.
    gold_len = len(gold_token_ids)
    if len(answer_steps) < gold_len:
        answer_steps = answer_steps + [None] * (gold_len - len(answer_steps))
    else:
        answer_steps = answer_steps[:gold_len]

    return {
        "gold_token_ids": gold_token_ids,
        "pred_token_ids": pred_token_ids,
        "answer_steps": answer_steps,
    }
