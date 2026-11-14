from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class AttentionScore:
    """
    Локальная версия AttentionScore, совместимая с оценщиком lm-polygraph.

    Принимает исходные полные attention-тензоры и компактные тензоры только
    с диагоналями, которые сохраняет src.generation. Формула неопределённости
    использует только диагональ attention, поэтому компактный формат не хранит
    O(seq_len^2) матрицы. Логарифмы усредняются по токенам каждой головы,
    затем по головам: длина ответа не умножает оценку неопределённости.
    """

    def __init__(self, layer: Optional[int] = None, gen_only: bool = False):
        self.layer = layer
        self.gen_only = gen_only

    def __str__(self) -> str:
        if self.gen_only:
            return f"AttentionScore gen-only (layer={self.layer})"
        return f"AttentionScore (layer={self.layer})"

    def __call__(self, stats: Dict[str, np.ndarray]) -> np.ndarray:
        layer = self.layer
        if layer is None:
            model = stats.get("model")
            if model is not None:
                layer = model.model.config.num_hidden_layers // 2
            else:
                layer = 0

        weights = stats["forwardpass_attention_weights"]
        greedy_tokens = stats["greedy_tokens"]
        scores = []

        for idx, attention_weight in enumerate(weights):
            if attention_weight is None:
                scores.append(np.nan)
                continue

            token_count = len(greedy_tokens[idx]) if idx < len(greedy_tokens) else 0
            score = _attention_score_one(
                np.asarray(attention_weight),
                layer=layer,
                token_count=token_count,
                gen_only=self.gen_only,
            )
            scores.append(score)

        return -np.asarray(scores, dtype=np.float64)


def _attention_score_one(
    attention_weight: np.ndarray,
    *,
    layer: int,
    token_count: int,
    gen_only: bool,
) -> float:
    if attention_weight.ndim == 5:
        layer_attention = _select_layer(attention_weight, layer)[0]
        return _score_full_matrices(layer_attention, token_count, gen_only)

    if attention_weight.ndim == 4:
        layer_attention = _select_layer(attention_weight, layer)
        return _score_full_matrices(layer_attention, token_count, gen_only)

    if attention_weight.ndim == 3:
        layer_attention = _select_layer(attention_weight, layer)
        return _score_diagonals(layer_attention, token_count, gen_only)

    if attention_weight.ndim == 2:
        return _score_diagonals(attention_weight, token_count, gen_only)

    return np.nan


def _select_layer(arr: np.ndarray, layer: int) -> np.ndarray:
    if arr.shape[0] <= 0:
        return arr
    return arr[min(max(layer, 0), arr.shape[0] - 1)]


def _score_full_matrices(
    layer_attention: np.ndarray,
    token_count: int,
    gen_only: bool,
) -> float:
    if layer_attention.ndim != 3:
        return np.nan

    scores = []
    for head_attention in layer_attention:
        if head_attention.ndim != 2:
            continue
        attn = head_attention
        if gen_only and token_count > 0:
            attn = attn[-token_count:-1, -token_count:-1]
        if attn.shape[0] != attn.shape[1]:
            continue
        scores.append(_score_diag(np.diag(attn)))

    return float(np.nanmean(scores)) if scores else np.nan


def _score_diagonals(
    layer_attention: np.ndarray,
    token_count: int,
    gen_only: bool,
) -> float:
    if layer_attention.ndim != 2:
        return np.nan

    scores = []
    for diag_vals in layer_attention:
        vals = diag_vals
        if gen_only and token_count > 0:
            vals = vals[-token_count:-1]
        scores.append(_score_diag(vals))

    return float(np.nanmean(scores)) if scores else np.nan


def _score_diag(diag_vals: np.ndarray) -> float:
    vals = np.asarray(diag_vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.mean(np.log(vals + 1e-12)))
