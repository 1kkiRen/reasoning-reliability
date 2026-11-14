"""Regressions for normalized attention, BERTScore-F1 and Unicode token F1."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

from src.attention_score_compat import AttentionScore
from src.bert_score_compat import BertScoreMetric
from src.metrics.accuracy import QualityMetric
from src.metrics.base import MetricContext


def _attention(diagonal):
    return AttentionScore(layer=0)({
        "forwardpass_attention_weights": [diagonal],
        "greedy_tokens": [list(range(diagonal.shape[-1]))],
    })[0]


@pytest.mark.parametrize("layout", ["heads_diag", "layers_diag", "layers_full", "batch_full"])
def test_attention_matches_mean_log_diagonal_and_is_length_invariant(layout):
    diagonals = np.array([[0.8, 0.2], [0.5, 0.1]])

    def tensor(d):
        if layout == "heads_diag":
            return d
        if layout == "layers_diag":
            return d[None, ...]
        full = np.stack([np.diag(head) for head in d])[None, ...]
        return full[:, None, ...] if layout == "batch_full" else full

    expected = -np.log(diagonals + 1e-12).mean()
    assert _attention(tensor(diagonals)) == pytest.approx(expected)
    assert _attention(tensor(np.tile(diagonals, (1, 4)))) == pytest.approx(expected)


def test_attention_normalizes_finite_tokens_and_keeps_missing_values_nan():
    diagonal = np.array([[[0.5, np.nan, np.inf, 0.25]]])
    assert _attention(diagonal) == pytest.approx(-np.log(np.array([0.5, 0.25]) + 1e-12).mean())
    result = AttentionScore(layer=0)({
        "forwardpass_attention_weights": [None, np.empty((1, 1, 0))],
        "greedy_tokens": [[], []],
    })
    assert np.isnan(result).all()


def test_attention_full_and_compact_use_same_selected_generation_tokens():
    diagonal = np.array([[0.9, 0.8, 0.4, 0.2, 0.1]])
    estimator = AttentionScore(layer=0, gen_only=True)
    outputs = []
    for value in (diagonal[None], np.stack([np.diag(diagonal[0])])[None]):
        outputs.append(estimator({
            "forwardpass_attention_weights": [value], "greedy_tokens": [[1, 2, 3]],
        })[0])
    assert outputs == pytest.approx([-np.log(np.array([0.4, 0.2]) + 1e-12).mean()] * 2)


@pytest.mark.parametrize("pred,gold,expected", [
    ("да", "нет", 0.0),
    ("КОШКА", "кошка", 1.0),
    ("белая кошка", "чёрная кошка", 0.5),
    ("кошка кошка", "кошка", 2 / 3),
    ("да", "", 0.0),
    ("", "нет", 0.0),
    ("", "", 1.0),
    ("  \t", "", 1.0),
    ("42 рубля", "42 доллара", 0.5),
    ("x = 1.5", "x = 1.5", 1.0),
    ("a + b", "a - b", 2 / 3),
    ("café", "café", 1.0),
    ("ответ answer", "answer", 2 / 3),
])
def test_token_f1_includes_unicode_words(pred, gold, expected):
    assert QualityMetric._f1_one(pred, gold) == pytest.approx(expected)


def test_tokenizer_preserves_numbers_and_math_symbols():
    assert QualityMetric._tokenize_for_f1("Ответ: x=-1.5+2") == ["ответ", ":", "x", "=", "-", "1.5", "+", "2"]


def test_bertscore_uses_f1_for_quality_and_binary_target(monkeypatch):
    import lm_polygraph.generation_metrics.bert_score as upstream

    class FakeScorer:
        def __init__(self, *, lang):
            assert lang == "ru"

        def score(self, predictions, references):
            assert predictions == ["да", "нет"]
            assert references == ["да", "да"]
            return torch.tensor([0.2, 0.9]), torch.tensor([0.9, 0.2]), torch.tensor([0.6, 0.4])

    monkeypatch.setattr(upstream, "BERTScorer", FakeScorer)
    metric = BertScoreMetric(lang="ru")
    ctx = MetricContext(
        preds=["да", "нет"], golds=["да", "да"],
        log_likelihoods=[[-0.1], [-0.2]],
        quality_metric_name="bertscore", bert_scorer=metric,
    )
    result = QualityMetric().compute(ctx)
    np.testing.assert_allclose(ctx.quality_scores, [0.6, 0.4])
    np.testing.assert_array_equal(ctx.binary_quality, [1, 0])
    assert result["MeanQuality"] == pytest.approx(0.5)
    assert str(metric) == "BertScoreF1"


def test_russian_f1_reaches_quality_and_binary_target():
    ctx = MetricContext(
        preds=["да", "нет", "белая кошка"], golds=["да", "да", "чёрная кошка"],
        log_likelihoods=[[-0.1], [-0.2], [-0.3]], quality_metric_name="f1",
    )
    result = QualityMetric().compute(ctx)
    np.testing.assert_allclose(ctx.quality_scores, [1, 0, 0.5])
    np.testing.assert_array_equal(ctx.binary_quality, [1, 0, 1])
    assert result["MeanQuality"] == pytest.approx(0.5)


@pytest.mark.parametrize("quality", ["f1", "bertscore"])
def test_evaluate_exports_correct_quality_and_normalized_attention(tmp_path, monkeypatch, quality):
    import json
    import pyarrow.parquet as pq
    import evaluate
    import lm_polygraph.generation_metrics.bert_score as upstream

    class FakeScorer:
        def __init__(self, *, lang):
            assert lang == "ru"

        def score(self, predictions, references):
            # Distinct P and F1 expose accidental use of the upstream wrapper.
            return torch.tensor([0.1, 0.3]), torch.tensor([0.9, 0.7]), torch.tensor([0.8, 0.2])

    monkeypatch.setattr(upstream, "BERTScorer", FakeScorer)
    source = tmp_path / "generations.json"
    source.write_text(json.dumps({
        "version": 2, "metadata": {"model_name": "offline/fixture", "dataset": "fixture"},
        "preds": ["да", "нет"], "golds": ["да", "да"],
        "raw_texts": ["да", "нет"], "all_prompts": ["вопрос", "вопрос"],
        "log_likelihoods": [[-0.1] * 2, [-0.2] * 8],
        "all_greedy_tokens": [list(range(2)), list(range(8))],
    }))
    np.savez(source.with_suffix(".attn.npz"), **{
        "_total": np.array([2]), "_index": np.array([0, 1]),
        "_format": np.array(["diag_generated_block"]),
        "0": np.full((1, 2, 2), 0.5), "1": np.full((1, 2, 8), 0.5),
    })
    scores = tmp_path / "scores.parquet"
    table = tmp_path / "metrics.md"
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--generations", str(source), "--quality-metric", quality,
        "--bertscore-lang", "ru", "--output", str(table), "--ue-scores-output", str(scores),
    ])
    evaluate.main()
    records = pq.read_table(scores).to_pylist()
    attention = [row for row in records if row["ue_name"] == "attention_score"]
    assert len(attention) == 2
    np.testing.assert_allclose([row["ue_score"] for row in attention], [-np.log(0.5 + 1e-12)] * 2)
    lines = table.read_text().splitlines()
    headers = [cell.strip() for cell in lines[0].strip("|").split("|")]
    rows = [dict(zip(headers, [cell.strip() for cell in line.strip("|").split("|")])) for line in lines[2:]]
    assert {row["MeanQuality"] for row in rows} == {"0.5000"}
    assert next(row for row in rows if row["Estimator"] == "Perplexity")["AUROC"] == "1.0000"
    assert next(row for row in rows if row["Estimator"].startswith("AttentionScore"))["AUROC"] == "0.5000"
