from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.answer_utils import extract_boxed_content, parse_gold_answer
from src.config_loader import load_dataset_config


def test_extract_boxed_content_returns_last_boxed_span():
    text = r"Example answer \boxed{first} and final answer \boxed{42}."
    assert extract_boxed_content(text) == "42"


def test_extract_boxed_content_handles_nested_braces():
    text = r"Result: \boxed{\frac{1}{2}}"
    assert extract_boxed_content(text) == r"\frac{1}{2}"


def test_extract_boxed_content_ignores_prompt_echo_empty_box():
    text = (
        r"Solve the problem and end with \boxed{}."
        "\n\n"
        r"Work..."
        "\n"
        r"\boxed{18}"
    )
    assert extract_boxed_content(text) == "18"


def test_parse_gold_answer_identity():
    ds_cfg = {"gold_col": "answer", "gold_parser": "identity"}
    row = {"answer": "  42  "}
    assert parse_gold_answer(ds_cfg, row) == "42"


def test_parse_gold_answer_gsm8k_hash():
    ds_cfg = {"gold_col": "answer", "gold_parser": "gsm8k_hash"}
    row = {"answer": "Reasoning\n#### 128"}
    assert parse_gold_answer(ds_cfg, row) == "128"


def test_parse_gold_answer_boxed_from_solution():
    ds_cfg = {"gold_col": "solution", "gold_parser": "boxed"}
    row = {"solution": r"Therefore the result is \boxed{\frac{3}{7}}."}
    assert parse_gold_answer(ds_cfg, row) == r"\frac{3}{7}"


def test_parse_gold_answer_boxed_raises_when_missing():
    ds_cfg = {"gold_col": "solution", "gold_parser": "boxed"}
    row = {"solution": "No boxed answer here."}
    with pytest.raises(ValueError, match="Could not extract boxed gold answer"):
        parse_gold_answer(ds_cfg, row)


def test_load_dataset_config_putnam_variants_and_omnimath():
    putnam_v1, _ = load_dataset_config("putnam_axiom_v1")
    putnam_v2, _ = load_dataset_config("putnam_axiom_v2")
    omnimath, _ = load_dataset_config("omnimath")

    assert putnam_v1["question_col"] == "problem"
    assert putnam_v2["question_col"] == "original_problem"
    assert putnam_v1["gold_col"] == "solution"
    assert putnam_v2["gold_parser"] == "boxed"
    assert omnimath["gold_col"] == "answer"
    assert omnimath["gold_parser"] == "identity"
    assert omnimath["selection"]["type"] == "random_subset"
    assert omnimath["selection"]["size"] == 500
