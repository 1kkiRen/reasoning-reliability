from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.math_equivalence import is_equivalent


@pytest.mark.parametrize(
    "pred, gold",
    [
        ("18", "18"),
        ("1,000", "1000"),
        (r"\$18", "18"),
        ("18 dollars", "18"),
        (r"\frac{5}{9}", r"\frac59"),
        ("0.09", "9/100"),
        (r"\dfrac{1}{2}", r"\frac{1}{2}"),
        (r"2\sqrt{2}", r"\sqrt{8}"),
        ("x = 5", "5"),
        ("3, -2", "-2, 3"),
        (r"1 \pm \sqrt{2}", r"1 + \sqrt{2}, 1 - \sqrt{2}"),
        ("(1, 2)", "(1,2)"),
        ("(B)", "B"),
        (r"90^\circ", "90"),
    ],
)
def test_equivalent_answers(pred, gold):
    assert is_equivalent(pred, gold)


@pytest.mark.parametrize(
    "pred, gold",
    [
        ("", "18"),
        ("17", "18"),
        ("(2, 1)", "(1, 2)"),
        ("3, 2", "3"),
        (r"\frac{5}{8}", r"\frac{5}{9}"),
    ],
)
def test_different_answers(pred, gold):
    assert not is_equivalent(pred, gold)
