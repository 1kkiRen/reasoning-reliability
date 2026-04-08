from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.answer_utils import extract_boxed_content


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
