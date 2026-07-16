"""The AI Engineering Stack.
Chapter 6 - Prompt Patterns That Generalize.

Regression tests for response handling, template rendering, and deterministic
signal validation in the prompt-pattern demonstration.

Run from the project root:

    python -m pytest code/chapters/test_ch06_prompt_patterns_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch06_prompt_patterns_demo as demo  # noqa: E402


def review(signal):
    """Build the semantic subset needed by the validator."""
    return {"conclusion": {"signal": signal}}


def test_signal_validator_accepts_computed_signal():
    demo.validate_signal_review(review("buy"), expected_signal="buy")


def test_signal_validator_rejects_model_substitution():
    with pytest.raises(ValueError, match="changed the deterministic signal"):
        demo.validate_signal_review(review("sell"), expected_signal="buy")


def test_signal_validator_rejects_missing_conclusion():
    with pytest.raises(ValueError, match="got None"):
        demo.validate_signal_review({}, expected_signal="buy")


def test_template_preserves_braces_in_task_input():
    template = demo.PromptTemplate(
        name="brace_input",
        instructions="Inspect input.",
        input_template="Payload: {input}",
    )
    _, rendered = template.render('{"signal": "buy"}')
    assert rendered == 'Payload: {"signal": "buy"}'
