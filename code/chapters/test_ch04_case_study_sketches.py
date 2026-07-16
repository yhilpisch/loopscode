"""The AI Engineering Stack.
Chapter 4 - The Three Running Case Studies.

Regression tests for deterministic validation in the research and
quantitative starting points.

Run from the project root:

    python -m pytest code/chapters/test_ch04_case_study_sketches.py -q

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

from ch04_case_study_sketches import (  # noqa: E402
    LONG_WINDOW,
    compute_moving_average,
    quantitative_starting_point,
    research_starting_point,
    software_engineering_starting_point,
    validate_source_quotes,
)


def test_source_quote_must_occur_in_document():
    result = {
        "claims": [
            {
                "claim": "The result improved.",
                "source_quote": "not in the supplied source",
                "confidence": "high",
            }
        ]
    }
    with pytest.raises(ValueError, match="not present"):
        validate_source_quotes(result, "The measured result declined.")


def test_source_quote_accepts_exact_substring():
    result = {
        "claims": [
            {
                "claim": "The result declined.",
                "source_quote": "result declined",
                "confidence": "medium",
            }
        ]
    }
    validate_source_quotes(result, "The measured result declined in 2027.")


@pytest.mark.parametrize("window", [0, -1])
def test_moving_average_rejects_nonpositive_window(window):
    with pytest.raises(ValueError, match="positive"):
        compute_moving_average([1.0, 2.0], window)


def test_moving_average_rejects_insufficient_history():
    with pytest.raises(ValueError, match="not enough prices"):
        compute_moving_average([1.0, 2.0], 3)


def test_quantitative_starting_point_rejects_insufficient_history():
    with pytest.raises(ValueError, match="not enough prices"):
        quantitative_starting_point([1.0] * (LONG_WINDOW - 1))


def test_quantitative_starting_point_preserves_deterministic_signal():
    state = quantitative_starting_point([float(i) for i in range(1, 25)])
    assert state.short_ma > state.long_ma
    assert state.signal == "buy"


def test_research_starting_point_preserves_offline_contract():
    result = research_starting_point("An offline source document.")

    assert set(result) == {"summary", "claims"}
    assert isinstance(result["summary"], str)
    assert len(result["claims"]) == 1
    assert set(result["claims"][0]) == {
        "claim",
        "source_quote",
        "confidence",
    }
    assert result["claims"][0]["confidence"] in {"high", "medium", "low"}


def test_software_starting_point_preserves_offline_contract():
    result = software_engineering_starting_point(
        "def broken(: pass", "The file does not parse."
    )

    assert set(result) == {"diagnosis", "proposed_fix", "risk_level"}
    assert isinstance(result["diagnosis"], str)
    assert isinstance(result["proposed_fix"], str)
    assert result["risk_level"] in {"low", "medium", "high"}
