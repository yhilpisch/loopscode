"""The AI Engineering Stack.
Chapter 5 - Instructions, Tasks, and Behavioral Contracts.

Regression tests for response handling and deterministic semantic validation
in the behavioral-contract demonstration.

Run from the project root:

    python -m pytest code/chapters/test_ch05_behavioral_contracts_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch05_behavioral_contracts_demo as demo  # noqa: E402


class FakeResponses:
    """Capture a request and return one response-shaped object."""

    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def response(*, status="completed", text="ok", reason=None):
    """Build a minimal SDK response-shaped object."""
    details = SimpleNamespace(reason=reason) if reason else None
    return SimpleNamespace(
        status=status,
        output_text=text,
        incomplete_details=details,
    )


def test_call_rejects_incomplete_response(monkeypatch):
    result = response(status="incomplete", text="part", reason="max_output_tokens")
    fake = SimpleNamespace(responses=FakeResponses(result))
    monkeypatch.setattr(demo, "client", fake)

    with pytest.raises(RuntimeError, match="max_output_tokens"):
        demo._call("application rule", "task input")


def test_call_does_not_parse_completed_refusal_as_text(monkeypatch):
    fake = SimpleNamespace(responses=FakeResponses(response(text="")))
    monkeypatch.setattr(demo, "client", fake)

    with pytest.raises(RuntimeError, match="inspect for refusal"):
        demo._call("application rule", "task input")


def test_call_requests_and_parses_strict_structure(monkeypatch):
    payload = {"signal": "buy", "confidence": "low", "rationale": "x", "flags": []}
    responses = FakeResponses(response(text=json.dumps(payload)))
    monkeypatch.setattr(demo, "client", SimpleNamespace(responses=responses))

    result = demo._call(
        "application rule",
        "task input",
        schema=demo.RISK_SCHEMA,
    )

    assert result == payload
    assert responses.kwargs["instructions"] == "application rule"
    assert responses.kwargs["input"] == "task input"
    assert responses.kwargs["text"]["format"]["strict"] is True


def test_risk_review_accepts_matching_deterministic_signal():
    demo.validate_risk_review({"signal": "buy"}, expected_signal="buy")


def test_risk_review_rejects_changed_deterministic_signal():
    with pytest.raises(ValueError, match="changed the deterministic signal"):
        demo.validate_risk_review({"signal": "sell"}, expected_signal="buy")
