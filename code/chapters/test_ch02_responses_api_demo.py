"""The AI Engineering Stack.
Chapter 2 - Working with the OpenAI Responses API.

Regression tests for response validation, streaming completion, and the
bounded rate-limit policy in the Responses API demonstration.

Run from the project root:

    python -m pytest code/chapters/test_ch02_responses_api_demo.py -q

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

import httpx
import pytest
from openai import RateLimitError
from pydantic import ValidationError

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch02_responses_api_demo as demo  # noqa: E402


class FakeResponses:
    """Return or raise queued results from ``create`` calls."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeClient:
    """Provide the subset of the SDK client used by the demonstration."""

    def __init__(self, *results):
        self.responses = FakeResponses(*results)
        self.max_retries = None

    def with_options(self, *, max_retries):
        self.max_retries = max_retries
        return self


def response(*, status="completed", text="ok", reason=None):
    """Build a minimal response-shaped test object."""
    details = SimpleNamespace(reason=reason) if reason else None
    return SimpleNamespace(
        status=status,
        output_text=text,
        incomplete_details=details,
        usage=SimpleNamespace(total_tokens=3),
    )


def event(event_type, **attributes):
    """Build a minimal streaming event-shaped test object."""
    return SimpleNamespace(type=event_type, **attributes)


def rate_limit_error():
    """Build an SDK rate-limit exception with an HTTP response."""
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    http_response = httpx.Response(429, request=request)
    return RateLimitError(
        "rate limited",
        response=http_response,
        body={"error": {"message": "rate limited"}},
    )


def test_basic_call_rejects_incomplete_response():
    result = response(
        status="incomplete",
        text="part",
        reason="max_output_tokens",
    )
    client = FakeClient(result)
    with pytest.raises(RuntimeError, match="max_output_tokens"):
        demo.basic_call(client)


def test_structured_call_validates_domain_constraints():
    result = response(
        text=json.dumps({"category": "positive", "confidence": 1.2})
    )
    with pytest.raises(ValidationError):
        demo.structured_call(FakeClient(result), "Good delivery")


def test_stream_call_requires_completion_event():
    stream = [event("response.output_text.delta", delta="partial")]
    with pytest.raises(RuntimeError, match="without response.completed"):
        demo.stream_call(FakeClient(stream), "prompt")


def test_stream_call_rejects_incomplete_response():
    details = SimpleNamespace(reason="max_output_tokens")
    incomplete = SimpleNamespace(incomplete_details=details)
    stream = [event("response.incomplete", response=incomplete)]
    with pytest.raises(RuntimeError, match="max_output_tokens"):
        demo.stream_call(FakeClient(stream), "prompt")


def test_stream_call_returns_only_completed_text():
    stream = [
        event("response.output_text.delta", delta="hello "),
        event("response.output_text.delta", delta="world"),
        event("response.completed"),
    ]
    assert demo.stream_call(FakeClient(stream), "prompt") == "hello world"


def test_retry_wrapper_disables_sdk_retries(monkeypatch):
    client = FakeClient(rate_limit_error(), response(text="recovered"))
    delays = []
    monkeypatch.setattr(demo.random, "uniform", lambda low, high: high)
    monkeypatch.setattr(demo.time, "sleep", delays.append)

    result = demo.call_with_retry(client, "prompt")

    assert result == "recovered"
    assert client.max_retries == 0
    assert delays == [demo.INITIAL_BACKOFF]
    assert len(client.responses.calls) == 2


def test_retry_wrapper_does_not_retry_non_rate_limit_error():
    client = FakeClient(ValueError("invalid request"), response())
    with pytest.raises(ValueError, match="invalid request"):
        demo.call_with_retry(client, "prompt")
    assert len(client.responses.calls) == 1
