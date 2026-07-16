"""The AI Engineering Stack.
Chapter 3 - Tools, Retrieval, State, and Control.

Regression tests for strict tool declarations and deterministic execution
guards in the workflow-building-block demonstration.

Run from the project root:

    python -m pytest code/chapters/test_ch03_workflow_blocks_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch03_workflow_blocks_demo import (  # noqa: E402
    WEATHER_TOOL,
    mini_workflow,
    retrieve_top_k,
    safe_execute,
)


class FakeResponses:
    """Return queued response-shaped objects from ``create`` calls."""

    def __init__(self, *output_texts: str):
        self.results = [
            SimpleNamespace(output_text=text) for text in output_texts
        ]
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


class FakeEmbeddings:
    """Return deterministic vectors without calling an embedding API."""

    def __init__(self):
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        vectors = []
        for text in kwargs["input"]:
            is_weather = "weather" in text.lower() or "averages" in text
            vectors.append([1.0, 0.0] if is_weather else [0.0, 1.0])
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=v) for v in vectors]
        )


class FakeClient:
    """Provide the Responses and embeddings surfaces used by Chapter 3."""

    def __init__(self, *output_texts: str):
        self.responses = FakeResponses(*output_texts)
        self.embeddings = FakeEmbeddings()


def test_weather_tool_uses_strict_argument_generation():
    assert WEATHER_TOOL["strict"] is True
    assert WEATHER_TOOL["parameters"]["additionalProperties"] is False


def test_safe_execute_rejects_unknown_tool():
    result = safe_execute("delete_files", {"city": "Paris"})
    assert result == {"error": "Unknown tool: delete_files"}


def test_safe_execute_rejects_invalid_city():
    result = safe_execute("get_weather", {"city": []})
    assert result == {"error": "Invalid or missing 'city' argument."}


def test_safe_execute_dispatches_valid_call():
    result = safe_execute("get_weather", {"city": " Paris "})
    assert result == {"temp_c": 18, "condition": "partly cloudy"}


def test_retrieve_top_k_ranks_fake_embeddings_offline():
    client = FakeClient()
    documents = ["Python reference", "Paris weather averages"]

    result = retrieve_top_k(client, "weather question", documents, k=1)

    assert result == ["Paris weather averages"]
    assert [call["input"] for call in client.embeddings.calls] == [
        documents,
        ["weather question"],
    ]


def test_mini_workflow_skips_retrieval_when_classifier_refuses_it():
    client = FakeClient('{"needs_search": false}', "offline answer")

    state = mini_workflow(client, "Explain a Python list.")

    assert state.step == "done"
    assert state.retrieved_context == ""
    assert state.model_output == "offline answer"
    assert len(client.embeddings.calls) == 0
    assert client.responses.calls[-1]["input"].startswith(
        "Answer this question"
    )


def test_mini_workflow_retrieves_context_when_classifier_requests_it():
    client = FakeClient('{"needs_search": true}', "grounded answer")

    state = mini_workflow(client, "What is the spring weather in Paris?")

    assert state.step == "done"
    assert "Paris averages" in state.retrieved_context
    assert state.model_output == "grounded answer"
    assert len(client.embeddings.calls) == 2
    assert client.responses.calls[-1]["input"].startswith("Context:")
