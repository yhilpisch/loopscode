"""Boundary tests for Chapter 27's interpretive review workflow."""

from __future__ import annotations

import copy
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import run_analytical_core  # noqa: E402
from ch27_llm_workflow import (  # noqa: E402
    LLMReviewWorkflow,
    LiveLLMClient,
    MockLLMClient,
    ReviewState,
    handoff_to_review,
)


def test_mock_workflow_reaches_done_with_validated_outputs() -> None:
    workflow = handoff_to_review(run_analytical_core(("EUR_USD",)))
    assert workflow.state is ReviewState.DONE
    assert workflow.record.interpretations[0].stability_reading
    assert workflow.record.rationales[0].recommendation != "act"


def test_handoff_does_not_mutate_caller_reports() -> None:
    reports = run_analytical_core(("EUR_USD",))
    before = copy.deepcopy(reports)
    handoff_to_review(reports)
    assert reports == before


def test_live_request_never_silently_falls_back(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="required"):
        handoff_to_review(run_analytical_core(("EUR_USD",)), use_live=True)


def test_workflow_instance_cannot_append_duplicate_second_run() -> None:
    reports = run_analytical_core(("EUR_USD",))
    workflow = LLMReviewWorkflow(MockLLMClient())
    workflow.run(reports)
    with pytest.raises(RuntimeError, match="only once"):
        workflow.run(reports)


def test_directional_agreement_is_zero_for_all_neutral() -> None:
    reports = run_analytical_core(("EUR_USD",))
    reports[0].signal.direction = "neutral"
    summary = MockLLMClient().coherence(reports)
    assert summary.majority_direction == "none"
    assert summary.agreement_ratio == 0.0


def test_live_client_exposes_every_workflow_stage() -> None:
    for name in ("interpret", "rationale", "anomaly", "coherence"):
        assert callable(getattr(LiveLLMClient, name))
