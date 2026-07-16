"""Tests for the Chapter 7 metric-driven prompt optimizer."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch07_prompt_optimizer_demo as demo  # noqa: E402


def make_evaluator(max_evaluations: int = 30) -> demo.RecordedEvaluator:
    """Return a fresh evaluator because budget state is mutable."""
    return demo.RecordedEvaluator(
        demo.RECORDED_RESULTS,
        max_evaluations=max_evaluations,
    )


def test_optimizer_rejects_top_candidate_and_promotes_next():
    result = demo.optimize_prompt(
        demo.BASELINE,
        demo.CANDIDATES,
        demo.CASES,
        make_evaluator(),
    )
    assert result.validation_ranking[:2] == (
        "research-v2-verbose",
        "research-v3-grounded",
    )
    assert result.attempts[0].promoted is False
    assert "protected slice 'short-input' regressed" in (
        result.attempts[0].reasons
    )
    assert result.attempts[1].promoted is True
    assert result.selected_version == "research-v3-grounded"


def test_development_hard_failure_removes_brittle_candidate():
    result = demo.optimize_prompt(
        demo.BASELINE,
        demo.CANDIDATES,
        demo.CASES,
        make_evaluator(),
    )
    assert "research-v4-brittle" not in result.validation_ranking


def test_promotion_requires_minimum_mean_gain():
    evaluator = make_evaluator()
    baseline = demo.score_candidate(
        demo.BASELINE, demo.CASES, demo.Split.REGRESSION, evaluator
    )
    candidate = demo.score_candidate(
        demo.CANDIDATES[1],
        demo.CASES,
        demo.Split.REGRESSION,
        evaluator,
    )
    reasons = demo.promotion_reasons(baseline, candidate, 0.30)
    assert any("mean gain" in reason for reason in reasons)


def test_missing_protected_slice_blocks_promotion():
    baseline = demo.CandidateScore(
        demo.BASELINE,
        demo.Split.REGRESSION,
        0.70,
        (),
        {"rare-input": 0.65},
    )
    candidate = demo.CandidateScore(
        demo.CANDIDATES[1],
        demo.Split.REGRESSION,
        0.80,
        (),
        {},
    )
    reasons = demo.promotion_reasons(baseline, candidate, 0.03)
    assert "protected slice 'rare-input' is missing" in reasons


def test_deterministic_failure_blocks_promotion():
    baseline = demo.CandidateScore(
        demo.BASELINE, demo.Split.REGRESSION, 0.70, (), {}
    )
    candidate = demo.CandidateScore(
        demo.CANDIDATES[0],
        demo.Split.REGRESSION,
        0.90,
        ("schema failed",),
        {},
    )
    reasons = demo.promotion_reasons(baseline, candidate, 0.03)
    assert "deterministic checks failed" in reasons


def test_evaluation_budget_is_enforced_before_extra_call():
    evaluator = make_evaluator(max_evaluations=1)
    case = demo.CASES[0]
    evaluator.evaluate(demo.CANDIDATES[0], case)
    with pytest.raises(
        demo.EvaluationBudgetExceeded,
        match="budget exhausted",
    ):
        evaluator.evaluate(demo.CANDIDATES[0], case)


def test_score_rejects_empty_split():
    cases = [demo.EvaluationCase("only-dev", demo.Split.DEVELOPMENT)]
    with pytest.raises(ValueError, match="no cases declared"):
        demo.score_candidate(
            demo.CANDIDATES[0],
            cases,
            demo.Split.VALIDATION,
            make_evaluator(),
        )
