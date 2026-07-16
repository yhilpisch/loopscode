"""Regression tests for Chapter 30's bounded policy adapter."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch30_bounded_adaptation import (  # noqa: E402
    AdjudicatedOutcome,
    AdaptationProposal,
    BoundedAdapter,
    MIN_OUTCOMES_FOR_TRIGGER,
    OutcomeCollector,
    SCORE_THRESHOLD_STEP,
    UpdateStatus,
)


def _outcome(index: int, correct: bool = False) -> AdjudicatedOutcome:
    return AdjudicatedOutcome(
        outcome_id=f"outcome-{index}",
        instrument="EUR_USD",
        score=0.75,
        stability_proxy=0.72,
        direction_correct=correct,
        source="held_out_replay",
        policy_version="v1",
    )


def _ready_adapter(correct: bool = False) -> BoundedAdapter:
    adapter = BoundedAdapter()
    for index in range(MIN_OUTCOMES_FOR_TRIGGER):
        adapter.collector.add(_outcome(index, correct=correct))
    return adapter


def test_collector_deduplicates_identical_evidence() -> None:
    collector = OutcomeCollector()
    item = _outcome(1)
    collector.add(item)
    collector.add(item)
    assert collector.count == 1


def test_collector_rejects_conflicting_identifier() -> None:
    collector = OutcomeCollector()
    collector.add(_outcome(1, correct=False))
    with pytest.raises(ValueError, match="reused"):
        collector.add(_outcome(1, correct=True))


def test_no_adaptation_without_minimum_fresh_batch() -> None:
    adapter = BoundedAdapter()
    for index in range(MIN_OUTCOMES_FOR_TRIGGER - 1):
        adapter.collector.add(_outcome(index))
    assert adapter.adapt(1) == []


def test_bad_held_out_batch_raises_threshold_by_one_step() -> None:
    adapter = _ready_adapter(correct=False)
    before = adapter.values["score_threshold"]
    records = adapter.adapt(1)
    after = adapter.values["score_threshold"]
    assert after == pytest.approx(before + SCORE_THRESHOLD_STEP)
    assert any(record.status is UpdateStatus.APPLIED for record in records)


def test_same_evidence_is_not_reapplied() -> None:
    adapter = _ready_adapter(correct=False)
    assert adapter.adapt(1)
    assert adapter.adapt(2) == []


def test_evaluator_consumes_updated_thresholds() -> None:
    adapter = _ready_adapter(correct=False)
    adapter.adapt(1)
    assert adapter.evaluator().score_threshold == adapter.values["score_threshold"]


def test_latest_cycle_rollback_restores_values() -> None:
    adapter = _ready_adapter(correct=False)
    before = adapter.values
    adapter.adapt(1)
    rolled = adapter.rollback_latest(1)
    assert rolled
    assert adapter.values == before


def test_nonlatest_rollback_is_rejected() -> None:
    adapter = _ready_adapter(correct=False)
    adapter.adapt(2)
    with pytest.raises(ValueError, match="latest"):
        adapter.rollback_latest(1)


def test_nonallowlisted_proposal_is_refused(monkeypatch) -> None:
    adapter = _ready_adapter(correct=False)
    evidence = tuple(item.outcome_id for item in adapter.collector.outcomes)
    proposal = AdaptationProposal(
        target="execution_endpoint",
        direction=1.0,
        reason="test",
        evidence_ids=evidence,
        evidence_sources=("held_out_replay",),
    )
    monkeypatch.setattr(adapter, "proposals", lambda: [proposal])
    records = adapter.adapt(1)
    assert records[0].status is UpdateStatus.REFUSED
