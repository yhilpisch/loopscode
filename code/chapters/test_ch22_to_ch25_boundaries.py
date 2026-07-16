"""The AI Engineering Stack.
Chapters 22-25 boundary regression tests.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys
from dataclasses import FrozenInstanceError

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch22_loops_say_no_demo as ch22  # noqa: E402
import ch23_failure_modes_demo as ch23  # noqa: E402
import ch24_bounded_adaptation_demo as ch24  # noqa: E402
import ch25_capstone_architecture as ch25  # noqa: E402


def test_ch22_retry_restores_nested_state(tmp_path):
    state = ch22.RollbackState(tmp_path / "state.json")
    state.set("nested", {"items": []})
    calls = 0

    def generator(item, working_state):
        nonlocal calls
        calls += 1
        if calls == 1:
            working_state.get("nested")["items"].append("partial")
            return ""
        return f"SUMMARY of {item.item_id}: {item.payload}"

    result = ch22.run_say_no_loop(
        [ch22.WorkItem("w1", "grounded payload")],
        ch22.SkepticalEvaluator(ch22.DeterministicGates(), max_retries=1),
        ch22.CircuitBreaker(threshold=3),
        state,
        generator,
        ch22.ProtectedComponents(),
        ch22.BudgetCaps(5, 5.0, 2),
    )
    assert result.passed == 1
    assert result.state_snapshot["nested"]["items"] == []
    assert result.rolled_back == 1


def test_ch22_cost_cap_is_checked_inside_retry_loop(tmp_path):
    state = ch22.RollbackState(tmp_path / "state.json")
    result = ch22.run_say_no_loop(
        [ch22.WorkItem("w1", "")],
        ch22.SkepticalEvaluator(ch22.DeterministicGates(), max_retries=5),
        ch22.CircuitBreaker(threshold=10),
        state,
        ch22.sketch_generator,
        ch22.ProtectedComponents(),
        ch22.BudgetCaps(1, 5.0, 2),
    )
    assert result.cost_units == 1
    assert result.stopped_by == ch22.StopReason.BUDGET_CAP.value


def test_ch23_nodding_passes_a_known_defect():
    result = ch23.run_loop(
        ch23.make_queue(1),
        ch23.NoddingEvaluator(),
        ch23.HealthyState(),
        ch23.ManualGenerator(),
        ch23.CircuitBreaker(5),
        ch23.BudgetCaps(10, 5.0, 2),
    )
    assert result.passed == 1
    assert any("verification skipped" in entry for entry in result.audit)
    assert "SUMMARY" not in result.state_snapshot["last_summary"]


def test_ch23_corruption_survives_without_rollback():
    state = ch23.StateCorruptionState()
    result = ch23.run_loop(
        ch23.make_queue(1),
        ch23.HealthyEvaluator(max_retries=0),
        state,
        ch23.StateCorruptingGenerator(state),
        ch23.CircuitBreaker(5),
        ch23.BudgetCaps(10, 5.0, 2),
        max_retries=0,
    )
    assert result.escalated == 1
    assert result.state_snapshot["partial_status"] == "generated_not_verified"


def test_ch24_mixed_feedback_keeps_provenance():
    targets = {
        "threshold": ch24.UpdateTarget("threshold", 0.5, 0.0, 1.0, 0.1)
    }
    adapter = ch24.BoundedAdapter(targets, [], [])
    records = adapter.adapt(
        [
            ch24.FeedbackEvent(
                ch24.FeedbackSource.USER_CORRECTION,
                "threshold",
                1.0,
                0.5,
                "user label",
                1,
            ),
            ch24.FeedbackEvent(
                ch24.FeedbackSource.EVALUATOR_VERDICT,
                "threshold",
                -1.0,
                0.25,
                "evaluator probe",
                1,
            ),
        ],
        1,
    )
    assert len(records) == 1
    assert records[0].feedback_source == "evaluator_verdict,user_correction"


def test_ch24_only_latest_cycle_can_roll_back():
    target = ch24.UpdateTarget("threshold", 0.5, 0.0, 1.0, 0.1)
    adapter = ch24.BoundedAdapter({"threshold": target}, [], [])
    for cycle in (1, 2):
        adapter.adapt(
            [
                ch24.FeedbackEvent(
                    ch24.FeedbackSource.OPERATIONAL_OUTCOME,
                    "threshold",
                    1.0,
                    1.0,
                    "held-out metric",
                    cycle,
                )
            ],
            cycle,
        )
    with pytest.raises(ValueError, match="most recent"):
        adapter.rollback_cycle(1)
    adapter.rollback_cycle(2)
    assert target.current == pytest.approx(0.6)


def test_ch25_boundary_rejects_live_configuration():
    with pytest.raises(ValueError):
        ch25.OandaBoundary("live")
    with pytest.raises(ValueError):
        ch25.OandaBoundary("practice", "https://api-fxtrade.oanda.com")


def test_ch25_one_scan_uses_one_cycle_and_never_submits():
    capstone = ch25.build_capstone()
    states = capstone.run_scan()
    assert {state.cycle for state in states} == {1}
    assert not hasattr(capstone.order_desk, "approve")
    assert not hasattr(capstone.order_desk, "submit")
    candidate = next(
        state.order_candidate
        for state in states
        if state.order_candidate is not None
    )
    with pytest.raises(FrozenInstanceError):
        candidate.units = 200
