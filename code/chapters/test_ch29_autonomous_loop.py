"""Regression tests for Chapter 29's bounded local analysis loop."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import AnalyticalSignal  # noqa: E402
from ch27_llm_workflow import ReviewState  # noqa: E402
from ch28_testing_program import Verdict  # noqa: E402
import ch29_autonomous_loop as autonomous_loop  # noqa: E402
from ch29_autonomous_loop import (  # noqa: E402
    AlertManager,
    CycleRecord,
    DashboardRefresh,
    LoopPhase,
    LoopRunner,
    LoopScheduler,
    OrderCandidateDesk,
    PersistentState,
    recover_from_crash,
)


def _signal(direction: str = "long") -> AnalyticalSignal:
    return AnalyticalSignal(
        instrument="EUR_USD",
        direction=direction,
        score=0.8,
        confidence=0.7,
        rationale="test",
    )


def _state(tmp_path) -> PersistentState:
    return PersistentState(str(tmp_path / "state.json"))


def test_scheduler_respects_bounds(tmp_path) -> None:
    state = _state(tmp_path)
    scheduler = LoopScheduler(max_cycles=2)
    assert scheduler.next_cycle() == 1
    assert scheduler.next_cycle() == 2
    assert scheduler.should_run(state) is False


def test_state_round_trip_uses_committed_cycle(tmp_path) -> None:
    state = _state(tmp_path)
    state.add_cycle(
        CycleRecord(1, "done", "2027-01-16T12:00:00Z", 2)
    )
    reloaded = _state(tmp_path)
    assert reloaded.last_cycle == 1
    assert reloaded.cycles[0].phase == LoopPhase.DONE.value


def test_candidate_creation_has_no_execution_method() -> None:
    desk = OrderCandidateDesk()
    candidate = desk.create(_signal(), 1.08, cycle=1)
    assert candidate is not None
    assert candidate.status == "pending_external_review"
    assert not hasattr(desk, "approve")
    assert not hasattr(desk, "submit")


def test_candidate_key_is_idempotent(tmp_path) -> None:
    state = _state(tmp_path)
    candidate = OrderCandidateDesk().create(_signal(), 1.08, cycle=1)
    assert candidate is not None
    assert state.add_candidate(candidate) is True
    assert state.add_candidate(candidate) is False
    assert len(state.candidates) == 1


def test_conflicting_candidate_key_is_rejected(tmp_path) -> None:
    state = _state(tmp_path)
    desk = OrderCandidateDesk()
    first = desk.create(_signal("long"), 1.08, cycle=1)
    second = desk.create(_signal("short"), 1.08, cycle=1)
    assert first is not None and second is not None
    state.add_candidate(first)
    with pytest.raises(ValueError, match="reused"):
        state.add_candidate(second)


def test_alerts_report_pending_candidate(tmp_path) -> None:
    state = _state(tmp_path)
    candidate = OrderCandidateDesk().create(_signal(), 1.08, cycle=1)
    assert candidate is not None
    state.add_candidate(candidate)
    alerts = AlertManager(state).check_cycle(
        1,
        {"EUR_USD": Verdict.PASS.value},
        False,
        ReviewState.DONE.name,
    )
    assert any(item["condition"] == "pending_external_review" for item in alerts)


def test_dashboard_reads_candidate_counts(tmp_path) -> None:
    state = _state(tmp_path)
    candidate = OrderCandidateDesk().create(_signal(), 1.08, cycle=1)
    assert candidate is not None
    state.add_candidate(candidate)
    payload = DashboardRefresh(state).render()
    assert payload["pending_candidates"] == 1
    assert payload["total_candidates"] == 1


def test_recovery_advances_after_done(tmp_path) -> None:
    path = str(tmp_path / "state.json")
    state = PersistentState(path)
    state.add_cycle(CycleRecord(3, "done", "2027-01-18T12:00:00Z", 2))
    plan = recover_from_crash(path)
    assert plan["resume_from"] == 4
    assert plan["mode"] == "next_cycle"


def test_recovery_replays_failed_cycle(tmp_path) -> None:
    path = str(tmp_path / "state.json")
    state = PersistentState(path)
    state.add_cycle(
        CycleRecord(
            2,
            "failed",
            "2027-01-17T12:00:00Z",
            2,
            error="simulated",
        )
    )
    plan = recover_from_crash(path)
    assert plan["resume_from"] == 2
    assert plan["mode"] == "whole_cycle_replay"


def test_runner_uses_last_completed_cycle(tmp_path, monkeypatch) -> None:
    state = _state(tmp_path)
    state.add_cycle(CycleRecord(4, "done", "2027-01-19T12:00:00Z", 2))
    monkeypatch.setattr(LoopRunner, "_reliability_stop", staticmethod(lambda: False))
    runner = LoopRunner(state=state, scheduler=LoopScheduler(max_cycles=1))
    summary = runner.run()
    assert summary["cycles"][0]["cycle"] == 5


def test_runner_reports_boundary_properties(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(LoopRunner, "_reliability_stop", staticmethod(lambda: False))
    runner = LoopRunner(
        state=_state(tmp_path), scheduler=LoopScheduler(max_cycles=1)
    )
    summary = runner.run()
    assert all(summary["boundary_checks"].values())


def test_main_isolates_demo_state_and_preserves_default_files(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    state = PersistentState()
    state.add_cycle(CycleRecord(7, "done", "2027-01-22T12:00:00Z", 2))
    candidate = OrderCandidateDesk().create(_signal(), 1.08, cycle=7)
    assert candidate is not None
    state.add_candidate(candidate)

    default_path = tmp_path / autonomous_loop.STATE_FILE
    temporary_path = tmp_path / f"{autonomous_loop.STATE_FILE}.tmp"
    default_bytes = default_path.read_bytes()
    temporary_bytes = b'{"interrupted": true}\n'
    temporary_path.write_bytes(temporary_bytes)

    demo_directories: list[str] = []
    real_temporary_directory = autonomous_loop.tempfile.TemporaryDirectory

    def tracked_temporary_directory(*args, **kwargs):
        directory = real_temporary_directory(*args, **kwargs)
        demo_directories.append(directory.name)
        return directory

    monkeypatch.setattr(
        autonomous_loop.tempfile,
        "TemporaryDirectory",
        tracked_temporary_directory,
    )
    monkeypatch.setattr(
        LoopRunner, "_reliability_stop", staticmethod(lambda: False)
    )

    autonomous_loop.main()

    output = capsys.readouterr().out
    assert "cycle=3 phase=done" in output
    assert default_path.read_bytes() == default_bytes
    assert temporary_path.read_bytes() == temporary_bytes
    assert len(demo_directories) == 1
    assert demo_directories[0] != str(tmp_path)
    assert not os.path.exists(demo_directories[0])
