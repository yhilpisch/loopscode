"""The AI Engineering Stack.
Chapter 29 - Turning the Application into an Autonomous Loop.

Runs the synthetic capstone analysis as a bounded local loop. Each
cycle executes the Chapter 26 analytical core, the Chapter 27 mock
review, and the Chapter 28 deterministic evaluator. Passing signals
may become local order candidates for later human review. This module
contains no OANDA request and no approval or order-submission method.

The JSON state store uses atomic replacement and idempotent candidate
keys. Recovery replays an interrupted cycle from its beginning; it
does not claim mid-stage continuation. Replaying cannot duplicate a
candidate already committed for the same cycle and instrument.

Run from the project root:

    python code/chapters/ch29_autonomous_loop.py

The companion pytest module lives at
``code/chapters/test_ch29_autonomous_loop.py``.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import (  # noqa: E402
    AnalyticalReport,
    AnalyticalSignal,
    SYMBOLS,
    run_analytical_core,
)
from ch27_llm_workflow import ReviewState, handoff_to_review  # noqa: E402
from ch28_testing_program import (  # noqa: E402
    CapstoneEvaluator,
    TestingProgram,
    Verdict,
)

CYCLE_CADENCE_SECONDS = 3600
MAX_CYCLES = 3
MAX_CONSECUTIVE_FAILURES = 3
STATE_FILE = "loop_state.json"

ALERT_SEVERITY_INFO = "info"
ALERT_SEVERITY_WARNING = "warning"
ALERT_SEVERITY_CRITICAL = "critical"


class LoopPhase(Enum):
    """Phases recorded for one whole-cycle execution."""

    SCHEDULED = "scheduled"
    ACQUIRING = "acquiring"
    REVIEWING = "reviewing"
    EVALUATING = "evaluating"
    CANDIDATE = "candidate"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class CycleRecord:
    """One committed cycle outcome."""

    cycle: int
    phase: str
    timestamp: str
    instruments: int
    verdicts: dict[str, str] = field(default_factory=dict)
    order_candidates_created: int = 0
    alerts_raised: list[dict[str, str]] = field(default_factory=list)
    review_final_state: str = "INIT"
    reliability_stop: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""
        return asdict(self)


@dataclass(frozen=True)
class OrderCandidateRecord:
    """A local analytical candidate with no execution authority."""

    candidate_id: str
    instrument: str
    direction: str
    score: float
    stability_proxy: float
    units: int
    reference_price: float
    stop_loss: float
    take_profit: float
    cycle: int
    status: str = "pending_external_review"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""
        return asdict(self)


class PersistentState:
    """Atomic JSON state for committed cycles and order candidates."""

    def __init__(self, path: str = STATE_FILE) -> None:
        self._path = path
        self._cycles: list[CycleRecord] = []
        self._candidates: list[OrderCandidateRecord] = []
        self._alerts: list[dict[str, str]] = []
        self._last_cycle = 0
        self._consecutive_failures = 0
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self._path):
            return
        with open(self._path, encoding="utf-8") as handle:
            data = json.load(handle)
        self._cycles = [CycleRecord(**item) for item in data.get("cycles", [])]
        self._candidates = [
            OrderCandidateRecord(**item) for item in data.get("candidates", [])
        ]
        self._alerts = list(data.get("alerts", []))
        self._last_cycle = int(data.get("last_cycle", 0))
        self._consecutive_failures = int(
            data.get("consecutive_failures", 0)
        )

    def save(self) -> None:
        """Atomically replace the state file with a complete snapshot."""
        data = {
            "schema_version": 2,
            "cycles": [item.to_dict() for item in self._cycles],
            "candidates": [item.to_dict() for item in self._candidates],
            "alerts": list(self._alerts),
            "last_cycle": self._last_cycle,
            "consecutive_failures": self._consecutive_failures,
        }
        directory = os.path.dirname(os.path.abspath(self._path))
        os.makedirs(directory, exist_ok=True)
        temporary = f"{self._path}.tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self._path)

    def add_cycle(self, record: CycleRecord) -> None:
        """Append a terminal cycle record and persist the snapshot."""
        if record.phase not in {
            LoopPhase.DONE.value,
            LoopPhase.FAILED.value,
            LoopPhase.STOPPED.value,
        }:
            raise ValueError("only terminal cycle records may be committed")
        self._cycles.append(record)
        if record.phase == LoopPhase.DONE.value:
            self._last_cycle = max(self._last_cycle, record.cycle)
            self._consecutive_failures = 0
        elif record.phase == LoopPhase.FAILED.value:
            self._consecutive_failures += 1
        self.save()

    def add_candidate(self, candidate: OrderCandidateRecord) -> bool:
        """Persist a candidate once; reject conflicting key reuse."""
        for existing in self._candidates:
            if existing.candidate_id != candidate.candidate_id:
                continue
            if existing == candidate:
                return False
            raise ValueError(
                f"candidate key reused with different payload: "
                f"{candidate.candidate_id}"
            )
        self._candidates.append(candidate)
        self.save()
        return True

    def add_alert(self, alert: dict[str, str]) -> None:
        """Append one alert and persist the snapshot."""
        self._alerts.append(dict(alert))
        self.save()

    @property
    def last_cycle(self) -> int:
        return self._last_cycle

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def circuit_breaker_tripped(self) -> bool:
        return self._consecutive_failures >= MAX_CONSECUTIVE_FAILURES

    @property
    def cycles(self) -> list[CycleRecord]:
        return list(self._cycles)

    @property
    def candidates(self) -> list[OrderCandidateRecord]:
        return list(self._candidates)

    @property
    def pending_candidates(self) -> list[OrderCandidateRecord]:
        return [
            item
            for item in self._candidates
            if item.status == "pending_external_review"
        ]

    @property
    def alerts(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._alerts]

    def cleanup(self) -> None:
        for path in (self._path, f"{self._path}.tmp"):
            if os.path.exists(path):
                os.remove(path)


class AlertManager:
    """Records local notifications; it has no control authority."""

    def __init__(self, state: PersistentState) -> None:
        self._state = state

    def check_cycle(
        self,
        cycle: int,
        verdicts: dict[str, str],
        reliability_stop: bool,
        review_state: str,
    ) -> list[dict[str, str]]:
        alerts: list[dict[str, str]] = []
        if reliability_stop:
            alerts.append(
                self._alert(
                    cycle,
                    ALERT_SEVERITY_CRITICAL,
                    "reliability_stop",
                    "Reliability program stopped the loop",
                )
            )
        if verdicts and all(
            value != Verdict.PASS.value for value in verdicts.values()
        ):
            alerts.append(
                self._alert(
                    cycle,
                    ALERT_SEVERITY_WARNING,
                    "no_passing_signals",
                    "No signals passed this cycle",
                )
            )
        if review_state != ReviewState.DONE.name:
            alerts.append(
                self._alert(
                    cycle,
                    ALERT_SEVERITY_WARNING,
                    "review_incomplete",
                    f"Review ended in {review_state}",
                )
            )
        if self._state.pending_candidates:
            alerts.append(
                self._alert(
                    cycle,
                    ALERT_SEVERITY_INFO,
                    "pending_external_review",
                    f"{len(self._state.pending_candidates)} candidate(s) pending",
                )
            )
        for alert in alerts:
            self._state.add_alert(alert)
        return alerts

    @staticmethod
    def _alert(
        cycle: int, severity: str, condition: str, message: str,
    ) -> dict[str, str]:
        return {
            "cycle": str(cycle),
            "severity": severity,
            "condition": condition,
            "message": message,
        }


class DashboardRefresh:
    """Build a read-only payload from committed local state."""

    def __init__(self, state: PersistentState) -> None:
        self._state = state

    def render(self) -> dict[str, Any]:
        cycles = self._state.cycles
        latest = cycles[-1].to_dict() if cycles else None
        return {
            "last_cycle": self._state.last_cycle,
            "total_cycle_records": len(cycles),
            "consecutive_failures": self._state.consecutive_failures,
            "circuit_breaker": self._state.circuit_breaker_tripped,
            "pending_candidates": len(self._state.pending_candidates),
            "total_candidates": len(self._state.candidates),
            "latest_cycle": latest,
        }


class OrderCandidateDesk:
    """Create local candidates; expose no approval or submission path."""

    def create(
        self,
        signal: AnalyticalSignal,
        reference_price: float,
        cycle: int,
        units: int = 100,
    ) -> OrderCandidateRecord | None:
        if reference_price <= 0 or units <= 0:
            raise ValueError("reference price and units must be positive")
        if signal.direction == "long":
            stop = round(reference_price * 0.995, 5)
            take = round(reference_price * 1.010, 5)
        elif signal.direction == "short":
            stop = round(reference_price * 1.005, 5)
            take = round(reference_price * 0.990, 5)
        else:
            return None
        return OrderCandidateRecord(
            candidate_id=f"cycle-{cycle}:{signal.instrument}",
            instrument=signal.instrument,
            direction=signal.direction,
            score=signal.score,
            stability_proxy=signal.confidence,
            units=units,
            reference_price=reference_price,
            stop_loss=stop,
            take_profit=take,
            cycle=cycle,
        )


class LoopScheduler:
    """Bounded local scheduler used by the executable demonstration."""

    def __init__(
        self,
        cadence_seconds: int = CYCLE_CADENCE_SECONDS,
        max_cycles: int = MAX_CYCLES,
        start_cycle: int = 0,
    ) -> None:
        if cadence_seconds <= 0 or max_cycles < 0 or start_cycle < 0:
            raise ValueError("invalid scheduler configuration")
        self._cadence = cadence_seconds
        self._max_cycles = max_cycles
        self._cycle = start_cycle
        self._stop_cycle = start_cycle + max_cycles

    @property
    def cycle(self) -> int:
        return self._cycle

    def sync(self, completed_cycle: int) -> None:
        """Start after the last durably completed cycle."""
        if self._cycle == 0 and completed_cycle > 0:
            self._cycle = completed_cycle
            self._stop_cycle = completed_cycle + self._max_cycles

    def should_run(self, state: PersistentState) -> bool:
        return self._cycle < self._stop_cycle and not state.circuit_breaker_tripped

    def next_cycle(self) -> int:
        self._cycle += 1
        return self._cycle

    def wait(self) -> None:
        """Return immediately in the offline demonstration."""


class LoopRunner:
    """Run tested analysis cycles and create only local candidates."""

    def __init__(
        self,
        scheduler: LoopScheduler | None = None,
        state: PersistentState | None = None,
        evaluator: CapstoneEvaluator | None = None,
        candidate_desk: OrderCandidateDesk | None = None,
    ) -> None:
        self.state = state or PersistentState()
        self.scheduler = scheduler or LoopScheduler(
            start_cycle=self.state.last_cycle
        )
        self.scheduler.sync(self.state.last_cycle)
        self.evaluator = evaluator or CapstoneEvaluator()
        self.candidate_desk = candidate_desk or OrderCandidateDesk()
        self.alerts = AlertManager(self.state)
        self.dashboard = DashboardRefresh(self.state)

    @staticmethod
    def _reliability_stop() -> bool:
        summary = TestingProgram().run()
        return not summary["all_pass"] or summary["budget"]["stop"]

    def _run_one_cycle(self, cycle: int) -> CycleRecord:
        record = CycleRecord(
            cycle=cycle,
            phase=LoopPhase.SCHEDULED.value,
            timestamp=f"2027-01-{15 + cycle:02d}T12:00:00Z",
            instruments=len(SYMBOLS),
        )
        try:
            record.phase = LoopPhase.ACQUIRING.value
            reports = run_analytical_core()
            record.phase = LoopPhase.REVIEWING.value
            workflow = handoff_to_review(reports, use_live=False)
            record.review_final_state = workflow.state.name
            record.phase = LoopPhase.EVALUATING.value
            record.verdicts = {
                report.instrument: self.evaluator.evaluate(report.signal).value
                for report in reports
            }
            record.phase = LoopPhase.CANDIDATE.value
            created = 0
            for report in reports:
                if record.verdicts[report.instrument] != Verdict.PASS.value:
                    continue
                candidate = self._candidate(report, cycle)
                if candidate is not None and self.state.add_candidate(candidate):
                    created += 1
            record.order_candidates_created = created
            record.alerts_raised = self.alerts.check_cycle(
                cycle,
                record.verdicts,
                reliability_stop=False,
                review_state=record.review_final_state,
            )
            record.phase = LoopPhase.DONE.value
        except Exception as exc:
            record.phase = LoopPhase.FAILED.value
            record.error = repr(exc)
        self.state.add_cycle(record)
        return record

    def _candidate(
        self, report: AnalyticalReport, cycle: int,
    ) -> OrderCandidateRecord | None:
        return self.candidate_desk.create(
            report.signal,
            reference_price=float(report.features["last_close"]),
            cycle=cycle,
        )

    def run(self) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        while self.scheduler.should_run(self.state):
            cycle = self.scheduler.next_cycle()
            if self._reliability_stop():
                alert = AlertManager._alert(
                    cycle,
                    ALERT_SEVERITY_CRITICAL,
                    "pre_cycle_reliability_stop",
                    "Reliability program stopped the cycle before analysis",
                )
                self.state.add_alert(alert)
                record = CycleRecord(
                    cycle=cycle,
                    phase=LoopPhase.STOPPED.value,
                    timestamp=f"2027-01-{15 + cycle:02d}T12:00:00Z",
                    instruments=len(SYMBOLS),
                    reliability_stop=True,
                    alerts_raised=[alert],
                )
                self.state.add_cycle(record)
                results.append(record.to_dict())
                break
            record = self._run_one_cycle(cycle)
            results.append(record.to_dict())
            self.scheduler.wait()
        return {
            "cycles": results,
            "dashboard": self.dashboard.render(),
            "boundary_checks": self._boundary_checks(),
        }

    def _boundary_checks(self) -> dict[str, bool]:
        """Report properties of this implementation, not proof of safety."""
        return {
            "no_submit_method": not hasattr(self.candidate_desk, "submit"),
            "no_approval_method": not hasattr(self.candidate_desk, "approve"),
            "all_candidates_pending": all(
                item.status == "pending_external_review"
                for item in self.state.candidates
            ),
        }


def recover_from_crash(state_path: str = STATE_FILE) -> dict[str, Any]:
    """Plan whole-cycle replay from the last committed state record."""
    if not os.path.exists(state_path):
        return {
            "recovered": False,
            "reason": "no state file found",
            "resume_from": 1,
            "mode": "cold_start",
        }
    state = PersistentState(state_path)
    if not state.cycles:
        return {
            "recovered": True,
            "reason": "state file contains no cycle records",
            "resume_from": 1,
            "mode": "cold_start",
        }
    last = state.cycles[-1]
    if last.phase == LoopPhase.DONE.value:
        return {
            "recovered": True,
            "reason": f"cycle {last.cycle} committed",
            "resume_from": last.cycle + 1,
            "mode": "next_cycle",
        }
    if last.phase == LoopPhase.FAILED.value:
        return {
            "recovered": True,
            "reason": f"cycle {last.cycle} failed; replay from beginning",
            "resume_from": last.cycle,
            "mode": "whole_cycle_replay",
            "error": last.error,
        }
    return {
        "recovered": False,
        "reason": "loop stopped; operator review required",
        "resume_from": last.cycle,
        "mode": "operator_review",
    }


def main() -> None:
    """Run three offline cycles with isolated temporary demo state."""
    with tempfile.TemporaryDirectory(prefix="ch29_demo_") as directory:
        state_path = os.path.join(directory, STATE_FILE)
        runner = LoopRunner(state=PersistentState(state_path))
        summary = runner.run()
        print("Chapter 29 - Bounded Local Analysis Loop")
        print("=" * 64)
        for cycle in summary["cycles"]:
            print(
                f"cycle={cycle['cycle']} phase={cycle['phase']} "
                f"candidates={cycle['order_candidates_created']}"
            )
        print(json.dumps(summary["dashboard"], indent=2, sort_keys=True))
        print("Boundary checks:")
        for name, result in summary["boundary_checks"].items():
            print(f"  {name}: {result}")
        print("Recovery plan:")
        print(json.dumps(recover_from_crash(state_path), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
