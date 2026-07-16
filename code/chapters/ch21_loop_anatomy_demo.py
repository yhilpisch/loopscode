"""The AI Engineering Stack.
Chapter 21 - The Anatomy of an Autonomous Loop.

Implements a minimal autonomous loop that exercises every anatomical
component the chapter defines: discovery, handoff, verification,
persistence, scheduling, state and memory, explicit stop conditions,
human escalation, and the locality boundary. The sketch runs without
making API calls and prints the loop's cycle so the anatomy is
visible in the output.

Run from the project root:

    python code/chapters/ch21_loop_anatomy_demo.py

Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to route the loop
step through the Responses API. The sketch path is the default and is
what the chapter's narrative follows.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI  # noqa: F401

LIVE_MODEL = "gpt-5-nano"
client = OpenAI() if RUN_LIVE else None


# ------------------------------------------------------------------
# Locality: where the loop runs and what it can touch
# ------------------------------------------------------------------
class Locality(Enum):
    """The locality boundary the loop runs inside.

    LOCAL and REMOTE classify where the loop runs; they are audit
    metadata, not a sandbox. File scopes, network policy, and tool
    permissions still enforce what the loop may touch.
    """

    LOCAL = "local"
    REMOTE = "remote"


# ------------------------------------------------------------------
# Verification verdict: the four-way decision per iteration
# ------------------------------------------------------------------
class VerifyVerdict(Enum):
    """The verdict verification returns for one loop iteration."""

    PASS = "pass"
    RETRY = "retry"
    REJECT = "reject"
    ESCALATE = "escalate"


# ------------------------------------------------------------------
# Stop reasons: which safeguard ended the loop
# ------------------------------------------------------------------
class StopReason(Enum):
    """The reason the loop stopped, recorded for auditability."""

    NONE = "none"
    MAX_ITERATIONS = "max_iterations"
    MAX_FAILURES = "max_failures"
    WALL_CLOCK = "wall_clock"
    ESCALATION = "escalation"
    EMPTY_QUEUE = "empty_queue"


# ------------------------------------------------------------------
# Work item: what discovery finds and handoff transfers
# ------------------------------------------------------------------
@dataclass
class WorkItem:
    """A unit of work the loop processes in one iteration."""

    item_id: str
    payload: str


# ------------------------------------------------------------------
# Persistent state: the substrate that survives across iterations
# ------------------------------------------------------------------
class PersistentState:
    """A JSON-backed store that survives across loop iterations.

    Persistence is the anatomical component that keeps the loop's
    state intact across failures. Each update is staged in a temporary
    file and atomically replaces the prior JSON document.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._data: dict[str, Any] = json.loads(
                self.path.read_text(encoding="utf-8")
            )
        else:
            self._data = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.update({key: value})

    def update(self, values: dict[str, Any]) -> None:
        """Commit a group of state changes in one atomic file replace."""
        candidate = {**self._data, **values}
        self._flush(candidate)
        self._data = candidate

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)

    def _flush(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(self.path)


# ------------------------------------------------------------------
# Stop conditions: the hard-coded safety floor
# ------------------------------------------------------------------
@dataclass(frozen=True)
class StopConditions:
    """Hard-coded limits that end a loop safely.

    Stop conditions are first-class safeguards. They are deterministic
    and hard-coded, never model-driven. The loop checks every stop
    condition on every cycle and records which one fired.
    """

    max_iterations: int
    max_failures: int
    wall_clock_seconds: float
    max_escalations: int = 1

    def __post_init__(self) -> None:
        if min(
            self.max_iterations,
            self.max_failures,
            self.wall_clock_seconds,
            self.max_escalations,
        ) <= 0:
            raise ValueError("stop conditions must be positive")


# ------------------------------------------------------------------
# The loop step: one bounded harness pass
# ------------------------------------------------------------------
class StepRunner(Protocol):
    """The interface for one bounded harness pass inside the loop."""

    def __call__(self, item: WorkItem, state: PersistentState) -> str: ...


def sketch_step(item: WorkItem, state: PersistentState) -> str:
    """A deterministic sketch step that needs no API call.

    The step reads the work item and produces a candidate result. It
    does not persist the candidate before verification. The sketch simulates the
    kinds of output a model step might produce: empty output for an
    empty payload, very long output for an oversized payload, and a
    clean summary otherwise. This lets the verifier exercise the
    pass, retry, reject, and escalate paths without an API call.
    """
    if not item.payload:
        result = ""  # simulates an empty model response
    elif len(item.payload) > 200:
        result = item.payload  # simulates an overlong response
    else:
        result = f"processed {item.item_id}: {item.payload[:40]}"
    return result


def live_step(item: WorkItem, state: PersistentState) -> str:
    """A model-backed step routed through the Responses API.

    This path is off by default. It exists to show that the loop
    anatomy does not change when the step becomes model-driven; the
    discovery, handoff, verification, persistence, stop conditions,
    and escalation all stay exactly the same.
    """
    assert client is not None  # noqa: S101
    resp = client.responses.create(
        model=LIVE_MODEL,
        input=f"Summarize in one short sentence: {item.payload}",
    )
    if resp.status != "completed" or not resp.output_text:
        raise RuntimeError("model step did not complete")
    return resp.output_text.strip()


# ------------------------------------------------------------------
# Discovery: finding the work the loop should do next
# ------------------------------------------------------------------
class Discovery:
    """Finds the work the loop should do next.

    Discovery is the anatomical component that looks at the loop's
    input sources and decides what work exists for this iteration.
    A scheduled loop discovers work at each cadence firing; an
    event-driven loop discovers work when a trigger fires. Discovery
    is idempotent: it does not return work the loop has already
    processed, because it checks the persistent state first.
    """

    def __init__(self, queue: list[WorkItem]) -> None:
        self._queue = queue

    def find_next(self, state: PersistentState) -> WorkItem | None:
        processed_ids = set(state.get("processed_ids", []))
        for item in self._queue:
            if item.item_id not in processed_ids:
                return item
        return None


# ------------------------------------------------------------------
# Handoff: transferring work into and out of the loop
# ------------------------------------------------------------------
class Handoff:
    """Transfers work into and out of the loop.

    Handoff is the anatomical component that defines the boundary
    between the loop and the outside world. Inbound handoff brings a
    work item from discovery into the loop body. Outbound handoff
    delivers the verified result to the loop's output target. The
    handoff contract is explicit: the loop does not reach outside its
    declared targets, and the outside world does not push work into
    the loop except through the handoff interface.
    """

    def __init__(self, output_path: Path) -> None:
        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._output_path.exists():
            self._output_path.write_text("[]", encoding="utf-8")

    def deliver(self, item: WorkItem, result: str) -> None:
        """Deliver once per item id, using an atomic local file replace."""
        results = json.loads(
            self._output_path.read_text(encoding="utf-8")
        )
        if not isinstance(results, list):
            raise ValueError("handoff output must contain a JSON list")
        existing = [r for r in results if r.get("item_id") == item.item_id]
        if existing:
            if existing[0].get("result") != result:
                raise ValueError("item id reused with a different result")
            return
        results.append(
            {"item_id": item.item_id, "result": result}
        )
        temp = self._output_path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        temp.replace(self._output_path)


# ------------------------------------------------------------------
# Verification: confirming the loop's output before use
# ------------------------------------------------------------------
class Verifier:
    """Confirms the loop's output before the loop uses it.

    Verification is the anatomical component that checks the step's
    output against a deterministic contract before persistence
    commits it and before handoff delivers it. The verifier returns
    one of four verdicts: pass, retry, reject, or escalate. The
    verdict is hard-coded, not model-driven, for the same reason the
    harness gates are hard-coded: the decision about whether a loop
    iteration's output is safe to keep is too consequential to
    delegate to the component that produced it.
    """

    def __init__(self, max_retries: int = 2) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self._max_retries = max_retries

    @property
    def max_retries(self) -> int:
        return self._max_retries

    def verify(
        self, item: WorkItem, result: str, retries: int
    ) -> VerifyVerdict:
        if not result or not result.strip():
            return self._retry_or_escalate(retries)
        if len(result) > 200:
            return VerifyVerdict.REJECT
        return VerifyVerdict.PASS

    def _retry_or_escalate(self, retries: int) -> VerifyVerdict:
        if retries >= self._max_retries:
            return VerifyVerdict.ESCALATE
        return VerifyVerdict.RETRY


# ------------------------------------------------------------------
# The loop: tying the anatomy together
# ------------------------------------------------------------------
@dataclass
class LoopResult:
    """The outcome of one loop execution, with audit trail."""

    iterations: int
    failures: int
    escalations: int
    passed: int
    rejected: int
    stopped_by: str
    state_snapshot: dict[str, Any]
    audit: list[str] = field(default_factory=list)


def run_loop(
    discovery: Discovery,
    handoff: Handoff,
    verifier: Verifier,
    state: PersistentState,
    step: StepRunner,
    stops: StopConditions,
    locality: Locality = Locality.LOCAL,
) -> LoopResult:
    """Run a bounded autonomous loop with the full anatomy.

    The loop cycles through discovery, handoff, step, verification,
    and persistence on each iteration. Stop conditions and human
    escalation are checked on every cycle as first-class safeguards.
    The locality boundary is recorded in the result so the operator
    can audit where the loop ran and what it was allowed to touch.
    """
    iterations = 0
    failures = 0
    escalations = 0
    passed = 0
    rejected = 0
    started = time.monotonic()
    stopped_by = StopReason.NONE.value
    audit: list[str] = []
    state.set("locality", locality.value)

    while True:
        # --- Stop conditions: checked every cycle ---
        if iterations >= stops.max_iterations:
            stopped_by = StopReason.MAX_ITERATIONS.value
            audit.append("stop: max iterations reached")
            break
        if failures >= stops.max_failures:
            stopped_by = StopReason.MAX_FAILURES.value
            audit.append("stop: max failures reached")
            break
        elapsed = time.monotonic() - started
        if elapsed >= stops.wall_clock_seconds:
            stopped_by = StopReason.WALL_CLOCK.value
            audit.append("stop: wall-clock timeout")
            break
        if escalations >= stops.max_escalations:
            stopped_by = StopReason.ESCALATION.value
            audit.append("stop: escalation budget exhausted")
            break

        # --- Discovery: find the next work item ---
        item = discovery.find_next(state)
        if item is None:
            stopped_by = StopReason.EMPTY_QUEUE.value
            audit.append("stop: no more work to discover")
            break

        # --- Handoff (inbound): work enters the loop body ---
        audit.append(f"handoff in: {item.item_id}")

        # --- Loop step: one bounded harness pass ---
        retries = 0
        try:
            while retries <= verifier.max_retries:
                result = step(item, state)
                verdict = verifier.verify(item, result, retries)

                if verdict is VerifyVerdict.PASS:
                    # Deliver idempotently before marking the item handled.
                    handoff.deliver(item, result)
                    processed_ids = set(
                        state.get("processed_ids", [])
                    )
                    processed_ids.add(item.item_id)
                    state.update({
                        "processed_ids": sorted(processed_ids),
                        "last_step_result": result,
                    })
                    passed += 1
                    audit.append(
                        f"pass: {item.item_id} -> {result[:30]}"
                    )
                    break

                if verdict is VerifyVerdict.RETRY:
                    retries += 1
                    audit.append(
                        f"retry: {item.item_id} (attempt "
                        f"{retries})"
                    )
                    continue

                if verdict is VerifyVerdict.REJECT:
                    rejected += 1
                    processed_ids = set(
                        state.get("processed_ids", [])
                    )
                    processed_ids.add(item.item_id)
                    state.set(
                        "processed_ids", sorted(processed_ids)
                    )
                    audit.append(f"reject: {item.item_id}")
                    break

                if verdict is VerifyVerdict.ESCALATE:
                    escalations += 1
                    audit.append(
                        f"escalate: {item.item_id} -> human"
                    )
                    break

            iterations += 1

        except Exception as exc:  # noqa: BLE001
            failures += 1
            state.set("last_error", str(exc))
            audit.append(f"error: {item.item_id}: {exc}")
            iterations += 1

    return LoopResult(
        iterations=iterations,
        failures=failures,
        escalations=escalations,
        passed=passed,
        rejected=rejected,
        stopped_by=stopped_by,
        state_snapshot=state.snapshot(),
        audit=audit,
    )


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def main() -> None:
    """Run a sketch loop that exercises every anatomical component."""
    print("=" * 68)
    print("Chapter 21 - The Anatomy of an Autonomous Loop")
    print("=" * 68)

    # A small work queue for the sketch. The items exercise every
    # verification path: w1 through w3 pass, w5 triggers a reject
    # (overlong output), and w4 triggers an escalate (empty output
    # after retries are exhausted).
    queue = [
        WorkItem("w1", "Summarize the latest research on loops."),
        WorkItem("w2", "Review the diff for the auth module."),
        WorkItem("w3", "Interpret the score for a synthetic series."),
        WorkItem("w5", "x" * 300),  # triggers a reject path
        WorkItem("w4", ""),  # triggers a retry then escalate path
    ]

    state_path = Path("code/chapters/_ch21_state.json")
    output_path = Path("code/chapters/_ch21_output.json")
    state_path.unlink(missing_ok=True)
    output_path.unlink(missing_ok=True)

    state = PersistentState(state_path)
    state.update({
        "processed_ids": [],
        "locality": Locality.LOCAL.value,
    })

    discovery = Discovery(queue)
    handoff = Handoff(output_path)
    verifier = Verifier(max_retries=1)

    if RUN_LIVE:
        step: StepRunner = live_step  # type: ignore[assignment]
    else:
        step = sketch_step  # type: ignore[assignment]

    stops = StopConditions(
        max_iterations=10,
        max_failures=3,
        wall_clock_seconds=5.0,
        max_escalations=1,
    )

    result = run_loop(
        discovery, handoff, verifier, state,
        step, stops, locality=Locality.LOCAL,
    )

    print(f"\nLocality    : {Locality.LOCAL.value}")
    print(f"Iterations  : {result.iterations}")
    print(f"Passed      : {result.passed}")
    print(f"Rejected    : {result.rejected}")
    print(f"Failures    : {result.failures}")
    print(f"Escalations : {result.escalations}")
    print(f"Stopped by  : {result.stopped_by}")
    print(f"State       : {result.state_snapshot}")

    print("\nAudit trail:")
    for entry in result.audit:
        print(f"  - {entry}")

    # Cleanup sketch artifacts.
    state_path.unlink(missing_ok=True)
    output_path.unlink(missing_ok=True)
    print("\nDone.")


if __name__ == "__main__":
    main()
