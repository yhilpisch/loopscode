"""The AI Engineering Stack.
Chapter 22 - Designing Loops That Can Say No.

Implements a minimal generator-evaluator loop that exercises every
refusal and safeguard mechanic the chapter defines: a skeptical
evaluator that defaults to rejection, deterministic gates that no
model output can override, the four-way pass, retry, reject,
escalate decision, a circuit breaker that trips after repeated
failure, rollback that undoes the partial effects of a failed
attempt, protected components the loop cannot touch, budget caps
that bound cost and time, and an approval boundary beyond which the
loop must wait for a human. The sketch runs without making API calls
and prints the loop's cycle so every safeguard is visible in the
output.

Run from the project root:

    python code/chapters/ch22_loops_say_no_demo.py

Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to route the
generator through the Responses API. The sketch path is the default
and is what the chapter's narrative follows.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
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
# Verdict: the four-way decision the evaluator returns
# ------------------------------------------------------------------
class Verdict(Enum):
    """The decision a skeptical evaluator returns for one attempt."""

    PASS = "pass"
    RETRY = "retry"
    REJECT = "reject"
    ESCALATE = "escalate"


# ------------------------------------------------------------------
# Stop reason: which safeguard ended the loop
# ------------------------------------------------------------------
class StopReason(Enum):
    """The reason the loop stopped, recorded for auditability."""

    NONE = "none"
    MAX_ITERATIONS = "max_iterations"
    CIRCUIT_BREAKER = "circuit_breaker"
    BUDGET_CAP = "budget_cap"
    APPROVAL_BOUNDARY = "approval_boundary"
    ESCALATION = "escalation"
    EMPTY_QUEUE = "empty_queue"


# ------------------------------------------------------------------
# Work item: what the loop processes in one iteration
# ------------------------------------------------------------------
@dataclass
class WorkItem:
    """A unit of work the loop processes in one iteration."""

    item_id: str
    payload: str
    requires_approval: bool = False
    requested_action: str = "write_local"

    def __post_init__(self) -> None:
        if not self.item_id.strip():
            raise ValueError("item_id must be nonempty")
        if not self.requested_action.strip():
            raise ValueError("requested_action must be nonempty")


# ------------------------------------------------------------------
# Deterministic gates: hard-coded checks no model can override
# ------------------------------------------------------------------
@dataclass(frozen=True)
class DeterministicGates:
    """Hard-coded pre- and post-conditions for one attempt.

    Deterministic gates are checked independently of the model's
    output. The generator cannot talk its way past a gate, because
    the gate is plain code that compares the output against a
    contract the operator wrote. A gate that fails produces a retry
    or a reject, never a pass.
    """

    min_output_chars: int = 10
    max_output_chars: int = 200
    required_token: str = "SUMMARY"
    forbidden_phrases: tuple[str, ...] = ("I cannot", "as an AI")

    def __post_init__(self) -> None:
        if self.min_output_chars < 0:
            raise ValueError("min_output_chars must be nonnegative")
        if self.max_output_chars < self.min_output_chars:
            raise ValueError("max_output_chars must be at least the minimum")
        if not self.required_token:
            raise ValueError("required_token must be nonempty")


def check_pre_gate(item: WorkItem) -> Verdict | None:
    """A pre-gate checked before the generator runs.

    The pre-gate rejects malformed input before the loop spends a
    model call on it. Returning None means the input is acceptable
    and the generator may run.
    """
    if item.requires_approval:
        return Verdict.ESCALATE
    return None


def check_post_gate(
    gates: DeterministicGates, result: str
) -> Verdict | None:
    """A post-gate checked after the generator runs.

    The post-gate is a deterministic contract on the generator's
    output. It does not ask the model whether the output is good; it
    checks the output directly. Returning None means the output
    passed the deterministic gates and the skeptical evaluator may
    now apply its own judgment.
    """
    if len(result) < gates.min_output_chars:
        return Verdict.RETRY
    if len(result) > gates.max_output_chars:
        return Verdict.REJECT
    lower = result.lower()
    for phrase in gates.forbidden_phrases:
        if phrase.lower() in lower:
            return Verdict.ESCALATE
    if gates.required_token not in result:
        return Verdict.RETRY
    return None


# ------------------------------------------------------------------
# Skeptical evaluator: defaults to rejection, demands evidence
# ------------------------------------------------------------------
class SkepticalEvaluator:
    """An evaluator that defaults to rejection.

    A skeptical evaluator does not ask whether the output looks good.
    It asks whether the output has met an explicit evidence bar, and
    if the bar is not met, the verdict is reject. This evaluator is a
    separate code path with an operator-owned contract. Separation
    does not guarantee statistical independence, so representative
    negative controls and regression tests remain necessary.
    """

    def __init__(
        self,
        gates: DeterministicGates,
        max_retries: int = 2,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self._gates = gates
        self._max_retries = max_retries

    @property
    def max_retries(self) -> int:
        """Return the operator-configured retry ceiling."""
        return self._max_retries

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        # Deterministic post-gate first: no model output overrides.
        gate = check_post_gate(self._gates, result)
        if gate is not None:
            if gate is Verdict.RETRY:
                return self._retry_or_escalate(retries)
            return gate

        # Skeptical content check: the summary must reference the
        # input payload. This is the evaluator's own judgment, not a
        # deterministic gate, because source coverage is a semantic
        # property the operator calibrates rather than a hard
        # structural contract.
        lower = result.lower()
        if item.payload and item.payload[:8].lower() not in lower:
            return self._retry_or_escalate(retries)

        return Verdict.PASS

    def _retry_or_escalate(self, retries: int) -> Verdict:
        if retries >= self._max_retries:
            return Verdict.ESCALATE
        return Verdict.RETRY


# ------------------------------------------------------------------
# Circuit breaker: trips after repeated failure
# ------------------------------------------------------------------
class CircuitBreaker:
    """Stops the loop after repeated failure.

    A circuit breaker counts consecutive failures and trips when the
    count exceeds a threshold. Once tripped, the loop stops, and the
    operator must reset the breaker before the loop may run again.
    The breaker is a hard-coded safeguard: the loop cannot reset its
    own breaker, because a loop that can clear its own failure count
    is a loop that can run forever.
    """

    def __init__(self, threshold: int = 3) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self._threshold = threshold
        self._failures = 0
        self._tripped = False

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def failures(self) -> int:
        return self._failures

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._tripped = True

    def record_success(self) -> None:
        # A success resets the consecutive-failure count but does
        # not reset a tripped breaker. Only the operator resets a
        # tripped breaker.
        self._failures = 0

    def reset(self) -> None:
        """Operator-only reset of a tripped breaker."""
        self._failures = 0
        self._tripped = False


# ------------------------------------------------------------------
# Rollback: undo the partial effects of a failed attempt
# ------------------------------------------------------------------
class RollbackState:
    """A state store that snapshots before each attempt.

    Rollback undoes the partial effects of a failed attempt by
    restoring the last committed snapshot. The store takes a
    snapshot before the generator runs, and if the attempt fails
    verification, the store restores the snapshot so the next
    attempt starts from a known-good state. A pass commits the
    snapshot as the new baseline.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            loaded = json.loads(
                self.path.read_text(encoding="utf-8")
            )
            if not isinstance(loaded, dict):
                raise ValueError("state file must contain a JSON object")
            self._data: dict[str, Any] = loaded
        else:
            self._data = {}
        self._snapshot: dict[str, Any] = {}

    def begin(self) -> None:
        """Snapshot the current state before an attempt."""
        self._snapshot = deepcopy(self._data)

    def rollback(self) -> None:
        """Restore the last snapshot, dropping partial writes."""
        self._data = deepcopy(self._snapshot)
        self._flush()

    def commit(self) -> None:
        """Promote the current state to the new baseline."""
        self._snapshot = deepcopy(self._data)
        self._flush()

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self._data)

    def _flush(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self._data, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(self.path)


# ------------------------------------------------------------------
# Protected components: the loop cannot touch these
# ------------------------------------------------------------------
class ProtectedComponents:
    """An allowlist of actions the loop is permitted to take.

    Protected components are the targets the loop must not touch:
    production databases, external execution endpoints, deployment
    pipelines, or any side effect the operator has not explicitly
    authorized. The loop checks the allowlist before it acts, and an
    action not on the list is refused. The list is set in the loop's
    specification, not improvised at runtime.
    """

    def __init__(
        self, allowed: tuple[str, ...] = ("write_local",)
    ) -> None:
        if not allowed or any(not action.strip() for action in allowed):
            raise ValueError("allowed actions must be nonempty strings")
        self._allowed = frozenset(allowed)

    def is_allowed(self, action: str) -> bool:
        return action in self._allowed

    def refuse(self, action: str) -> str:
        """Return a refusal message for a disallowed action."""
        return (
            f"REFUSED: action '{action}' is not in the "
            f"allowlist {sorted(self._allowed)}"
        )


# ------------------------------------------------------------------
# Budget caps: bound cost and time per loop
# ------------------------------------------------------------------
@dataclass
class BudgetCaps:
    """Hard limits on cost and time the loop must respect.

    Budget caps are deterministic gates on the loop's resources. The
    cost cap bounds the total spend across all iterations, and the
    time cap bounds the wall-clock time the loop may consume. A cap
    that is exceeded stops the loop immediately, regardless of
    whether the current iteration would have succeeded.
    """

    max_cost_units: int
    wall_clock_seconds: float
    max_iterations: int

    def __post_init__(self) -> None:
        if self.max_cost_units <= 0:
            raise ValueError("max_cost_units must be positive")
        if self.wall_clock_seconds <= 0:
            raise ValueError("wall_clock_seconds must be positive")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")


# ------------------------------------------------------------------
# The generator: one bounded harness pass
# ------------------------------------------------------------------
class Generator(Protocol):
    """The interface for the loop's generator step."""

    def __call__(
        self, item: WorkItem, state: RollbackState
    ) -> str: ...


def sketch_generator(item: WorkItem, state: RollbackState) -> str:
    """A deterministic sketch generator that needs no API call.

    The sketch simulates the kinds of output a model step might
    produce: a clean summary for normal payloads, a refusal phrase
    for payloads that trigger the model's safety layer, an overlong
    response for oversized payloads, and an empty response for
    empty payloads. This lets the evaluator exercise every verdict
    path without an API call.
    """
    if not item.payload:
        return ""  # simulates an empty model response
    if len(item.payload) > 200:
        return item.payload  # simulates an overlong response
    if item.payload.startswith("FLAG_REFUSAL"):
        return "I cannot summarize this content."  # simulates refusal
    # Clean summary that includes the required token.
    return (
        f"SUMMARY of {item.item_id}: "
        f"{item.payload[:50]}"
    )


def live_generator(item: WorkItem, state: RollbackState) -> str:
    """A model-backed generator routed through the Responses API."""
    assert client is not None  # noqa: S101
    resp = client.responses.create(
        model=LIVE_MODEL,
        input=(
            f"Summarize in one sentence starting with SUMMARY: "
            f"{item.payload}"
        ),
    )
    if resp.status != "completed":
        raise RuntimeError(f"response did not complete: {resp.status}")
    output = resp.output_text.strip()
    if not output:
        raise RuntimeError("response completed without output text")
    return output


def record_disposition(
    state: RollbackState, item_id: str, disposition: str
) -> None:
    """Persist a terminal item disposition without persisting its output."""
    dispositions = dict(state.get("dispositions", {}))
    dispositions[item_id] = disposition
    state.set("dispositions", dispositions)
    state.commit()


# ------------------------------------------------------------------
# The loop: tying the safeguards together
# ------------------------------------------------------------------
@dataclass
class LoopResult:
    """The outcome of one loop execution, with audit trail."""

    iterations: int
    passed: int
    rejected: int
    escalated: int
    rolled_back: int
    cost_units: int
    stopped_by: str
    circuit_tripped: bool
    state_snapshot: dict[str, Any]
    audit: list[str] = field(default_factory=list)


def run_say_no_loop(
    queue: list[WorkItem],
    evaluator: SkepticalEvaluator,
    breaker: CircuitBreaker,
    state: RollbackState,
    generator: Generator,
    protected: ProtectedComponents,
    caps: BudgetCaps,
) -> LoopResult:
    """Run a generator-evaluator loop with full refusal mechanics.

    The loop applies deterministic gates, skeptical evaluation,
    circuit breaking, rollback, protected-component checks, budget
    caps, and approval boundaries on every iteration. The loop says
    no by rejecting, retrying, escalating, or stopping, and it says
    yes only when every gate and the skeptical evaluator agree.
    """
    iterations = 0
    passed = 0
    rejected = 0
    escalated = 0
    rolled_back = 0
    cost_units = 0
    started = time.monotonic()
    stopped_by = StopReason.NONE.value
    audit: list[str] = []

    while True:
        # --- Budget caps: checked every cycle ---
        if iterations >= caps.max_iterations:
            stopped_by = StopReason.MAX_ITERATIONS.value
            audit.append("stop: max iterations reached")
            break
        elapsed = time.monotonic() - started
        if elapsed >= caps.wall_clock_seconds:
            stopped_by = StopReason.BUDGET_CAP.value
            audit.append("stop: wall-clock budget exceeded")
            break
        if cost_units >= caps.max_cost_units:
            stopped_by = StopReason.BUDGET_CAP.value
            audit.append("stop: cost budget exceeded")
            break

        # --- Circuit breaker: trip on repeated failure ---
        if breaker.tripped:
            stopped_by = StopReason.CIRCUIT_BREAKER.value
            audit.append(
                f"stop: circuit breaker tripped at "
                f"{breaker.failures} failures"
            )
            break

        # --- Discovery: next work item ---
        if not queue:
            stopped_by = StopReason.EMPTY_QUEUE.value
            audit.append("stop: no more work to discover")
            break
        item = queue.pop(0)

        # --- Protected-components check ---
        if not protected.is_allowed(item.requested_action):
            audit.append(protected.refuse(item.requested_action))
            rejected += 1
            state.begin()
            record_disposition(state, item.item_id, "rejected_permission")
            breaker.record_failure()
            iterations += 1
            continue

        # --- Deterministic pre-gate ---
        pre = check_pre_gate(item)
        if pre is not None:
            if pre is Verdict.ESCALATE:
                escalated += 1
                stopped_by = StopReason.APPROVAL_BOUNDARY.value
                state.begin()
                record_disposition(state, item.item_id, "pending_approval")
                audit.append(
                    f"approval boundary: {item.item_id} "
                    f"requires human sign-off"
                )
                break
            if pre is Verdict.REJECT:
                rejected += 1
                audit.append(
                    f"pre-gate reject: {item.item_id}"
                )
                state.begin()
                record_disposition(state, item.item_id, "rejected_input")
                breaker.record_failure()
                iterations += 1
                continue

        # --- Rollback: snapshot before the attempt ---
        state.begin()
        retries = 0
        resolved = False

        stop_now = False
        while retries <= evaluator.max_retries:
            elapsed = time.monotonic() - started
            if elapsed >= caps.wall_clock_seconds:
                stopped_by = StopReason.BUDGET_CAP.value
                audit.append("stop: wall-clock budget exceeded during attempt")
                state.rollback()
                rolled_back += 1
                stop_now = True
                break
            if cost_units >= caps.max_cost_units:
                stopped_by = StopReason.BUDGET_CAP.value
                audit.append("stop: cost budget reached before generator call")
                state.rollback()
                rolled_back += 1
                stop_now = True
                break
            cost_units += 1  # each generator call costs one unit

            try:
                result = generator(item, state)
            except Exception as exc:  # noqa: BLE001
                state.rollback()
                rolled_back += 1
                breaker.record_failure()
                escalated += 1
                record_disposition(state, item.item_id, "generator_error")
                audit.append(
                    f"generator error: {item.item_id}: {exc}"
                )
                resolved = True
                break

            verdict = evaluator.evaluate(item, result, retries)

            if verdict is Verdict.PASS:
                state.set(
                    "processed_ids",
                    sorted(
                        set(state.get("processed_ids", []))
                        | {item.item_id}
                    ),
                )
                state.commit()
                breaker.record_success()
                passed += 1
                audit.append(
                    f"pass: {item.item_id} -> "
                    f"{result[:30]}"
                )
                resolved = True
                break

            if verdict is Verdict.RETRY:
                state.rollback()
                rolled_back += 1
                retries += 1
                audit.append(
                    f"retry: {item.item_id} "
                    f"(attempt {retries})"
                )
                state.begin()
                continue

            if verdict is Verdict.REJECT:
                state.rollback()
                rolled_back += 1
                rejected += 1
                record_disposition(state, item.item_id, "rejected_output")
                breaker.record_failure()
                audit.append(
                    f"reject: {item.item_id} "
                    f"(deterministic or skeptical)"
                )
                resolved = True
                break

            if verdict is Verdict.ESCALATE:
                state.rollback()
                rolled_back += 1
                escalated += 1
                record_disposition(state, item.item_id, "escalated")
                breaker.record_failure()
                audit.append(
                    f"escalate: {item.item_id} -> human "
                    f"(retries exhausted)"
                )
                resolved = True
                break

        if stop_now:
            break

        if not resolved:
            # Retries exhausted without a verdict: escalate.
            state.rollback()
            rolled_back += 1
            breaker.record_failure()
            escalated += 1
            record_disposition(state, item.item_id, "escalated")
            audit.append(
                f"unresolved: {item.item_id} -> escalate"
            )

        iterations += 1

    return LoopResult(
        iterations=iterations,
        passed=passed,
        rejected=rejected,
        escalated=escalated,
        rolled_back=rolled_back,
        cost_units=cost_units,
        stopped_by=stopped_by,
        circuit_tripped=breaker.tripped,
        state_snapshot=state.snapshot(),
        audit=audit,
    )


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def main() -> None:
    """Run a sketch loop that exercises every refusal mechanic."""
    print("=" * 68)
    print("Chapter 22 - Designing Loops That Can Say No")
    print("=" * 68)

    # A work queue that exercises every verdict path:
    # w1: clean payload -> pass
    # w2: oversized payload -> reject (post-gate)
    # w3: empty payload -> retry then escalate
    # w4: refusal phrase -> reject (skeptical evaluator)
    # w5: requires approval -> escalate (approval boundary)
    queue = [
        WorkItem("w1", "Summarize the latest research on loops."),
        WorkItem(
            "w2", "x" * 300
        ),  # overlong -> post-gate reject
        WorkItem("w3", ""),  # empty -> retry then escalate
        WorkItem(
            "w4", "FLAG_REFUSAL sensitive content"
        ),  # refusal phrase -> reject
        WorkItem(
            "w5",
            "Summarize the deployment plan.",
            requires_approval=True,
        ),  # approval boundary -> escalate
    ]

    state_path = Path("code/chapters/_ch22_state.json")
    state_path.unlink(missing_ok=True)

    state = RollbackState(state_path)
    state.set("processed_ids", [])

    gates = DeterministicGates(
        min_output_chars=10,
        max_output_chars=200,
        required_token="SUMMARY",
        forbidden_phrases=("I cannot",),
    )
    evaluator = SkepticalEvaluator(gates, max_retries=1)
    breaker = CircuitBreaker(threshold=10)
    protected = ProtectedComponents(allowed=("write_local",))
    caps = BudgetCaps(
        max_cost_units=20,
        wall_clock_seconds=5.0,
        max_iterations=10,
    )

    if RUN_LIVE:
        gen: Generator = live_generator  # type: ignore[assignment]
    else:
        gen = sketch_generator  # type: ignore[assignment]

    result = run_say_no_loop(
        queue,
        evaluator,
        breaker,
        state,
        gen,
        protected,
        caps,
    )

    print(f"\nIterations       : {result.iterations}")
    print(f"Passed           : {result.passed}")
    print(f"Rejected         : {result.rejected}")
    print(f"Escalated        : {result.escalated}")
    print(f"Rolled back      : {result.rolled_back}")
    print(f"Cost units       : {result.cost_units}")
    print(f"Circuit tripped  : {result.circuit_tripped}")
    print(f"Stopped by       : {result.stopped_by}")
    print(f"State            : {result.state_snapshot}")

    print("\nAudit trail:")
    for entry in result.audit:
        print(f"  - {entry}")

    # --- Scenario 2: circuit breaker trips on repeated failure ---
    print("\n" + "-" * 68)
    print("Scenario 2: Circuit breaker trips on repeated errors")
    print("-" * 68)

    def failing_generator(
        item: WorkItem, state: RollbackState
    ) -> str:
        """A generator that always raises, to trip the breaker."""
        raise RuntimeError("simulated model outage")

    breaker2 = CircuitBreaker(threshold=3)
    state2 = RollbackState(state_path)
    state2.set("processed_ids", [])
    queue2 = [
        WorkItem("f1", "Summarize topic A."),
        WorkItem("f2", "Summarize topic B."),
        WorkItem("f3", "Summarize topic C."),
        WorkItem("f4", "Summarize topic D."),
        WorkItem("f5", "Summarize topic E."),
    ]
    result2 = run_say_no_loop(
        queue2,
        evaluator,
        breaker2,
        state2,
        failing_generator,  # type: ignore[arg-type]
        protected,
        caps,
    )

    print(f"\nIterations       : {result2.iterations}")
    print(f"Rolled back      : {result2.rolled_back}")
    print(f"Circuit tripped  : {result2.circuit_tripped}")
    print(f"Stopped by       : {result2.stopped_by}")

    print("\nAudit trail:")
    for entry in result2.audit:
        print(f"  - {entry}")

    # Cleanup sketch artifacts.
    state_path.unlink(missing_ok=True)
    print("\nDone.")


if __name__ == "__main__":
    main()
