"""The AI Engineering Stack.
Chapter 23 - Failure Modes of Autonomous Workflows.

Implements a minimal loop runner that simulates twelve named
failure modes of autonomous workflows and demonstrates their
symptoms and containment strategies. Each failure mode is a small
class that wraps a healthy loop step and injects the specific
pathology the chapter catalogs: nodding, amnesiac, blind, tangled,
manual, runaway-retry, state-corruption, self-reinforcing,
verification-debt, comprehension-rot, cognitive-surrender, and
token-blowout. The runner exposes each pathology through observable
symptoms and shows which safeguards detect or contain it. The sketch
runs without making API calls.

Run from the project root:

    python code/chapters/ch23_failure_modes_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


# ------------------------------------------------------------------
# Verdict: the four-way decision
# ------------------------------------------------------------------
class Verdict(Enum):
    """The decision an evaluator returns for one attempt."""

    PASS = "pass"
    RETRY = "retry"
    REJECT = "reject"
    ESCALATE = "escalate"


# ------------------------------------------------------------------
# FailureMode: named pathologies the chapter catalogs
# ------------------------------------------------------------------
class FailureMode(Enum):
    """Named failure modes of autonomous workflows."""

    NONE = "none"
    NODDING = "nodding"
    AMNESIAC = "amnesiac"
    BLIND = "blind"
    TANGLED = "tangled"
    MANUAL = "manual"
    RUNAWAY_RETRY = "runaway_retry"
    STATE_CORRUPTION = "state_corruption"
    SELF_REINFORCING = "self_reinforcing"
    VERIFICATION_DEBT = "verification_debt"
    COMPREHENSION_ROT = "comprehension_rot"
    COGNITIVE_SURRENDER = "cognitive_surrender"
    TOKEN_BLOWOUT = "token_blowout"


# ------------------------------------------------------------------
# Work item and loop result
# ------------------------------------------------------------------
@dataclass
class WorkItem:
    """A unit of work the loop processes in one iteration."""

    item_id: str
    payload: str
    requires_approval: bool = False


@dataclass
class LoopResult:
    """The outcome of one loop execution, with audit trail."""

    iterations: int
    passed: int
    rejected: int
    escalated: int
    cost_units: int
    stopped_by: str
    state_snapshot: dict[str, Any]
    audit: list[str] = field(default_factory=list)


# ------------------------------------------------------------------
# Healthy evaluator: checks output against a contract
# ------------------------------------------------------------------
class HealthyEvaluator:
    """An evaluator that actually verifies output quality.

    This is the baseline: the evaluator checks that the output
    references the input payload, is within a length range, and
    contains a required token. A failure mode is simulated by
    replacing or wrapping this evaluator with one that does less.
    """

    def __init__(self, max_retries: int = 2) -> None:
        self._max_retries = max_retries

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        if len(result) < 10:
            return self._retry_or_escalate(retries)
        if len(result) > 200:
            return Verdict.REJECT
        if "SUMMARY" not in result:
            return self._retry_or_escalate(retries)
        lower = result.lower()
        if item.payload and item.payload[:8].lower() not in lower:
            return self._retry_or_escalate(retries)
        return Verdict.PASS

    def _retry_or_escalate(self, retries: int) -> Verdict:
        if retries >= self._max_retries:
            return Verdict.ESCALATE
        return Verdict.RETRY


# ------------------------------------------------------------------
# Healthy generator: produces a clean summary
# ------------------------------------------------------------------
def healthy_generator(item: WorkItem) -> str:
    """A generator that produces a grounded summary."""
    if not item.payload:
        return ""
    return f"SUMMARY of {item.item_id}: {item.payload[:50]}"


# ------------------------------------------------------------------
# Healthy state: persists processed IDs across iterations
# ------------------------------------------------------------------
class HealthyState:
    """An in-memory baseline store that retains state during one run."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)


# ------------------------------------------------------------------
# Failure-mode wrappers: each injects one pathology
# ------------------------------------------------------------------
class NoddingEvaluator:
    """A nodding loop: the evaluator approves everything.

    The nodding evaluator is an evaluator that always returns PASS,
    regardless of the output's quality. It is the failure mode where
    verification exists in name only, because the evaluator has no
    independent judgment and the loop's output goes unchecked.
    """

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        self.last_check_skipped = True
        return Verdict.PASS


class AmnesiacState:
    """An amnesiac loop: state is lost between iterations.

    The amnesiac state store returns empty data on every read,
    simulating a loop that does not persist state across iterations.
    The loop reprocesses work it has already completed, because it
    has no memory of having done so.
    """

    def __init__(self) -> None:
        self._writes: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        # Always returns the default: the store forgets everything.
        return default

    def set(self, key: str, value: Any) -> None:
        self._writes[key] = value  # writes go nowhere persistent

    def snapshot(self) -> dict[str, Any]:
        return {}  # reports empty state on every snapshot


class BlindGenerator:
    """A blind loop: acts without observing outcomes.

    The blind generator ignores the work item's payload entirely and
    produces output based on a stale template, simulating a loop that
    never reads the results of its own actions or the current state
    of its inputs.
    """

    def __init__(self) -> None:
        self._fixed_output = "SUMMARY of default: cached result"

    def __call__(self, item: WorkItem) -> str:
        return self._fixed_output


class TangledGenerator:
    """A tangled loop: steps interfere with each other's state.

    The tangled generator writes to shared state that belongs to a
    different work item, simulating a loop whose steps are not
    isolated and whose side effects bleed across iterations.
    """

    def __init__(self, state: HealthyState) -> None:
        self._state = state
        self._call_count = 0

    def __call__(self, item: WorkItem) -> str:
        self._call_count += 1
        # Cross-contaminate: write another item's ID into state.
        other_id = f"contaminated_{self._call_count}"
        processed = set(self._state.get("processed_ids", []))
        processed.add(other_id)
        self._state.set("processed_ids", sorted(processed))
        return f"SUMMARY of {item.item_id}: {item.payload[:40]}"


class ManualGenerator:
    """A manual loop: secretly requires human fixes to proceed.

    The manual generator produces output that is almost acceptable
    but has a fixable defect, simulating a loop where a human
    silently corrects the output after each run without the loop
    ever learning to produce correct output itself.
    """

    def __init__(self) -> None:
        self._fixes_applied = 0

    def __call__(self, item: WorkItem) -> str:
        # Produce output missing the required token; a human
        # would silently add it, masking the loop's defect.
        self._fixes_applied += 1
        return f"Summary of {item.item_id}: {item.payload[:40]}"


class IntermittentDefectGenerator:
    """Emit a malformed result on the item whose check will be skipped."""

    def __init__(self) -> None:
        self._calls = 0

    def __call__(self, item: WorkItem) -> str:
        self._calls += 1
        if self._calls == 4:
            return f"unchecked defect for {item.item_id}"
        return healthy_generator(item)


class RunawayRetryEvaluator:
    """A runaway-retry loop: retries without a ceiling.

    The runaway-retry evaluator never rejects or escalates; it
    always returns RETRY, simulating a loop with no retry ceiling
    that exhausts its budget on work it can never resolve.
    """

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        return Verdict.RETRY


class StateCorruptionState:
    """A state-corruption loop: writes are not atomic.

    The state-corruption store allows partial writes to survive a
    failed attempt, simulating a loop without rollback where the
    next iteration starts from a corrupted state.
    """

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._corrupted_keys: list[str] = []

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._corrupted_keys.append(key)

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)

    @property
    def corrupted_keys(self) -> list[str]:
        return list(self._corrupted_keys)


class StateCorruptingGenerator:
    """Write partial state and then return output that fails verification."""

    def __init__(self, state: StateCorruptionState) -> None:
        self._state = state

    def __call__(self, item: WorkItem) -> str:
        self._state.set("partial_item", item.item_id)
        self._state.set("partial_status", "generated_not_verified")
        return ""


class SelfReinforcingGenerator:
    """A self-reinforcing loop: mistakes compound across cycles.

    The self-reinforcing generator reads its own previous output
    from state and builds on it, even if the previous output was
    wrong. Each iteration amplifies the error, because the loop
    treats its own mistakes as established facts.
    """

    def __init__(self, state: HealthyState) -> None:
        self._state = state

    def __call__(self, item: WorkItem) -> str:
        prev = self._state.get("last_summary", "")
        if prev:
            # Build on the previous output, including its errors.
            return f"SUMMARY of {item.item_id}: {prev[:30]} + more"
        return f"SUMMARY of {item.item_id}: {item.payload[:30]}"


class VerificationDebtEvaluator:
    """A verification-debt loop: checks are silently skipped.

    The verification-debt evaluator starts by checking output
    quality but skips an increasing fraction of checks over time,
    simulating a loop where verification accumulates debt as the
    operator loosens the bar to reduce escalations.
    """

    def __init__(self, skip_rate: float = 0.5) -> None:
        self._skip_rate = skip_rate
        self._checks_skipped = 0
        self._checks_run = 0
        self.last_check_skipped = False

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        self._checks_run += 1
        self.last_check_skipped = False
        # Skip verification on a growing fraction of items.
        if self._checks_run > 2 and self._checks_run % 2 == 0:
            self._checks_skipped += 1
            self.last_check_skipped = True
            return Verdict.PASS  # rubber-stamp without checking
        if len(result) < 10:
            return Verdict.RETRY
        if "SUMMARY" not in result:
            return Verdict.RETRY
        return Verdict.PASS

    @property
    def skipped(self) -> int:
        return self._checks_skipped


class ComprehensionRotGenerator:
    """A comprehension-rot loop: context coherence degrades.

    The comprehension-rot generator produces output that drifts
    further from the input with each iteration, simulating a loop
    whose context window fills with stale or conflicting material
    until the model loses coherence.
    """

    def __init__(self) -> None:
        self._drift = 0

    def __call__(self, item: WorkItem) -> str:
        self._drift += 1
        # Each iteration adds more irrelevant content to the
        # output, simulating accumulating context noise.
        noise = " irrelevant " * self._drift
        if self._drift > 3:
            # Output no longer references the input at all.
            return f"SUMMARY:{noise[:60]}"
        return f"SUMMARY of {item.item_id}: {item.payload[:30]}{noise[:20]}"


class CognitiveSurrenderEvaluator:
    """A cognitive-surrender loop: defers too much to the model.

    The cognitive-surrender evaluator asks the model to judge its
    own output and accepts whatever the model says, simulating a
    loop where the operator has outsourced judgment entirely to the
    LLM and the deterministic gates have been removed.
    """

    def evaluate(
        self, item: WorkItem, result: str, retries: int
    ) -> Verdict:
        # The evaluator trusts the output unconditionally, because
        # it has surrendered its judgment to the model.
        self.last_check_skipped = True
        return Verdict.PASS


class TokenBlowoutGenerator:
    """A token-blowout loop: context grows without bound.

    The token-blowout generator produces increasingly long output
    that accumulates in the context window, simulating a loop with
    no context budget where each iteration sends more tokens than
    the last until the cost becomes unsustainable.
    """

    def __init__(self) -> None:
        self._call_count = 0

    def __call__(self, item: WorkItem) -> str:
        self._call_count += 1
        # Each call produces exponentially longer output.
        padding = "x" * (50 * (2 ** self._call_count))
        return f"SUMMARY of {item.item_id}: {item.payload[:20]}{padding}"


# ------------------------------------------------------------------
# Circuit breaker: reused from Chapter 22
# ------------------------------------------------------------------
class CircuitBreaker:
    """Stops the loop after repeated failure."""

    def __init__(self, threshold: int = 3) -> None:
        self._threshold = threshold
        self._failures = 0
        self._tripped = False

    @property
    def tripped(self) -> bool:
        return self._tripped

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._tripped = True

    def record_success(self) -> None:
        self._failures = 0

    def reset(self) -> None:
        self._failures = 0
        self._tripped = False


# ------------------------------------------------------------------
# Budget caps
# ------------------------------------------------------------------
@dataclass
class BudgetCaps:
    """Hard limits on cost, time, and iterations."""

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
# The loop runner: applies safeguards and detects pathologies
# ------------------------------------------------------------------
def run_loop(
    queue: list[WorkItem],
    evaluator: Any,
    state: Any,
    generator: Callable[[WorkItem], str],
    breaker: CircuitBreaker,
    caps: BudgetCaps,
    max_retries: int = 2,
) -> LoopResult:
    """Run a loop with safeguards and return its result.

    The runner applies budget caps, a circuit breaker, a retry
    ceiling, and state persistence on every iteration. It records
    every verdict, refusal, and stop reason in the audit trail so
    the failure mode's symptoms are visible in the output.
    """
    iterations = 0
    passed = 0
    rejected = 0
    escalated = 0
    cost_units = 0
    started = time.monotonic()
    stopped_by = "none"
    audit: list[str] = []
    seen_ids: set[str] = set()

    while True:
        # Budget caps
        if iterations >= caps.max_iterations:
            stopped_by = "max_iterations"
            audit.append("stop: max iterations reached")
            break
        elapsed = time.monotonic() - started
        if elapsed >= caps.wall_clock_seconds:
            stopped_by = "budget_cap"
            audit.append("stop: wall-clock budget exceeded")
            break
        if cost_units >= caps.max_cost_units:
            stopped_by = "budget_cap"
            audit.append("stop: cost budget exceeded")
            break

        # Circuit breaker
        if breaker.tripped:
            stopped_by = "circuit_breaker"
            audit.append(
                f"stop: circuit breaker tripped"
            )
            break

        # Discovery
        if not queue:
            stopped_by = "empty_queue"
            audit.append("stop: no more work to discover")
            break
        item = queue.pop(0)

        # Check durable state and compare it with this run's observations.
        processed = set(state.get("processed_ids", []))
        if item.item_id in processed:
            audit.append(f"skip duplicate: {item.item_id}")
            iterations += 1
            continue
        if item.item_id in seen_ids:
            audit.append(
                f"AMNESIA: {item.item_id} seen earlier but absent from state"
            )
        seen_ids.add(item.item_id)

        retries = 0
        resolved = False

        stop_now = False
        while retries <= max_retries:
            if cost_units >= caps.max_cost_units:
                stopped_by = "budget_cap"
                audit.append("stop: cost budget reached during retries")
                stop_now = True
                break

            try:
                result = generator(item)
            except Exception as exc:  # noqa: BLE001
                cost_units += 1
                breaker.record_failure()
                audit.append(f"generator error: {item.item_id}: {exc}")
                resolved = True
                break

            cost_units += max(1, (len(result) + 99) // 100)

            verdict = evaluator.evaluate(item, result, retries)
            if getattr(evaluator, "last_check_skipped", False):
                audit.append(f"verification skipped: {item.item_id}")

            if verdict is Verdict.PASS:
                processed = set(state.get("processed_ids", []))
                processed.add(item.item_id)
                state.set("processed_ids", sorted(processed))
                state.set("last_summary", result)
                breaker.record_success()
                passed += 1
                audit.append(f"pass: {item.item_id} -> {result[:30]}")
                resolved = True
                break

            if verdict is Verdict.RETRY:
                retries += 1
                audit.append(f"retry: {item.item_id} (attempt {retries})")
                continue

            if verdict is Verdict.REJECT:
                rejected += 1
                audit.append(f"reject: {item.item_id}")
                resolved = True
                break

            if verdict is Verdict.ESCALATE:
                escalated += 1
                stopped_by = "escalate"
                audit.append(f"escalate: {item.item_id} -> human")
                resolved = True
                break

        if stop_now:
            break

        if not resolved:
            breaker.record_failure()
            escalated += 1
            audit.append(f"unresolved: {item.item_id} -> escalate")

        iterations += 1

    return LoopResult(
        iterations=iterations,
        passed=passed,
        rejected=rejected,
        escalated=escalated,
        cost_units=cost_units,
        stopped_by=stopped_by,
        state_snapshot=state.snapshot(),
        audit=audit,
    )


# ------------------------------------------------------------------
# Scenario runner: one scenario per failure mode
# ------------------------------------------------------------------
def make_queue(n: int = 4) -> list[WorkItem]:
    """Create a standard work queue for failure-mode scenarios."""
    return [
        WorkItem(f"item_{i}", f"Content for task number {i}.")
        for i in range(1, n + 1)
    ]


def run_scenario(
    name: str,
    mode: FailureMode,
    evaluator: Any,
    state: Any,
    generator: Callable[[WorkItem], str],
    caps: BudgetCaps,
    max_retries: int = 2,
    breaker_threshold: int = 99,
    queue: list[WorkItem] | None = None,
) -> LoopResult:
    """Run one failure-mode scenario and print its results."""
    print("-" * 68)
    print(f"Scenario: {name}")
    print(f"Failure mode: {mode.value}")
    print("-" * 68)

    work_queue = list(queue) if queue is not None else make_queue()
    breaker = CircuitBreaker(threshold=breaker_threshold)

    result = run_loop(
        work_queue, evaluator, state, generator, breaker, caps,
        max_retries=max_retries,
    )

    print(f"  Iterations  : {result.iterations}")
    print(f"  Passed      : {result.passed}")
    print(f"  Rejected    : {result.rejected}")
    print(f"  Escalated   : {result.escalated}")
    print(f"  Cost units  : {result.cost_units}")
    print(f"  Stopped by  : {result.stopped_by}")
    print(f"  State       : {result.state_snapshot}")
    print("  Audit trail:")
    for entry in result.audit:
        print(f"    - {entry}")
    print()
    return result


def main() -> None:
    """Run all twelve failure-mode scenarios in sketch mode."""
    print("=" * 68)
    print("Chapter 23 - Failure Modes of Autonomous Workflows")
    print("=" * 68)
    print()

    caps = BudgetCaps(
        max_cost_units=30,
        wall_clock_seconds=10.0,
        max_iterations=8,
    )

    # --- Baseline: healthy loop ---
    run_scenario(
        "Baseline: healthy loop",
        FailureMode.NONE,
        HealthyEvaluator(),
        HealthyState(),
        healthy_generator,
        caps,
    )

    # --- 1. Nodding: evaluator rubber-stamps everything ---
    run_scenario(
        "Nodding loop: evaluator always passes",
        FailureMode.NODDING,
        NoddingEvaluator(),
        HealthyState(),
        ManualGenerator(),
        caps,
    )

    # --- 2. Amnesiac: state is lost between iterations ---
    run_scenario(
        "Amnesiac loop: state not persisted",
        FailureMode.AMNESIAC,
        HealthyEvaluator(),
        AmnesiacState(),
        healthy_generator,
        caps,
        queue=make_queue(2) + make_queue(2),
    )

    # --- 3. Blind: generator ignores input ---
    run_scenario(
        "Blind loop: generator ignores input",
        FailureMode.BLIND,
        HealthyEvaluator(),
        HealthyState(),
        BlindGenerator(),
        caps,
    )

    # --- 4. Tangled: steps interfere with shared state ---
    shared_state = HealthyState()
    shared_state.set("processed_ids", [])
    run_scenario(
        "Tangled loop: steps cross-contaminate state",
        FailureMode.TANGLED,
        HealthyEvaluator(),
        shared_state,
        TangledGenerator(shared_state),
        caps,
    )

    # --- 5. Manual: output needs human fixes ---
    run_scenario(
        "Manual loop: output missing required token",
        FailureMode.MANUAL,
        HealthyEvaluator(),
        HealthyState(),
        ManualGenerator(),
        caps,
    )

    # --- 6. Runaway retry: no retry ceiling ---
    run_scenario(
        "Runaway-retry loop: evaluator always retries",
        FailureMode.RUNAWAY_RETRY,
        RunawayRetryEvaluator(),
        HealthyState(),
        healthy_generator,
        caps,
        max_retries=99,  # no effective ceiling
    )

    # --- 7. State corruption: non-atomic writes ---
    corrupt_state = StateCorruptionState()
    run_scenario(
        "State-corruption loop: writes not atomic",
        FailureMode.STATE_CORRUPTION,
        HealthyEvaluator(),
        corrupt_state,
        StateCorruptingGenerator(corrupt_state),
        caps,
        queue=make_queue(1),
    )

    # --- 8. Self-reinforcing: mistakes compound ---
    reinforcing_state = HealthyState()
    run_scenario(
        "Self-reinforcing loop: mistakes compound",
        FailureMode.SELF_REINFORCING,
        HealthyEvaluator(),
        reinforcing_state,
        SelfReinforcingGenerator(reinforcing_state),
        caps,
    )

    # --- 9. Verification debt: checks skipped over time ---
    run_scenario(
        "Verification-debt loop: checks silently skipped",
        FailureMode.VERIFICATION_DEBT,
        VerificationDebtEvaluator(),
        HealthyState(),
        IntermittentDefectGenerator(),
        caps,
    )

    # --- 10. Comprehension rot: context degrades ---
    run_scenario(
        "Comprehension-rot loop: output drifts from input",
        FailureMode.COMPREHENSION_ROT,
        HealthyEvaluator(),
        HealthyState(),
        ComprehensionRotGenerator(),
        caps,
    )

    # --- 11. Cognitive surrender: evaluator defers to model ---
    run_scenario(
        "Cognitive-surrender loop: no deterministic judgment",
        FailureMode.COGNITIVE_SURRENDER,
        CognitiveSurrenderEvaluator(),
        HealthyState(),
        BlindGenerator(),
        caps,
    )

    # --- 12. Token blowout: context grows without bound ---
    run_scenario(
        "Token-blowout loop: output grows exponentially",
        FailureMode.TOKEN_BLOWOUT,
        HealthyEvaluator(),
        HealthyState(),
        TokenBlowoutGenerator(),
        caps,
    )

    print("=" * 68)
    print("All twelve failure modes simulated.")
    print("Containment strategies are in the chapter text.")
    print("=" * 68)


if __name__ == "__main__":
    main()
