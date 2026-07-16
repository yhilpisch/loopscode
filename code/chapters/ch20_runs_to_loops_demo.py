"""The AI Engineering Stack.
Chapter 20 - From Runs to Loops.

Demonstrates the loop-entry decision criteria and a minimal autonomous
loop skeleton that the chapter develops. The script distinguishes a
single run, repeated runs, and a true autonomous loop; encodes the
loop-entry gate as a set of deterministic criteria over a problem
specification; and runs a sketch loop that shows scheduling, triggers,
persistent state, a recurring objective, stop conditions, and a
blast-radius scope. The sketch runs without making API calls.

Run from the project root:

    python code/chapters/ch20_runs_to_loops_demo.py

Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to route the loop's
model step through the Responses API. The sketch path is the default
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
# Loop kinds: the four shapes the chapter distinguishes
# ------------------------------------------------------------------
class LoopKind(Enum):
    """The four loop types the chapter defines."""

    ITERATIVE = "iterative"  # refine a result over fixed cycles
    SCHEDULED = "scheduled"  # run on a fixed cadence
    EVENT_DRIVEN = "event-driven"  # run in response to an event
    CONTINUOUS = "continuous"  # run without a fixed end


# ------------------------------------------------------------------
# Blast radius: the scope of impact a loop can have
# ------------------------------------------------------------------
@dataclass(frozen=True)
class BlastRadius:
    """The set of targets a loop may affect when it misbehaves.

    Blast radius is a primary safety input to the loop-entry decision.
    A loop whose blast radius is one local report is easier to contain
    than one that publishes externally or holds broad write access.
    """

    targets: tuple[str, ...]
    reversible: bool
    side_effects: tuple[str, ...] = ()


# ------------------------------------------------------------------
# Problem specification: the input to the loop-entry gate
# ------------------------------------------------------------------
@dataclass(frozen=True)
class ProblemSpec:
    """A description of the problem the operator is considering."""

    name: str
    recurring_objective: str | None
    needs_persistent_state: bool
    needs_autonomous_activation: bool
    activation_kind: LoopKind
    blast_radius: BlastRadius
    blast_radius_acceptable: bool
    max_iterations: int

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.recurring_objective is not None:
            if not self.recurring_objective.strip():
                raise ValueError("recurring_objective cannot be blank")


# ------------------------------------------------------------------
# Loop-entry verdict
# ------------------------------------------------------------------
class EntryDecision(Enum):
    """The loop-entry gate's verdict for one problem specification."""

    SINGLE_RUN = "single-run"
    REPEATED_RUNS = "repeated-runs"
    AUTONOMOUS_LOOP = "autonomous-loop"
    REJECTED = "rejected"


@dataclass(frozen=True)
class LoopEntryVerdict:
    """The gate's decision plus the reasons that produced it."""

    decision: EntryDecision
    reasons: tuple[str, ...]

    @property
    def is_loop(self) -> bool:
        return self.decision is EntryDecision.AUTONOMOUS_LOOP


def loop_entry_gate(spec: ProblemSpec) -> LoopEntryVerdict:
    """Apply the loop-entry decision criteria to a problem spec.

    The criteria are deterministic and ordered. A problem needs a true
    autonomous loop only when it has a recurring objective, requires
    persistent state across runs, needs autonomous activation, and
    carries a blast radius the operator has accepted. Missing any of
    the first three downgrades the verdict to repeated runs or a
    single run; an unaccepted blast radius rejects the loop outright.
    """
    reasons: list[str] = []

    if not spec.blast_radius_acceptable:
        reasons.append(
            f"blast radius {spec.blast_radius.targets} is not accepted"
        )
        return LoopEntryVerdict(EntryDecision.REJECTED, tuple(reasons))

    has_objective = spec.recurring_objective is not None
    has_state = spec.needs_persistent_state
    has_activation = spec.needs_autonomous_activation

    if not has_objective and not has_state and not has_activation:
        reasons.append("no recurring objective, state, or activation")
        return LoopEntryVerdict(EntryDecision.SINGLE_RUN, tuple(reasons))

    if has_objective and not has_state and not has_activation:
        reasons.append("objective repeats but runs stay independent")
        return LoopEntryVerdict(EntryDecision.REPEATED_RUNS, tuple(reasons))

    if not has_objective:
        reasons.append("no recurring objective to bind runs together")
        return LoopEntryVerdict(EntryDecision.REPEATED_RUNS, tuple(reasons))

    if not has_state:
        reasons.append("no persistent state to carry across runs")
        return LoopEntryVerdict(EntryDecision.REPEATED_RUNS, tuple(reasons))

    if not has_activation:
        reasons.append("no autonomous activation mechanism")
        return LoopEntryVerdict(EntryDecision.REPEATED_RUNS, tuple(reasons))

    reasons.append("recurring objective, persistent state, activation")
    return LoopEntryVerdict(EntryDecision.AUTONOMOUS_LOOP, tuple(reasons))


# ------------------------------------------------------------------
# Persistent state: the substrate that lets a loop progress
# ------------------------------------------------------------------
class PersistentState:
    """A small JSON-backed store that survives across loop iterations.

    The store is the substrate that turns repeated runs into a loop.
    Without it, every run starts from scratch and the loop cannot
    progress. The store is scoped to the loop's working directory so
    the blast radius stays inside the declared targets.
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
        self._data[key] = value
        self._flush()

    def snapshot(self) -> dict[str, Any]:
        return dict(self._data)

    def _flush(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self._data, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temp.replace(self.path)


# ------------------------------------------------------------------
# Stop conditions: when a loop ends safely
# ------------------------------------------------------------------
@dataclass(frozen=True)
class StopConditions:
    """Hard-coded limits that end a loop safely.

    Stop conditions are the loop's safety floor. They are deterministic
    and hard-coded, never model-driven. The reliability budget from
    Chapter 19 is one such condition: a red budget stops the loop.
    """

    max_iterations: int
    max_failures: int
    wall_clock_seconds: float

    def __post_init__(self) -> None:
        if min(
            self.max_iterations,
            self.max_failures,
            self.wall_clock_seconds,
        ) <= 0:
            raise ValueError("stop conditions must be positive")


# ------------------------------------------------------------------
# The loop step: one bounded harness pass inside the loop
# ------------------------------------------------------------------
class StepRunner(Protocol):
    """The interface for one bounded harness pass inside a loop."""

    def __call__(self, state: PersistentState) -> str: ...


def sketch_step(state: PersistentState) -> str:
    """A deterministic sketch step that needs no API call.

    The step reads prior state, advances a counter, writes the new
    state, and returns a short status string. In live mode the step
    would call the model inside the harness from Chapter 15; the
    sketch keeps the loop skeleton visible without that dependency.
    """
    count = int(state.get("iterations", 0))
    count += 1
    state.set("iterations", count)
    state.set("last_status", f"sketch iteration {count}")
    return f"ok({count})"


def live_step(state: PersistentState) -> str:
    """A model-backed step routed through the Responses API.

    This path is off by default. It exists to show that the loop
    skeleton does not change when the step becomes model-driven; the
    harness, the persistent state, and the stop conditions stay
    exactly the same.
    """
    assert client is not None  # noqa: S101
    resp = client.responses.create(
        model=LIVE_MODEL,
        input="Reply with the single word ok.",
    )
    if resp.status != "completed" or not resp.output_text:
        raise RuntimeError("model step did not complete")
    text = resp.output_text.strip()
    count = int(state.get("iterations", 0)) + 1
    state.set("iterations", count)
    state.set("last_status", f"live iteration {count}: {text}")
    return text


# ------------------------------------------------------------------
# The autonomous loop: tying runs together
# ------------------------------------------------------------------
@dataclass
class LoopResult:
    """The outcome of one loop execution."""

    iterations: int
    failures: int
    final_status: str
    stopped_by: str
    state_snapshot: dict[str, Any]


def run_loop(
    spec: ProblemSpec,
    state: PersistentState,
    step: StepRunner,
    stops: StopConditions,
    sleep_for: float = 0.0,
) -> LoopResult:
    """Run a bounded autonomous loop to completion or a stop condition.

    The loop ties repeated runs together with persistent state and a
    recurring objective. Each iteration is one bounded harness pass.
    The loop stops when it hits a stop condition, and the stop
    condition is recorded so the operator can see why the loop ended.
    """
    failures = 0
    iterations = 0
    status = ""
    started = time.monotonic()
    stopped_by = "none"
    entry = loop_entry_gate(spec)
    if entry.decision is not EntryDecision.AUTONOMOUS_LOOP:
        raise ValueError(
            "problem is not approved for a loop: "
            f"{entry.decision.value}"
        )
    iteration_limit = min(stops.max_iterations, spec.max_iterations)

    while True:
        if iterations >= iteration_limit:
            stopped_by = "max_iterations"
            break
        if failures >= stops.max_failures:
            stopped_by = "max_failures"
            break
        elapsed = time.monotonic() - started
        if elapsed >= stops.wall_clock_seconds:
            stopped_by = "wall_clock"
            break

        try:
            status = step(state)
            iterations += 1
        except Exception as exc:  # noqa: BLE001
            failures += 1
            state.set("last_error", str(exc))
            status = f"failed({failures})"

        if sleep_for > 0:
            time.sleep(sleep_for)

    return LoopResult(
        iterations=iterations,
        failures=failures,
        final_status=status,
        stopped_by=stopped_by,
        state_snapshot=state.snapshot(),
    )


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def _demo_specs() -> list[ProblemSpec]:
    """Three problem specs that exercise the loop-entry gate."""
    return [
        ProblemSpec(
            name="one-off summary",
            recurring_objective=None,
            needs_persistent_state=False,
            needs_autonomous_activation=False,
            activation_kind=LoopKind.ITERATIVE,
            blast_radius=BlastRadius(
                targets=("local/summary.json",),
                reversible=True,
            ),
            blast_radius_acceptable=True,
            max_iterations=1,
        ),
        ProblemSpec(
            name="nightly digest",
            recurring_objective="produce a digest every night",
            needs_persistent_state=False,
            needs_autonomous_activation=True,
            activation_kind=LoopKind.SCHEDULED,
            blast_radius=BlastRadius(
                targets=("local/digest.json",),
                reversible=True,
            ),
            blast_radius_acceptable=True,
            max_iterations=1,
        ),
        ProblemSpec(
            name="research monitor",
            recurring_objective="track a topic and update a brief",
            needs_persistent_state=True,
            needs_autonomous_activation=True,
            activation_kind=LoopKind.EVENT_DRIVEN,
            blast_radius=BlastRadius(
                targets=(
                    "local/brief.json",
                    "local/evidence_log.json",
                ),
                reversible=True,
                side_effects=("write_brief", "append_evidence"),
            ),
            blast_radius_acceptable=True,
            max_iterations=5,
        ),
    ]


def main() -> None:
    """Print the loop-entry decisions and run one sketch loop."""
    print("=" * 68)
    print("Chapter 20 - From Runs to Loops: loop-entry decisions")
    print("=" * 68)

    for spec in _demo_specs():
        verdict = loop_entry_gate(spec)
        print(f"\n{spec.name}")
        print(f"  activation : {spec.activation_kind.value}")
        print(f"  objective  : {spec.recurring_objective}")
        print(f"  state      : {spec.needs_persistent_state}")
        print(f"  blast      : {spec.blast_radius.targets}")
        print(f"  verdict    : {verdict.decision.value}")
        for reason in verdict.reasons:
            print(f"    - {reason}")

    print("\n" + "=" * 68)
    print("Sketch loop: research monitor")
    print("=" * 68)

    monitor = _demo_specs()[2]
    state_path = Path("code/chapters/_ch20_state.json")
    state = PersistentState(state_path)
    state.set("iterations", 0)

    if RUN_LIVE:
        step: StepRunner = live_step  # type: ignore[assignment]
    else:
        step = sketch_step  # type: ignore[assignment]
    stops = StopConditions(
        max_iterations=monitor.max_iterations,
        max_failures=2,
        wall_clock_seconds=5.0,
    )

    result = run_loop(monitor, state, step, stops)
    print(f"  iterations : {result.iterations}")
    print(f"  failures   : {result.failures}")
    print(f"  status     : {result.final_status}")
    print(f"  stopped_by : {result.stopped_by}")
    print(f"  state      : {result.state_snapshot}")

    state_path.unlink(missing_ok=True)
    print("\nDone.")


if __name__ == "__main__":
    main()
