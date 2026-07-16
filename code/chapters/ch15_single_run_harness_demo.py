"""The AI Engineering Stack.
Chapter 15 - Harnesses for Reliable Single Runs.

Demonstrates a minimal single-run harness with an action catalog,
pre- and post-condition gates, a sandboxed path scope, snapshots for
recovery, and generator-evaluator separation. The script runs in
sketch mode by default and prints the run statuses, the gate
verdicts, and the recovery routing without making API calls. Set
RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to exercise a
model-backed generator path.

Run from the project root:

    python code/chapters/ch15_single_run_harness_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

MODEL = "gpt-5-nano"
client = OpenAI() if RUN_LIVE else None


# ------------------------------------------------------------------
# Contracts (mirrors the governed-tool interface from Chapter 13)
# ------------------------------------------------------------------
class Permission(Enum):
    """Permission levels for an action."""

    READ = "read"
    WRITE = "write"
    ELEVATED = "elevated"


class SideEffect(Enum):
    """Side-effect classification for an action."""

    READ_ONLY = "read_only"
    IDEMPOTENT = "idempotent"
    NON_IDEMPOTENT = "non_idempotent"


class Verdict(Enum):
    """Evaluator verdict returned after the generator produces output."""

    PASS = "pass"
    RETRY = "retry"
    REJECT = "reject"


@dataclass
class Action:
    """One entry in the harness action catalog."""

    name: str
    permission: Permission
    side_effect: SideEffect
    handler: Callable[[dict], Any] = field(default=lambda x: None)


@dataclass
class RunState:
    """State carried by one harness run."""

    run_id: str
    phase: str = "init"
    attempts: int = 0
    max_attempts: int = 3
    output: Any = None
    snapshot_id: str | None = None
    read_scope: tuple[str, ...] = ()
    write_scope: tuple[str, ...] = ()
    allowed_citations: tuple[int, ...] = (1, 2, 3)


# ------------------------------------------------------------------
# The harness: the hard-coded boundary around one run
# ------------------------------------------------------------------
@dataclass
class Harness:
    """Bounded execution environment for a single run.

    The harness owns the action catalog, the snapshot store, and the
    recovery routing. The generator and evaluator are passed in as
    distinct components so the generator never grades its own work.
    """

    catalog: dict[str, Action]
    generator: Callable[[RunState], Any]
    evaluator: Callable[[RunState, Any], Verdict]
    snapshots: dict[str, dict] = field(default_factory=dict)

    # -- Snapshot helpers -------------------------------------------
    def snapshot(self, state: RunState, tag: str) -> str:
        """Persist a copy of the run state and return its id."""
        sid = f"{state.run_id}:{state.attempts}:{tag}"
        self.snapshots[sid] = {
            "phase": state.phase,
            "attempts": state.attempts,
            "output": deepcopy(state.output),
        }
        state.snapshot_id = sid
        return sid

    # -- Authorization gate -----------------------------------------
    def authorize(
        self, state: RunState, action: Action
    ) -> bool:
        """Hard-coded pre-condition gate for one action call."""
        registered = self.catalog.get(action.name)
        if registered is None or registered is not action:
            return False  # action not in the catalog
        if registered.permission is Permission.ELEVATED:
            # Elevated actions require a human approval signal that
            # the harness checks out of band; the sketch denies by
            # default to make the boundary visible.
            return False
        if registered.side_effect is SideEffect.NON_IDEMPOTENT:
            return False  # containment: stage, do not commit
        return state.phase in {"retrieve", "assemble", "capture"}

    # -- Sandbox path check -----------------------------------------
    def in_scope(
        self, state: RunState, path: str, write: bool
    ) -> bool:
        """Hard-coded sandbox boundary around file access."""
        scope = state.write_scope if write else state.read_scope
        candidate = Path(path).resolve()
        return any(
            candidate.is_relative_to(Path(prefix).resolve())
            for prefix in scope
        )

    # -- The run loop -----------------------------------------------
    def run(self, state: RunState) -> str:
        """Drive one run from init to a terminal status."""
        self.snapshot(state, "pre")
        while state.attempts < state.max_attempts:
            state.attempts += 1  # count before the call
            state.output = self.generator(state)
            verdict = self.evaluator(state, state.output)
            if verdict is Verdict.PASS:
                self.snapshot(state, "post-pass")
                return "done"
            if verdict is Verdict.RETRY:
                self.snapshot(state, "post-retry")
                continue  # redo within the attempt budget
            self.snapshot(state, "post-reject")
            return "failed"  # structural failure, do not retry
        return "failed"  # attempt budget exhausted


# ------------------------------------------------------------------
# Mock generators and a deterministic evaluator
# ------------------------------------------------------------------
def weak_generator(state: RunState) -> dict:
    """A mock generator that produces a too-thin draft."""
    return {"summary": "draft summary", "citations": [1, 2]}


def strong_generator(state: RunState) -> dict:
    """A mock generator that produces a passing draft."""
    return {
        "summary": "a careful research summary with three citations",
        "citations": [1, 2, 3],
    }


def live_generator(state: RunState) -> dict:
    """A model-backed generator using the OpenAI Responses API."""
    if not RUN_LIVE or client is None:
        return weak_generator(state)
    resp = client.responses.create(
        model=MODEL,
        instructions=(
            "Summarize the retrieved passages in 200 to 600 words "
            "and cite passages by index. End with a line formatted "
            "CITATIONS: 1,2,3 using only cited passage indexes."
        ),
        input="Passage 1 ... Passage 2 ... Passage 3 ...",
    )
    if resp.status != "completed" or not resp.output_text:
        return {"summary": "", "citations": []}
    text = resp.output_text
    match = re.search(r"^CITATIONS:\s*([0-9, ]+)$", text, re.MULTILINE)
    citations = (
        [int(item.strip()) for item in match.group(1).split(",")]
        if match
        else []
    )
    return {"summary": text, "citations": citations}


def strict_evaluator(state: RunState, output: dict) -> Verdict:
    """A deterministic evaluator that the generator cannot influence."""
    summary = output.get("summary", "")
    citations = output.get("citations", [])
    if len(summary) < 12:
        return Verdict.RETRY  # too short, try again
    if (
        not isinstance(citations, list)
        or not all(type(item) is int for item in citations)
        or len(set(citations)) < 3
        or not set(citations).issubset(state.allowed_citations)
    ):
        return Verdict.REJECT  # structural failure
    return Verdict.PASS


# ------------------------------------------------------------------
# Harness assembly
# ------------------------------------------------------------------
def make_harness(generator: Callable[[RunState], Any]) -> Harness:
    """Build a harness with a catalog and the strict evaluator."""
    catalog = {
        "retrieve_passages": Action(
            name="retrieve_passages",
            permission=Permission.READ,
            side_effect=SideEffect.READ_ONLY,
        ),
        "write_summary": Action(
            name="write_summary",
            permission=Permission.WRITE,
            side_effect=SideEffect.IDEMPOTENT,
        ),
        "publish_report": Action(
            name="publish_report",
            permission=Permission.ELEVATED,
            side_effect=SideEffect.NON_IDEMPOTENT,
        ),
    }
    return Harness(
        catalog=catalog,
        generator=generator,
        evaluator=strict_evaluator,
    )


# ------------------------------------------------------------------
# Run the sketch
# ------------------------------------------------------------------
def main() -> None:
    """Run two harness sketches and print the resulting statuses."""
    state_a = RunState(
        run_id="run-001",
        phase="capture",
        read_scope=("/tmp/run-001/in",),
        write_scope=("/tmp/run-001/out",),
    )
    state_b = RunState(
        run_id="run-002",
        phase="capture",
        read_scope=("/tmp/run-002/in",),
        write_scope=("/tmp/run-002/out",),
    )

    harness_a = make_harness(weak_generator)
    status_a = harness_a.run(state_a)

    harness_b = make_harness(strong_generator)
    status_b = harness_b.run(state_b)

    print("Single-run harness sketch")
    print("-------------------------")
    print(f"run {state_a.run_id} -> {status_a} "
          f"after {state_a.attempts} attempt(s)")
    print(f"  final output: {state_a.output}")
    print(f"  snapshots: {list(harness_a.snapshots)}")
    print(f"run {state_b.run_id} -> {status_b} "
          f"after {state_b.attempts} attempt(s)")
    print(f"  final output: {state_b.output}")
    print(f"  snapshots: {list(harness_b.snapshots)}")

    # Demonstrate the authorization gate and sandbox boundary.
    publication = harness_a.catalog["publish_report"]
    can_publish = harness_a.authorize(state_a, publication)
    in_write = harness_a.in_scope(
        state_a, "/tmp/run-001/out/summary.json", write=True
    )
    leaked = harness_a.in_scope(
        state_a, "/etc/passwd", write=False
    )
    print(f"authorize publish_report: {can_publish}")
    print(f"sandbox allows run-scoped write: {in_write}")
    print(f"sandbox blocks host path read: {not leaked}")


if __name__ == "__main__":
    main()
