"""The AI Engineering Stack.
Chapter 12 - Workflow Architecture and Orchestration.

Runs a small offline state machine with explicit handlers, deterministic
transitions, checkpoints, a bounded retry path, and an injectable model call.
No API key or external framework is required.

Run from the project root:

    python code/chapters/ch12_workflow_orchestration_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable


class State(Enum):
    """Named states in the bounded single-run workflow."""

    INIT = auto()
    RETRIEVE = auto()
    ASSEMBLE = auto()
    MODEL_CALL = auto()
    EVALUATE = auto()
    CAPTURE = auto()
    DONE = auto()
    FAILED = auto()


@dataclass
class RunState:
    """Working state carried across the state machine."""

    task_id: str
    query: str
    knowledge: list[str] = field(default_factory=list)
    context: str = ""
    model_output: str = ""
    score: float = 0.0
    attempts: int = 0
    max_attempts: int = 3
    captured: bool = False
    current: State = State.INIT


StepHandler = Callable[[RunState], State]
ModelCall = Callable[[str, str, int], str]
Evaluator = Callable[[str], float]


@dataclass
class OrchestrationEngine:
    """Execute registered states and preserve checkpoints for resumption."""

    handlers: dict[State, StepHandler] = field(default_factory=dict)
    checkpoints: dict[str, RunState] = field(default_factory=dict)
    transitions: list[tuple[State, State]] = field(default_factory=list)

    def register(self, state: State, handler: StepHandler) -> None:
        """Bind a handler to a nonterminal state."""
        if state in (State.DONE, State.FAILED):
            raise ValueError("terminal states cannot have handlers")
        self.handlers[state] = handler

    def checkpoint(self, run: RunState) -> None:
        """Store a deep copy so later mutation cannot alter the snapshot."""
        self.checkpoints[run.task_id] = deepcopy(run)

    def run(self, run: RunState) -> State:
        """Drive the workflow until it reaches a terminal state."""
        while run.current not in (State.DONE, State.FAILED):
            handler = self.handlers.get(run.current)
            if handler is None:
                raise KeyError(f"no handler registered for {run.current.name}")
            previous = run.current
            run.current = handler(run)
            self.transitions.append((previous, run.current))
            self.checkpoint(run)
        return run.current

    def resume(self, task_id: str) -> RunState:
        """Resume a copied checkpoint and replace it as progress continues."""
        saved = self.checkpoints.get(task_id)
        if saved is None:
            raise KeyError(f"no checkpoint for {task_id}")
        restored = deepcopy(saved)
        self.run(restored)
        return restored


def offline_model(query: str, context: str, attempt: int) -> str:
    """Return a weak first draft and a supported second draft."""
    if attempt == 1:
        return f"Draft answer to {query}"
    return f"[supported] Answer to {query} using {context}"


def offline_evaluator(output: str) -> float:
    """Score whether the offline response carries its evidence marker."""
    return 0.9 if output.startswith("[supported]") else 0.2


def build_engine(
    model_call: ModelCall = offline_model,
    evaluator: Evaluator = offline_evaluator,
) -> OrchestrationEngine:
    """Build the workflow with model work behind injected interfaces."""
    engine = OrchestrationEngine()

    def handle_init(run: RunState) -> State:
        return State.RETRIEVE

    def handle_retrieve(run: RunState) -> State:
        run.knowledge = ["passage A", "passage B"]
        return State.ASSEMBLE

    def handle_assemble(run: RunState) -> State:
        run.context = "\n".join(run.knowledge)
        return State.MODEL_CALL

    def handle_model_call(run: RunState) -> State:
        run.attempts += 1
        run.model_output = model_call(run.query, run.context, run.attempts)
        return State.EVALUATE

    def handle_evaluate(run: RunState) -> State:
        run.score = evaluator(run.model_output)
        if run.score >= 0.8:
            return State.CAPTURE
        if run.attempts < run.max_attempts:
            return State.MODEL_CALL
        return State.FAILED

    def handle_capture(run: RunState) -> State:
        run.captured = True
        return State.DONE

    engine.register(State.INIT, handle_init)
    engine.register(State.RETRIEVE, handle_retrieve)
    engine.register(State.ASSEMBLE, handle_assemble)
    engine.register(State.MODEL_CALL, handle_model_call)
    engine.register(State.EVALUATE, handle_evaluate)
    engine.register(State.CAPTURE, handle_capture)
    return engine


def main() -> None:
    """Run the offline workflow and print its inspectable state."""
    engine = build_engine()
    run = RunState(task_id="demo-2027-001", query="Summarize the evidence.")
    terminal = engine.run(run)

    print(f"terminal state: {terminal.name}")
    print(f"attempts: {run.attempts}/{run.max_attempts}")
    print(f"score: {run.score:.1f}")
    print(f"captured: {run.captured}")
    print("transitions:")
    for source, target in engine.transitions:
        print(f"  {source.name} -> {target.name}")


if __name__ == "__main__":
    main()
