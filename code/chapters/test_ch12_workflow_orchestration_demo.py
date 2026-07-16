"""The AI Engineering Stack.
Chapter 12 - Workflow Architecture and Orchestration.

Regression tests for state transitions, checkpoints, retries, and resumption.

Run from the project root:

    python -m pytest \
        code/chapters/test_ch12_workflow_orchestration_demo.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch12_workflow_orchestration_demo import (  # noqa: E402
    RunState,
    State,
    build_engine,
)


def test_offline_workflow_retries_then_reaches_done():
    engine = build_engine()
    run = RunState(task_id="success", query="Summarize the evidence.")

    terminal = engine.run(run)

    assert terminal is State.DONE
    assert run.attempts == 2
    assert run.score == pytest.approx(0.9)
    assert run.captured is True
    assert (State.EVALUATE, State.MODEL_CALL) in engine.transitions


def test_workflow_stops_when_attempt_budget_is_exhausted():
    engine = build_engine(
        model_call=lambda query, context, attempt: "unsupported draft"
    )
    run = RunState(
        task_id="failure",
        query="Summarize the evidence.",
        max_attempts=2,
    )

    terminal = engine.run(run)

    assert terminal is State.FAILED
    assert run.attempts == 2
    assert run.captured is False


def test_checkpoint_isolated_from_later_run_mutation():
    engine = build_engine()
    run = RunState(task_id="snapshot", query="Summarize the evidence.")
    engine.run(run)

    run.model_output = "mutated after checkpoint"

    assert engine.checkpoints[run.task_id].model_output != run.model_output
    assert engine.checkpoints[run.task_id].current is State.DONE


def test_resume_continues_from_copied_checkpoint():
    engine = build_engine()
    saved = RunState(
        task_id="resume",
        query="Summarize the evidence.",
        knowledge=["saved passage"],
        context="saved passage",
        attempts=1,
        current=State.MODEL_CALL,
    )
    engine.checkpoint(saved)

    restored = engine.resume(saved.task_id)

    assert restored.current is State.DONE
    assert restored.attempts == 2
    assert engine.checkpoints[saved.task_id].current is State.DONE


def test_resume_rejects_unknown_checkpoint():
    engine = build_engine()

    with pytest.raises(KeyError, match="no checkpoint"):
        engine.resume("missing")
