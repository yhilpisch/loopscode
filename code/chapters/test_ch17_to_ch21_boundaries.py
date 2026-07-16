"""Regression tests for observability, evaluation, and loop boundaries."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch17_observability_demo as ch17  # noqa: E402
import ch18_evaluation_demo as ch18  # noqa: E402
import ch20_runs_to_loops_demo as ch20  # noqa: E402
import ch21_loop_anatomy_demo as ch21  # noqa: E402


def test_observability_metrics_and_trace_are_run_scoped(capsys) -> None:
    obs = ch17.ObservabilityLayer()
    first = ch17.run_one_workflow(obs, "first")
    second = ch17.run_one_workflow(obs, "second")

    assert first.metrics["tool_calls"] == 1
    assert second.metrics["tool_calls"] == 1
    assert first.metrics["latency_ms"] < 40
    assert second.metrics["latency_ms"] < 40

    ch17.render_trace(obs, first.run_id)
    rendered = capsys.readouterr().out
    assert first.trace_id in rendered
    assert second.trace_id not in rendered


def test_prompt_content_is_omitted_by_default() -> None:
    obs = ch17.ObservabilityLayer()
    record = obs.record_prompt(
        "r1",
        "s1",
        "model",
        "system",
        "developer",
        "private user text",
        [],
        {},
        {"secret": "value"},
    )
    assert record.user_message == "[CONTENT OMITTED]"
    assert "secret" not in record.context
    assert "content_hash" in record.context


def test_adversarial_hallucination_cannot_pass() -> None:
    golden = ch18.build_golden_set()[0]
    output = ch18.build_adversarial_cases()[1][1]
    case = ch18.evaluate_one(
        golden,
        output,
        ch18.build_deterministic_checks(),
        ch18.ThresholdPolicy(),
        "adv-run",
    )
    grounding = next(
        score.score for score in case.rubric_scores
        if score.dimension is ch18.RubricDimension.GROUNDING
    )
    assert grounding <= 1
    assert case.verdict is not ch18.Verdict.PASS


def test_regression_threshold_affects_verdict() -> None:
    case = ch18.EvalCase(
        case_id="case",
        output="output",
        check_results=[
            ch18.CheckResult("schema", ch18.CheckKind.SCHEMA, True)
        ],
        judge_score=0.9,
        second_judge_score=0.9,
        max_judge_gap=0,
        regression_delta=-0.2,
    )
    assert ch18.decide_verdict(
        case, ch18.ThresholdPolicy()
    ) is ch18.Verdict.ESCALATE


def test_loop_runner_rejects_unapproved_problem(tmp_path) -> None:
    spec = ch20.ProblemSpec(
        name="unsafe",
        recurring_objective="repeat",
        needs_persistent_state=True,
        needs_autonomous_activation=True,
        activation_kind=ch20.LoopKind.SCHEDULED,
        blast_radius=ch20.BlastRadius(("external",), False),
        blast_radius_acceptable=False,
        max_iterations=2,
    )
    state = ch20.PersistentState(tmp_path / "state.json")
    with pytest.raises(ValueError, match="not approved"):
        ch20.run_loop(
            spec,
            state,
            ch20.sketch_step,
            ch20.StopConditions(2, 1, 1.0),
        )


def test_handoff_is_idempotent_and_rejects_conflicts(tmp_path) -> None:
    handoff = ch21.Handoff(tmp_path / "output.json")
    item = ch21.WorkItem("w1", "payload")
    handoff.deliver(item, "result")
    handoff.deliver(item, "result")
    with pytest.raises(ValueError, match="different result"):
        handoff.deliver(item, "changed")


def test_unverified_loop_output_is_not_persisted(tmp_path) -> None:
    state = ch21.PersistentState(tmp_path / "state.json")
    state.set("processed_ids", [])
    result = ch21.run_loop(
        ch21.Discovery([
            ch21.WorkItem("ok", "valid payload"),
            ch21.WorkItem("bad", ""),
        ]),
        ch21.Handoff(tmp_path / "output.json"),
        ch21.Verifier(max_retries=0),
        state,
        ch21.sketch_step,
        ch21.StopConditions(3, 2, 1.0, 1),
    )
    assert result.stopped_by == ch21.StopReason.ESCALATION.value
    assert result.state_snapshot["last_step_result"].startswith("processed ok")
    assert "bad" not in result.state_snapshot["processed_ids"]
