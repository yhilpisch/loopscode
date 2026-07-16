"""Regression tests for the governed boundaries in Chapters 13--16."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch13_tool_engineering_demo as ch13  # noqa: E402
import ch14_agent_architecture_demo as ch14  # noqa: E402
import ch15_single_run_harness_demo as ch15  # noqa: E402
import ch16_model_strategy_demo as ch16  # noqa: E402


def test_schema_rejects_unexpected_fields() -> None:
    schema = ch13.Schema([ch13.FieldSpec("query", str)])
    assert schema.validate({"query": "x", "admin": True}) == [
        "Unexpected field: admin"
    ]


def test_read_tool_still_requires_read_scope() -> None:
    tools = ch13._build_tools()
    runner = ch13.ToolRunner(tools, granted_permissions=set())
    result = runner.invoke(tools["search_knowledge"], {"query": "x"})
    assert result.error_code == "permission_denied"


def test_runner_rejects_forged_contract() -> None:
    tools = ch13._build_tools()
    forged = ch13.ToolContract(
        **{
            **tools["search_knowledge"].__dict__,
            "handler": lambda data: {"passages": [], "count": 0},
        }
    )
    runner = ch13.ToolRunner(tools)
    result = runner.invoke(forged, {"query": "x"})
    assert result.error_code == "unregistered_contract"


def test_handoff_validates_recipient_and_payload() -> None:
    handoff = ch14.Handoff(
        "Researcher",
        "Writer",
        {"notes": "verified notes", "sources": ["source-a"]},
    )
    assert handoff.is_valid_for("Writer")
    assert not handoff.is_valid_for("Supervisor")


def test_supervisor_gate_rejects_empty_report_set() -> None:
    assert not ch14.accept_all([])


def test_sandbox_check_resists_prefix_and_parent_traversal() -> None:
    harness = ch15.make_harness(ch15.strong_generator)
    state = ch15.RunState(
        "run-1",
        write_scope=("/tmp/run-1/out",),
    )
    assert harness.in_scope(state, "/tmp/run-1/out/report.json", write=True)
    assert not harness.in_scope(state, "/tmp/run-1/outside/file", write=True)
    assert not harness.in_scope(
        state, "/tmp/run-1/out/../../secret", write=True
    )


def test_harness_rejects_forged_action_metadata() -> None:
    harness = ch15.make_harness(ch15.strong_generator)
    state = ch15.RunState("run-1", phase="capture")
    forged = ch15.Action(
        "publish_report",
        ch15.Permission.READ,
        ch15.SideEffect.READ_ONLY,
    )
    assert not harness.authorize(state, forged)


def test_evaluator_rejects_unknown_citation_indexes() -> None:
    state = ch15.RunState("run-1", allowed_citations=(1, 2, 3))
    output = {"summary": "long enough summary", "citations": [1, 2, 99]}
    assert ch15.strict_evaluator(state, output) is ch15.Verdict.REJECT


def test_model_policy_reports_per_call_cap() -> None:
    policy = ch16.make_policy()
    request = ch16.CallRequest("report", 600_000, 800, payload="large")
    status, _, _ = ch16.run_call(policy, request, ch16.mock_call)
    assert status is ch16.CallStatus.OVER_CALL_CAP


def test_fallback_cache_reports_actual_cached_tier() -> None:
    policy = ch16.make_policy()
    request = ch16.CallRequest("classify", 400, 20, payload="label")
    first = ch16.run_call(policy, request, ch16.mock_call)
    second = ch16.run_call(policy, request, ch16.mock_call)
    assert first[2] == "reserve-b"
    assert second == (ch16.CallStatus.CACHE_HIT, first[1], "reserve-b")


def test_response_cache_isolated_by_authorization_scope() -> None:
    policy = ch16.make_policy()
    first = ch16.CallRequest("summarize", 100, 20, payload="same", scope="a")
    second = ch16.CallRequest("summarize", 100, 20, payload="same", scope="b")
    assert ch16.run_call(policy, first, ch16.mock_call)[0] is ch16.CallStatus.OK
    assert ch16.run_call(policy, second, ch16.mock_call)[0] is ch16.CallStatus.OK


@pytest.mark.parametrize(("input_tokens", "max_output"), [(-1, 1), (1, -1)])
def test_call_request_rejects_negative_tokens(
    input_tokens: int, max_output: int
) -> None:
    with pytest.raises(ValueError):
        ch16.CallRequest("summarize", input_tokens, max_output)
