"""The AI Engineering Stack.
Chapter 19 - Testing and Reliability Engineering.

Pytest module that exercises every test tier the chapter develops
against the demo workflow in ch19_testing_reliability_demo.py. The
tests stay offline and deterministic: they inject mocked, fixture,
and faulty model clients, assert schema and tool-contract behavior,
check state transitions, idempotency, and retry budgets, run a
fault-injection probe, and verify that the reliability budget
flips to stop when a tier breaches its threshold.

Run from the project root:

    python -m pytest code/chapters/test_ch19_reliability.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import sys

import pytest

# Make the sibling demo module importable when collected from the
# project root without installing a package.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch19_testing_reliability_demo import (  # noqa: E402
    CLAIM_SCHEMA,
    CacheTool,
    Evaluator,
    FaultyModel,
    FixtureModel,
    Harness,
    MockModel,
    Phase,
    ReliabilityBudget,
    RunState,
    Status,
    build_demo_response,
    load_fixture,
    record_fixture,
    run_demo,
    validate_against_schema,
)


# ------------------------------------------------------------------
# Shared fixtures
# ------------------------------------------------------------------
@pytest.fixture
def evaluator() -> Evaluator:
    return Evaluator(schema=CLAIM_SCHEMA, key_terms={"deterministic"})


@pytest.fixture
def good_response() -> dict:
    return build_demo_response()


# ------------------------------------------------------------------
# Tier 1: deterministic unit tests for the non-model parts
# ------------------------------------------------------------------
class TestDeterministicUnits:
    """Tests for schema validation and evaluator logic."""

    def test_valid_payload_passes_schema(self, good_response):
        assert validate_against_schema(good_response, CLAIM_SCHEMA) == []

    def test_missing_required_key_is_reported(self):
        bad = {"topic": "x", "claims": ["a"]}
        errors = validate_against_schema(bad, CLAIM_SCHEMA)
        assert any("confidence" in e for e in errors)

    def test_confidence_above_maximum_is_reported(self):
        bad = build_demo_response()
        bad["confidence"] = 1.5
        errors = validate_against_schema(bad, CLAIM_SCHEMA)
        assert any("above maximum" in e for e in errors)

    def test_empty_claims_list_is_reported(self):
        bad = build_demo_response()
        bad["claims"] = []
        errors = validate_against_schema(bad, CLAIM_SCHEMA)
        assert any("fewer than" in e for e in errors)

    def test_evaluator_rejects_invalid_schema(self, evaluator):
        bad = {"topic": "", "claims": [], "confidence": 2.0}
        assert evaluator.evaluate(bad) == Status.FAILED

    def test_evaluator_retries_when_key_term_missing(self, evaluator):
        payload = build_demo_response()
        payload["claims"] = ["No key term here at all."]
        assert evaluator.evaluate(payload) == Status.RETRY

    def test_evaluator_passes_good_payload(self, evaluator, good_response):
        assert evaluator.evaluate(good_response) == Status.DONE


# ------------------------------------------------------------------
# Tier 2: mocked model responses and recorded fixtures
# ------------------------------------------------------------------
class TestMocksAndFixtures:
    """Tests that injected mocks and fixtures make runs reproducible."""

    def test_mocked_run_succeeds(self, evaluator, good_response):
        mock = MockModel(good_response)
        state = RunState(run_id="t-mock")
        harness = Harness(generator=mock, evaluator=evaluator)
        assert harness.run(state) == Status.DONE
        assert state.finalized is True
        assert mock.recorded_prompts == ["extract claims"]

    def test_fixture_roundtrip_is_stable(self, tmp_path, good_response):
        path = str(tmp_path / "fixture.json")
        record_fixture(path, good_response)
        replayed = load_fixture(path)
        assert replayed == good_response
        assert json.dumps(replayed, sort_keys=True) == json.dumps(
            good_response, sort_keys=True
        )

    def test_fixture_model_replays_recorded_payload(
        self, evaluator, good_response
    ):
        fixture = FixtureModel(good_response)
        state = RunState(run_id="t-fixture")
        harness = Harness(generator=fixture, evaluator=evaluator)
        assert harness.run(state) == Status.DONE


# ------------------------------------------------------------------
# Tier 3: schema and tool-contract tests
# ------------------------------------------------------------------
class TestSchemaAndToolContract:
    """Tests for the output schema and the governed tool interface."""

    def test_schema_rejects_non_string_claim(self):
        bad = build_demo_response()
        bad["claims"] = ["ok", 42]
        errors = validate_against_schema(bad, CLAIM_SCHEMA)
        assert any("non-string" in e for e in errors)

    def test_schema_rejects_bool_as_number_and_extra_keys(self):
        bad = build_demo_response()
        bad["confidence"] = True
        bad["admin"] = True
        errors = validate_against_schema(bad, CLAIM_SCHEMA)
        assert any("expected number" in e for e in errors)
        assert any("unexpected key: admin" in e for e in errors)

    def test_cache_tool_stores_value(self):
        tool = CacheTool()
        out = tool.call({"key": "k1", "value": {"v": 1}})
        assert out == {"key": "k1", "value": {"v": 1}}
        assert tool.store["k1"] == {"v": 1}


# ------------------------------------------------------------------
# Tier 4: prompt regression and tolerance-based assertions
# ------------------------------------------------------------------
class TestPromptRegressionAndTolerance:
    """Tests that guard against behavioral drift and allow tolerance."""

    def test_prompt_template_is_stable(self, evaluator, good_response):
        # A regression test pins the prompt the generator receives so
        # a silent template change is caught at review time.
        mock = MockModel(good_response)
        harness = Harness(generator=mock, evaluator=evaluator)
        harness.run(RunState(run_id="t-prompt"))
        assert mock.recorded_prompts == ["extract claims"]

    def test_measured_score_within_tolerance(self):
        # Tolerance applies to an externally measured quality score,
        # not to the model's self-reported confidence.
        baseline_score = 0.82
        observed_score = 0.85
        assert abs(observed_score - baseline_score) <= 0.05


# ------------------------------------------------------------------
# Tier 5: state-transition, idempotency, and retry tests
# ------------------------------------------------------------------
class TestStateIdempotencyRetry:
    """Tests for the workflow state machine, idempotency, and retries."""

    def test_state_transitions_match_model(self, evaluator, good_response):
        state = RunState(run_id="t-state")
        harness = Harness(
            generator=MockModel(good_response), evaluator=evaluator
        )
        assert state.phase == Phase.INIT
        harness.run(state)
        assert state.phase == Phase.FINALIZE
        assert state.finalized is True

    def test_cache_tool_is_idempotent(self, evaluator, good_response):
        tool = CacheTool()
        harness = Harness(
            generator=MockModel(good_response),
            evaluator=evaluator,
            tool=tool,
        )
        first = harness.run(RunState(run_id="t-idem"))
        second = harness.run(RunState(run_id="t-idem"))
        assert first == Status.DONE and second == Status.DONE
        # The same idempotency key produces one stored effect even
        # though the handler records both attempts.
        assert len(tool.store) == 1
        assert len(tool.calls) == 2

    def test_cache_tool_rejects_key_reuse_with_different_value(self):
        tool = CacheTool()
        tool.call({"key": "same", "value": {"v": 1}})
        with pytest.raises(ValueError, match="different value"):
            tool.call({"key": "same", "value": {"v": 2}})

    def test_retry_recovers_from_transient_failure(
        self, evaluator, good_response
    ):
        faulty = FaultyModel(good_response, fail_n=1)
        state = RunState(run_id="t-retry", max_attempts=3)
        harness = Harness(
            generator=faulty, evaluator=evaluator,
            sleep=lambda _s: None,
        )
        assert harness.run(state) == Status.DONE
        assert faulty.attempts == 2

    def test_retry_exhausts_attempt_budget(self, evaluator, good_response):
        dead = FaultyModel(good_response, fail_n=10)
        state = RunState(run_id="t-dead", max_attempts=2)
        harness = Harness(
            generator=dead, evaluator=evaluator,
            sleep=lambda _s: None,
        )
        assert harness.run(state) == Status.FAILED
        assert dead.attempts == 2


# ------------------------------------------------------------------
# Tier 6: fault injection
# ------------------------------------------------------------------
class TestFaultInjection:
    """Tests that inject faults and assert the harness contains them."""

    def test_schema_invalid_output_is_rejected(
        self, evaluator, good_response
    ):
        bad_model = MockModel({"topic": "", "claims": [], "confidence": 2.0})
        state = RunState(run_id="t-fault")
        harness = Harness(generator=bad_model, evaluator=evaluator)
        assert harness.run(state) == Status.FAILED

    def test_persistent_exception_is_contained(
        self, evaluator, good_response
    ):
        dead = FaultyModel(
            good_response, fail_n=10, exc=RuntimeError("boom")
        )
        harness = Harness(
            generator=dead, evaluator=evaluator,
            sleep=lambda _s: None,
        )
        # A persistently failing model must not leak the exception; the
        # harness converts it into a terminal FAILED status.
        assert harness.run(RunState(run_id="t-exc", max_attempts=2)) == (
            Status.FAILED
        )


# ------------------------------------------------------------------
# Reliability budget: turns a red tier into a stop signal
# ------------------------------------------------------------------
class TestReliabilityBudget:
    """Tests for the budget that gates the autonomous loop."""

    def test_budget_stays_green_below_threshold(self):
        budget = ReliabilityBudget(
            failure_thresholds={"retry": 3, "fault_injection": 2}
        )
        budget.record("retry", ok=False)
        budget.record("fault_injection", ok=False)
        assert budget.stop is False

    def test_budget_flips_to_stop_at_threshold(self):
        budget = ReliabilityBudget(
            failure_thresholds={"retry": 2}
        )
        budget.record("retry", ok=False)
        budget.record("retry", ok=False)
        assert budget.stop is True

    def test_run_demo_reports_sketch_tiers(self):
        data = run_demo()
        assert data["tiers"]["mocked"] == "done"
        assert data["tiers"]["fixture"] == "done"
        assert data["tiers"]["retry"] == "done"
        assert data["tiers"]["exhausted"] == "failed"
        assert data["tiers"]["fault_injection"] == "failed"
        assert data["schema_valid"] is True
        assert data["budget"]["stop"] is False
