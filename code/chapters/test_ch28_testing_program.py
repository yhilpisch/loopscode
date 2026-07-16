"""The AI Engineering Stack.
Chapter 28 - Evaluating and Testing the System.

Pytest module that exercises the capstone testing program from
``ch28_testing_program.py`` against the analytical core (Chapter 26)
and the LLM review workflow (Chapter 27). The tests stay offline and
deterministic: they run every testing tier, assert the evaluator's
four verdicts, verify fault containment, confirm recovery reaches the
DONE state, and check that the reliability budget flips to stop when
a tier breaches its threshold.

Run from the project root:

    python -m pytest code/chapters/test_ch28_testing_program.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
import sys

import pytest

# Make the sibling module importable when collected from the
# project root without installing a package.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import AnalyticalSignal  # noqa: E402
from ch28_testing_program import (  # noqa: E402
    CapstoneEvaluator,
    FaultCase,
    MockOandaProvider,
    OfflineScenario,
    ReliabilityBudget,
    TestingProgram,
    TierStatus,
    Verdict,
    capture_baselines,
    deterministic_validation,
    evaluator_tier,
    fault_injection_tier,
    live_demo_api_check,
    mocked_reports,
    offline_scenarios_tier,
    recovery_tier,
    regression_tier,
    run_offline_scenario,
    signal_sanity_checks,
)


# ------------------------------------------------------------------
# Shared fixtures
# ------------------------------------------------------------------
@pytest.fixture
def evaluator() -> CapstoneEvaluator:
    return CapstoneEvaluator()


def _signal(
    direction: str = "long",
    score: float = 0.8,
    confidence: float = 0.8,
    instrument: str = "EUR_USD",
) -> AnalyticalSignal:
    """Build a minimal analytical signal for evaluator tests."""
    return AnalyticalSignal(
        instrument=instrument,
        direction=direction,
        score=score,
        confidence=confidence,
        rationale="test signal",
    )


# ------------------------------------------------------------------
# Tier 1: deterministic validation
# ------------------------------------------------------------------
class TestDeterministicValidation:
    """The analytical core must be reproducible from its inputs."""

    def test_two_runs_match(self):
        result = deterministic_validation()
        assert result["status"] == TierStatus.PASS.value
        assert result["mismatches"] == []

    def test_reports_verdict(self):
        result = deterministic_validation()
        assert result["verdict"] == Verdict.PASS.value


# ------------------------------------------------------------------
# Tier 2: signal sanity checks
# ------------------------------------------------------------------
class TestSignalSanity:
    """Every signal must be well-formed and internally consistent."""

    def test_clean_reports_pass(self):
        reports = mocked_reports(MockOandaProvider())
        result = signal_sanity_checks(reports)
        assert result["status"] == TierStatus.PASS.value
        assert result["violations"] == []

    def test_out_of_bounds_score_is_flagged(self):
        reports = mocked_reports(MockOandaProvider())
        reports[0].signal.score = 1.5
        result = signal_sanity_checks(reports)
        assert result["status"] == TierStatus.FAIL.value
        assert any("out of bounds" in v for v in result["violations"])

    def test_empty_rationale_is_flagged(self):
        reports = mocked_reports(MockOandaProvider())
        reports[0].signal.rationale = "   "
        result = signal_sanity_checks(reports)
        assert result["status"] == TierStatus.FAIL.value
        assert any("empty rationale" in v for v in result["violations"])

    def test_bad_direction_is_flagged(self):
        reports = mocked_reports(MockOandaProvider())
        reports[0].signal.direction = "sideways"
        result = signal_sanity_checks(reports)
        assert result["status"] == TierStatus.FAIL.value
        assert any("bad direction" in v for v in result["violations"])


# ------------------------------------------------------------------
# Tier 3: capstone evaluator with four verdicts
# ------------------------------------------------------------------
class TestCapstoneEvaluator:
    """The evaluator must return pass, retry, escalate, and fail."""

    def test_clear_signal_passes(self, evaluator):
        sig = _signal(direction="long", score=0.8, confidence=0.8)
        assert evaluator.evaluate(sig) == Verdict.PASS

    def test_unstable_signal_retries(self, evaluator):
        sig = _signal(direction="long", score=0.7, confidence=0.5)
        assert evaluator.evaluate(sig, attempts=0) == Verdict.RETRY

    def test_retry_exhausted_escalates(self, evaluator):
        sig = _signal(direction="long", score=0.7, confidence=0.5)
        assert evaluator.evaluate(sig, attempts=evaluator.max_retries) == (
            Verdict.ESCALATE
        )

    def test_persistently_unstable_escalates(self, evaluator):
        sig = _signal(direction="long", score=0.9, confidence=0.2)
        assert evaluator.evaluate(sig) == Verdict.ESCALATE

    def test_neutral_signal_fails(self, evaluator):
        sig = _signal(direction="neutral", score=0.9, confidence=0.9)
        assert evaluator.evaluate(sig) == Verdict.REJECT

    def test_weak_signal_fails(self, evaluator):
        sig = _signal(direction="long", score=0.3, confidence=0.3)
        assert evaluator.evaluate(sig) == Verdict.REJECT

    def test_malformed_score_fails(self, evaluator):
        sig = _signal(direction="long", score=1.5, confidence=0.8)
        assert evaluator.evaluate(sig) == Verdict.REJECT

    def test_evaluator_tier_reports_distribution(self):
        from ch28_testing_program import run_analytical_core
        reports = run_analytical_core()
        result = evaluator_tier(reports)
        assert result["status"] == TierStatus.PASS.value
        assert sum(result["counts"].values()) == len(reports)


# ------------------------------------------------------------------
# Tier 4: offline scenarios on mocked Oanda data
# ------------------------------------------------------------------
class TestOfflineScenarios:
    """Offline scenarios must run on mocked data without network access."""

    def test_full_universe_scenario_passes(self):
        scenario = OfflineScenario(
            name="test_full", instruments=("EUR_USD", "GBP_USD"),
        )
        result = run_offline_scenario(scenario, MockOandaProvider())
        assert result["status"] == TierStatus.PASS.value
        assert result["crashed"] is False

    def test_gap_fault_is_contained(self):
        scenario = OfflineScenario(
            name="test_gap", instruments=("EUR_USD",), fault="gap",
        )
        result = run_offline_scenario(scenario, MockOandaProvider())
        assert result["crashed"] is False

    def test_offline_tier_portfolio_passes(self):
        result = offline_scenarios_tier(("EUR_USD", "GBP_USD"))
        assert result["status"] == TierStatus.PASS.value


# ------------------------------------------------------------------
# Tier 5: regression testing
# ------------------------------------------------------------------
class TestRegression:
    """The regression tier must pin and replay core behavior."""

    def test_replay_matches_pin(self):
        result = regression_tier(("EUR_USD", "GBP_USD"))
        assert result["status"] == TierStatus.PASS.value
        assert result["regressions"] == []

    def test_capture_returns_one_pin_per_instrument(self):
        pins = capture_baselines(("EUR_USD", "GBP_USD", "XAU_USD"))
        assert len(pins) == 3
        assert {p.instrument for p in pins} == {
            "EUR_USD",
            "GBP_USD",
            "XAU_USD",
        }


# ------------------------------------------------------------------
# Tier 6: minimal live demo-API check
# ------------------------------------------------------------------
class TestLiveDemoApi:
    """The live check must skip cleanly without credentials."""

    def test_check_skips_when_cfg_missing(self, tmp_path):
        result = live_demo_api_check(cfg_path=str(tmp_path / "none.cfg"))
        assert result["status"] == TierStatus.SKIPPED.value
        assert result["verdict"] == Verdict.PASS.value


# ------------------------------------------------------------------
# Tier 7: fault injection
# ------------------------------------------------------------------
class TestFaultInjection:
    """Fault injection must contain faults rather than propagate them."""

    def test_all_faults_contained(self):
        result = fault_injection_tier(MockOandaProvider())
        assert result["status"] == TierStatus.PASS.value
        assert all(case["contained"] for case in result["cases"])

    def test_empty_candle_fault_is_contained(self):
        provider = MockOandaProvider()
        candles = provider.fetch_candles("EUR_USD", fault="empty")
        assert candles == []

    def test_fault_case_dataclass_holds_name_and_fault(self):
        case = FaultCase(name="x", fault="gap")
        assert case.name == "x"
        assert case.fault == "gap"
        assert case.expected_contained is True


# ------------------------------------------------------------------
# Tier 8: recovery testing
# ------------------------------------------------------------------
class TestRecovery:
    """An interrupted in-memory review must restart cleanly."""

    def test_recovery_reaches_done(self):
        result = recovery_tier()
        assert result["status"] == TierStatus.PASS.value
        assert result["interruption_visible"] is True
        assert result["recovered"] is True
        assert result["restart_mode"] == "from_beginning"

    def test_interrupted_run_does_not_claim_done(self):
        result = recovery_tier()
        targets = [entry["to"] for entry in result["transitions"]]
        assert "ANOMALY" in targets
        assert "DONE" not in targets


# ------------------------------------------------------------------
# Reliability budget: turns a red tier into a stop signal
# ------------------------------------------------------------------
class TestReliabilityBudget:
    """The budget must stop the loop when a tier breaches its threshold."""

    def test_budget_stays_green_below_threshold(self):
        budget = ReliabilityBudget(
            thresholds={"regression": 2}
        )
        budget.record("regression", ok=False)
        assert budget.stop is False

    def test_budget_flips_to_stop_at_threshold(self):
        budget = ReliabilityBudget(
            thresholds={"regression": 2}
        )
        budget.record("regression", ok=False)
        budget.record("regression", ok=False)
        assert budget.stop is True

    def test_successful_tier_does_not_count(self):
        budget = ReliabilityBudget(
            thresholds={"regression": 1}
        )
        budget.record("regression", ok=True)
        assert budget.stop is False
        assert budget.failures == {}


# ------------------------------------------------------------------
# Integrated testing program
# ------------------------------------------------------------------
class TestTestingProgram:
    """The integrated program must run every tier and report a verdict."""

    def test_program_all_pass_offline(self):
        program = TestingProgram(instruments=("EUR_USD", "GBP_USD"))
        summary = program.run()
        assert summary["all_pass"] is True
        assert summary["overall_verdict"] == Verdict.PASS.value
        assert summary["budget"]["stop"] is False

    def test_program_runs_every_tier(self):
        program = TestingProgram(instruments=("EUR_USD", "GBP_USD"))
        summary = program.run()
        expected = {
            "deterministic_validation",
            "signal_sanity",
            "evaluator",
            "offline_scenarios",
            "regression",
            "live_demo_api",
            "fault_injection",
            "recovery",
        }
        assert expected.issubset(set(summary["tiers"].keys()))
