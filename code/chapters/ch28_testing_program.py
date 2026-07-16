"""The AI Engineering Stack.
Chapter 28 - Evaluating and Testing the System.

Implements the layered testing program for the synthetic, local
trading-signal capstone. The program covers repeatability validation
of the analytical core, signal sanity checks, an independent
capstone evaluator with explicit pass, reject, retry, or escalate
decisions, offline scenarios on mocked Oanda data, regression
testing, an opt-in fxTrade Practice connectivity probe, fault
injection, and clean-restart testing
testing. The tiers combine into one reliability program with a
budget that can stop the autonomous loop when a tier breaches its
threshold.

The script runs offline and deterministically by default. It imports
the analytical core from Chapter 26 and the LLM review workflow from
Chapter 27, exercises every testing tier against those components,
and prints a tier-by-tier summary. A minimal live demo-API probe is
available but skipped automatically when Oanda credentials are absent.

Run from the project root:

    python code/chapters/ch28_testing_program.py

The companion pytest module lives at
``code/chapters/test_ch28_testing_program.py``.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import math
import os
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

# Import the deterministic analytical core and the LLM review workflow
# from the immediately preceding capstone chapters.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import (  # noqa: E402
    AnalyticalReport,
    AnalyticalSignal,
    CandleCache,
    LOOKBACK,
    SCORE_THRESHOLD,
    SYMBOLS,
    compute_features,
    estimate_confidence,
    run_analytical_core,
    score_signal,
    synthetic_candles,
)
from ch27_llm_workflow import (  # noqa: E402
    Interpretation,
    LLMReviewWorkflow,
    MockLLMClient,
    ReviewState,
    handoff_to_review,
)

# ------------------------------------------------------------------
# Module-level parameters
# ------------------------------------------------------------------
REGRESSION_SEED = 42  # local RNG seed for reproducible scenarios
SANITY_MIN_SCORE = 0.0  # lower bound for a well-formed score
SANITY_MAX_SCORE = 1.0  # upper bound for a well-formed score
EVALUATOR_SCORE_THRESHOLD = 0.6  # minimum score for a passing signal
EVALUATOR_CONFIDENCE_THRESHOLD = 0.6  # minimum confidence to pass
EVALUATOR_RETRY_CONFIDENCE = 0.45  # below pass but worth a retry
MAX_RETRIES = 2  # retry budget before a signal escalates or is rejected
FAULT_BUDGET = 3  # fault-injection failures before the budget stops
LIVE_PROBE_TIMEOUT = 5  # seconds for the opt-in practice connectivity probe
OANDA_PRACTICE_URL = "https://api-fxpractice.oanda.com"


# ------------------------------------------------------------------
# Verdict: the decision the capstone evaluator returns
# ------------------------------------------------------------------
class Verdict(Enum):
    """The four decisions the capstone evaluator may return."""

    PASS = "pass"  # signal clears both thresholds
    RETRY = "retry"  # signal is close but unstable, try again
    ESCALATE = "escalate"  # signal needs a human operator
    REJECT = "reject"  # signal is malformed or persistently weak


# ------------------------------------------------------------------
# Tier status: the outcome one testing tier reports
# ------------------------------------------------------------------
class TierStatus(Enum):
    """The outcome a single testing tier reports."""

    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"


# ------------------------------------------------------------------
# Mocked Oanda data: deterministic candles without network access
# ------------------------------------------------------------------
class MockOandaProvider:
    """Deterministic mock that returns synthetic Oanda-style candles.

    The mock produces reproducible candle data for any instrument in
    the capstone universe, so the testing program can exercise the
    full pipeline without network access or credentials. The mock
    also supports injected faults: a caller can request a gap in the
    candle series, a stale (non-refreshed) frame, or an empty frame
    to probe how the analytical core and the evaluator respond.
    """

    def __init__(self, seed: int = REGRESSION_SEED) -> None:
        self._seed = seed
        self._call_count = 0

    def fetch_candles(
        self,
        instrument: str,
        granularity: str = "D",
        fault: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return synthetic candles, optionally with an injected fault.

        The ``fault`` argument selects a deliberately broken response
        so fault-injection tests can probe recovery without depending
        on a real network failure.
        """
        self._call_count += 1
        if fault == "empty":
            return []
        if fault == "gap":
            frame = synthetic_candles(instrument, seed=self._seed)
            rows = self._records("EUR_USD", frame)
            # Drop the middle third to simulate a missing-candle gap
            mid = len(rows) // 2
            return rows[: mid - 5] + rows[mid + 5:]
        if fault == "stale":
            # Return the same frame regardless of instrument, which
            # mimics a cache that served the wrong instrument's data
            frame = synthetic_candles("EUR_USD", seed=self._seed)
            return self._records("EUR_USD", frame)
        frame = synthetic_candles(instrument, seed=self._seed)
        return self._records(instrument, frame)

    @staticmethod
    def _records(
        instrument: str, frame: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Serialize a frame without discarding time or provenance."""
        materialized = frame.reset_index(names="time")
        materialized["time"] = materialized["time"].astype(str)
        materialized["instrument"] = instrument
        return materialized.to_dict(orient="records")


def validate_mock_candles(
    rows: list[dict[str, Any]], instrument: str,
) -> pd.DataFrame:
    """Validate mock-provider output before analytical computation."""
    if not rows:
        raise ValueError("mock provider returned no candles")
    required = {"time", "instrument", "o", "h", "l", "c", "volume", "complete"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"mock candles missing fields: {sorted(missing)}")
    if any(row.get("instrument") != instrument for row in rows):
        raise ValueError("mock candle provenance does not match instrument")
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    frame = frame.sort_values("time").set_index("time")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("mock candle timestamps must be unique and ordered")
    expected = pd.bdate_range(frame.index[0], frame.index[-1])
    if len(expected) != len(frame) or not frame.index.equals(expected):
        raise ValueError("mock candle history contains a business-day gap")
    if len(frame) < LOOKBACK * 2:
        raise ValueError("mock candle history is too short")
    if not frame["complete"].astype(bool).all():
        raise ValueError("mock candle history contains incomplete candles")
    values = frame[["o", "h", "l", "c", "volume"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any():
        raise ValueError("mock candle values must be finite and positive")
    return frame.drop(columns=["instrument"])


class _FrameAcquisition:
    """Candle acquisition adapter backed by one validated frame."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame.copy(deep=True)

    def fetch(self, instrument: str, granularity: str = "D") -> pd.DataFrame:
        del instrument, granularity
        return self._frame.copy(deep=True)


def mocked_reports(
    provider: MockOandaProvider,
    instruments: tuple[str, ...] = SYMBOLS,
    fault: str | None = None,
) -> list[AnalyticalReport]:
    """Build analytical reports from a mocked Oanda provider.

    The helper converts mocked candles into the feature and signal
    objects the analytical core produces, so offline scenarios use
    the same data structures the production pipeline uses.
    """
    reports: list[AnalyticalReport] = []
    for inst in instruments:
        rows = provider.fetch_candles(inst, fault=fault)
        candles_df = validate_mock_candles(rows, inst)
        features = compute_features(candles_df)
        signal = score_signal(inst, features)
        cache = CandleCache(_FrameAcquisition(candles_df))
        signal.confidence = estimate_confidence(
            inst, cache, features
        )
        reports.append(
            AnalyticalReport(
                instrument=inst,
                features=features,
                signal=signal,
                source="mock",
            )
        )
    return reports


# ------------------------------------------------------------------
# Tier 1: deterministic validation of the analytical core
# ------------------------------------------------------------------
def deterministic_validation(
    instruments: tuple[str, ...] = SYMBOLS,
) -> dict[str, Any]:
    """Verify the analytical core is reproducible from its inputs.

    The core's defining property is determinism: the same candles
    always produce the same features, scores, and confidence values.
    This tier runs the core twice and asserts that every signal field
    matches across the two runs. A mismatch means a hidden source of
    nondeterminism has entered the core, which would break regression
    testing and bounded adaptation.
    """
    first = run_analytical_core(instruments)
    second = run_analytical_core(instruments)
    mismatches: list[str] = []
    for r1, r2 in zip(first, second, strict=True):
        if r1.features != r2.features:
            mismatches.append(f"{r1.instrument}: feature dictionaries differ")
        if r1.signal.direction != r2.signal.direction:
            mismatches.append(
                f"{r1.instrument}: direction "
                f"{r1.signal.direction} != {r2.signal.direction}"
            )
        if r1.signal.score != r2.signal.score:
            mismatches.append(
                f"{r1.instrument}: score "
                f"{r1.signal.score} != {r2.signal.score}"
            )
        if r1.signal.confidence != r2.signal.confidence:
            mismatches.append(
                f"{r1.instrument}: confidence "
                f"{r1.signal.confidence} != {r2.signal.confidence}"
            )
    status = TierStatus.PASS if not mismatches else TierStatus.FAIL
    return {
        "tier": "deterministic_validation",
        "status": status.value,
        "instruments": len(instruments),
        "mismatches": mismatches,
        "verdict": Verdict.PASS.value if not mismatches else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Tier 2: signal sanity checks
# ------------------------------------------------------------------
def signal_sanity_checks(
    reports: list[AnalyticalReport],
) -> dict[str, Any]:
    """Check that every signal is well-formed and internally consistent.

    Sanity checks are the first line of defense against malformed
    outputs. A signal whose score is outside the unit interval, whose
    direction is not one of the three allowed values, or whose
    rationale is empty is malformed regardless of its trading
    merit. Catching malformation here prevents downstream components
    from receiving objects they cannot safely consume.
    """
    allowed_directions = {"long", "short", "neutral"}
    violations: list[str] = []
    for r in reports:
        sig = r.signal
        if sig.direction not in allowed_directions:
            violations.append(
                f"{sig.instrument}: bad direction '{sig.direction}'"
            )
        if not (SANITY_MIN_SCORE <= sig.score <= SANITY_MAX_SCORE):
            violations.append(
                f"{sig.instrument}: score {sig.score} out of bounds"
            )
        if not (SANITY_MIN_SCORE <= sig.confidence <= SANITY_MAX_SCORE):
            violations.append(
                f"{sig.instrument}: confidence {sig.confidence} out of bounds"
            )
        if not sig.rationale or not sig.rationale.strip():
            violations.append(f"{sig.instrument}: empty rationale")
        if sig.instrument != r.instrument:
            violations.append(
                f"signal instrument {sig.instrument} != report {r.instrument}"
            )
    status = TierStatus.PASS if not violations else TierStatus.FAIL
    return {
        "tier": "signal_sanity",
        "status": status.value,
        "checked": len(reports),
        "violations": violations,
        "verdict": Verdict.PASS.value if not violations else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Tier 3: capstone evaluator with pass, reject, retry, escalate logic
# ------------------------------------------------------------------
@dataclass
class CapstoneEvaluator:
    """Separate deterministic evaluator with explicit decisions.

    The evaluator is separate code, but it consumes the generator's
    score, stability proxy, and direction and therefore is not
    independent evidence. It returns one
    of four verdicts. A passing signal clears both thresholds. A
    retry signal is close but unstable, and the caller may regenerate
    it within the retry budget. An escalate signal needs a human
    operator. A reject verdict means the signal is malformed, neutral,
    or persistently weak, and the caller must not stage a trade.
    """

    score_threshold: float = EVALUATOR_SCORE_THRESHOLD
    confidence_threshold: float = EVALUATOR_CONFIDENCE_THRESHOLD
    retry_confidence: float = EVALUATOR_RETRY_CONFIDENCE
    max_retries: int = MAX_RETRIES

    def evaluate(
        self, signal: AnalyticalSignal, attempts: int = 0,
    ) -> Verdict:
        """Return the verdict for one signal given prior attempts."""
        # Malformed or neutral signals are rejected immediately.
        if signal.direction == "neutral":
            return Verdict.REJECT
        if signal.direction not in {"long", "short"}:
            return Verdict.REJECT
        if not math.isfinite(signal.score) or not 0.0 <= signal.score <= 1.0:
            return Verdict.REJECT
        if (
            not math.isfinite(signal.confidence)
            or not 0.0 <= signal.confidence <= 1.0
        ):
            return Verdict.REJECT
        # A signal that clears both thresholds passes.
        if (
            signal.score >= self.score_threshold
            and signal.confidence >= self.confidence_threshold
        ):
            return Verdict.PASS
        # A signal within retry range and under the retry budget retries.
        if (
            signal.score >= self.score_threshold
            and signal.confidence >= self.retry_confidence
            and attempts < self.max_retries
        ):
            return Verdict.RETRY
        # A strong signal that is persistently unstable escalates.
        if (
            signal.score >= self.score_threshold
            and signal.confidence < self.confidence_threshold
        ):
            return Verdict.ESCALATE
        # Everything else is rejected.
        return Verdict.REJECT

    def evaluate_report(
        self, report: AnalyticalReport, attempts: int = 0,
    ) -> Verdict:
        """Evaluate the signal carried by one analytical report."""
        return self.evaluate(report.signal, attempts=attempts)


def evaluator_tier(
    reports: list[AnalyticalReport],
) -> dict[str, Any]:
    """Run the capstone evaluator across a set of reports.

    The tier records the verdict for each instrument and also runs
    fixed boundary probes. A distribution alone cannot establish
    that the evaluator enforces its contract.
    """
    evaluator = CapstoneEvaluator()
    verdicts: list[dict[str, str]] = []
    for r in reports:
        verdict = evaluator.evaluate_report(r)
        verdicts.append(
            {"instrument": r.instrument, "verdict": verdict.value}
        )
    counts = {v.value: 0 for v in Verdict}
    for entry in verdicts:
        counts[entry["verdict"]] += 1
    probes = [
        (
            AnalyticalSignal("PROBE", "long", 0.8, 0.8, "probe"),
            0,
            Verdict.PASS,
        ),
        (
            AnalyticalSignal("PROBE", "long", 0.8, 0.5, "probe"),
            0,
            Verdict.RETRY,
        ),
        (
            AnalyticalSignal("PROBE", "long", 0.8, 0.5, "probe"),
            MAX_RETRIES,
            Verdict.ESCALATE,
        ),
        (
            AnalyticalSignal("PROBE", "neutral", 0.8, 0.8, "probe"),
            0,
            Verdict.REJECT,
        ),
    ]
    probe_failures = [
        (
            f"expected {expected.value}, got "
            f"{evaluator.evaluate(signal, attempts).value}"
        )
        for signal, attempts, expected in probes
        if evaluator.evaluate(signal, attempts) is not expected
    ]
    status = TierStatus.PASS if not probe_failures else TierStatus.FAIL
    return {
        "tier": "evaluator",
        "status": status.value,
        "verdicts": verdicts,
        "counts": counts,
        "contract_probe_failures": probe_failures,
        "verdict": (
            Verdict.PASS.value if not probe_failures else Verdict.REJECT.value
        ),
    }


# ------------------------------------------------------------------
# Tier 4: offline scenarios on mocked Oanda data
# ------------------------------------------------------------------
@dataclass
class OfflineScenario:
    """One offline scenario that exercises the pipeline on mock data.

    A scenario names the universe slice, the mocked provider fault to
    inject (if any), and the expected verdict distribution. The
    runner executes the analytical core and the LLM review workflow
    on the mocked data and records the outcome so the testing program
    can compare it against the expectation.
    """

    name: str
    instruments: tuple[str, ...]
    fault: str | None = None
    expected_pass: bool = True  # whether the scenario should not crash


def run_offline_scenario(
    scenario: OfflineScenario,
    provider: MockOandaProvider | None = None,
) -> dict[str, Any]:
    """Execute one offline scenario on mocked Oanda data.

    The scenario runs the analytical core and the LLM review workflow
    in mock mode, so no network access or API key is required. The
    fault argument lets the scenario probe how the pipeline responds
    to broken candle data without depending on a real outage.
    """
    prov = provider or MockOandaProvider()
    crashed = False
    contained = False
    error: str | None = None
    reports: list[AnalyticalReport] = []
    verdicts: list[str] = []
    review_state = "NOT_RUN"
    sanity: dict[str, Any] = {"status": TierStatus.FAIL.value, "violations": []}
    try:
        reports = mocked_reports(prov, scenario.instruments, scenario.fault)
        sanity = signal_sanity_checks(reports)
        evaluator = CapstoneEvaluator()
        verdicts = [evaluator.evaluate_report(r).value for r in reports]
        review = handoff_to_review(reports, use_live=False)
        review_state = review.state.name
        contained = scenario.fault is None
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
        contained = scenario.fault is not None
    except Exception as exc:  # pragma: no cover - unexpected crash guard
        crashed = True
        error = repr(exc)
    healthy_ok = (
        scenario.fault is None
        and sanity["status"] == TierStatus.PASS.value
        and review_state == ReviewState.DONE.name
    )
    ok = (healthy_ok or contained) and not crashed
    status = TierStatus.PASS if ok else TierStatus.FAIL
    return {
        "tier": "offline_scenario",
        "scenario": scenario.name,
        "status": status.value,
        "instruments": len(scenario.instruments),
        "sanity_violations": sanity["violations"],
        "verdicts": verdicts,
        "review_final_state": review_state,
        "fault_contained": contained,
        "crashed": crashed,
        "error": error,
        "verdict": Verdict.PASS.value if ok else Verdict.REJECT.value,
    }


def offline_scenarios_tier(
    instruments: tuple[str, ...] = SYMBOLS,
) -> dict[str, Any]:
    """Run a small portfolio of offline scenarios on mocked data."""
    provider = MockOandaProvider()
    scenarios = [
        OfflineScenario(
            name="full_universe",
            instruments=instruments,
        ),
        OfflineScenario(
            name="majors_only",
            instruments=tuple(i for i in instruments if "_" in i),
            expected_pass=True,
        ),
        OfflineScenario(name="gap_fault", instruments=instruments[:1], fault="gap"),
    ]
    results = [run_offline_scenario(s, provider) for s in scenarios]
    all_pass = all(
        r["status"] == TierStatus.PASS.value for r in results
    )
    return {
        "tier": "offline_scenarios",
        "status": (
            TierStatus.PASS.value if all_pass else TierStatus.FAIL.value
        ),
        "scenarios": results,
        "verdict": Verdict.PASS.value if all_pass else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Tier 5: regression testing across changes
# ------------------------------------------------------------------
@dataclass
class RegressionBaseline:
    """One in-memory pin used by the repeatability smoke test.

    The baseline stores the direction, score, and confidence the
    analytical core produced for one instrument at a known point. A
    A durable regression suite would store reviewed fixtures in
    version control. This script instead serializes and reloads pins
    within one execution, which detects nondeterministic replay but
    cannot detect an intentional or accidental change made before the
    script starts.
    """

    instrument: str
    direction: str
    score: float
    confidence: float

    @classmethod
    def from_report(cls, report: AnalyticalReport) -> "RegressionBaseline":
        """Build a baseline pin from one analytical report."""
        sig = report.signal
        return cls(
            instrument=report.instrument,
            direction=sig.direction,
            score=sig.score,
            confidence=sig.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of the pin."""
        return {
            "instrument": self.instrument,
            "direction": self.direction,
            "score": self.score,
            "confidence": self.confidence,
        }


def capture_baselines(
    instruments: tuple[str, ...] = SYMBOLS,
) -> list[RegressionBaseline]:
    """Capture one baseline pin per instrument from a fresh core run."""
    return [
        RegressionBaseline.from_report(r)
        for r in run_analytical_core(instruments)
    ]


def regression_tier(
    instruments: tuple[str, ...] = SYMBOLS,
) -> dict[str, Any]:
    """Capture current output and verify a same-execution replay.

    The tier captures a baseline from a first run, persists the pins
    as JSON, reloads them, and replays the core to confirm the second
    run matches the persisted baseline. A mismatch means a hidden
    source of nondeterminism has entered the core since the pin was
    captured. The analytical core's synthetic candle generator uses
    an explicit, version-controlled instrument-to-seed mapping, so
    pins are stable across Python processes, but this function does
    not retain them across releases.
    """
    pinned = capture_baselines(instruments)
    serialized = json.dumps([p.to_dict() for p in pinned], sort_keys=True)
    reloaded = [
        RegressionBaseline(
            instrument=item["instrument"],
            direction=item["direction"],
            score=item["score"],
            confidence=item["confidence"],
        )
        for item in json.loads(serialized)
    ]
    replay = {r.instrument: r for r in run_analytical_core(instruments)}
    regressions: list[str] = []
    tol = 5e-5  # rounding tolerance for pinned floats
    for base in reloaded:
        if base.instrument not in replay:
            regressions.append(
                f"{base.instrument}: missing from replay output"
            )
            continue
        sig = replay[base.instrument].signal
        if sig.direction != base.direction:
            regressions.append(
                f"{base.instrument}: direction {sig.direction} "
                f"!= pin {base.direction}"
            )
        if abs(sig.score - base.score) > tol:
            regressions.append(
                f"{base.instrument}: score {sig.score} "
                f"!= pin {base.score}"
            )
        if abs(sig.confidence - base.confidence) > tol:
            regressions.append(
                f"{base.instrument}: confidence {sig.confidence} "
                f"!= pin {base.confidence}"
            )
    status = TierStatus.PASS if not regressions else TierStatus.FAIL
    return {
        "tier": "regression",
        "status": status.value,
        "pinned": len(reloaded),
        "regressions": regressions,
        "verdict": Verdict.PASS.value if not regressions else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Tier 6: opt-in fxTrade Practice connectivity probe
# ------------------------------------------------------------------
def live_demo_api_check(
    cfg_path: str | None = None,
    opener: Any | None = None,
) -> dict[str, Any]:
    """Perform an explicitly enabled, read-only Practice API probe.

    The default is skipped. To opt in, set
    ``RUN_OANDA_PRACTICE_PROBE=1`` and ``OANDA_API_TOKEN``. The base
    URL is fixed to the official fxTrade Practice host, and the request
    reads one complete candle. No account or order endpoint is called.
    ``opener`` is injectable so tests can exercise response validation
    without network access.
    """
    if cfg_path is not None and not os.path.exists(cfg_path):
        return {
            "tier": "live_demo_api",
            "status": TierStatus.SKIPPED.value,
            "reason": f"{cfg_path} not found",
            "verdict": Verdict.PASS.value,
        }
    if os.environ.get("RUN_OANDA_PRACTICE_PROBE") != "1":
        return {
            "tier": "live_demo_api",
            "status": TierStatus.SKIPPED.value,
            "reason": "RUN_OANDA_PRACTICE_PROBE is not enabled",
            "verdict": Verdict.PASS.value,
        }
    token = os.environ.get("OANDA_API_TOKEN", "")
    if not token:
        return {
            "tier": "live_demo_api",
            "status": TierStatus.FAIL.value,
            "reason": "OANDA_API_TOKEN is missing",
            "verdict": Verdict.REJECT.value,
        }
    query = urllib.parse.urlencode(
        {"count": 1, "price": "M", "granularity": "D"}
    )
    url = f"{OANDA_PRACTICE_URL}/v3/instruments/EUR_USD/candles?{query}"
    request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    open_request = opener or urllib.request.urlopen
    try:
        with open_request(request, timeout=LIVE_PROBE_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
        candles = payload.get("candles", [])
        if not candles or not candles[0].get("complete", False):
            raise ValueError("Practice response contained no complete candle")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "tier": "live_demo_api",
            "status": TierStatus.FAIL.value,
            "reason": f"Practice probe failed: {exc}",
            "verdict": Verdict.REJECT.value,
        }
    return {
        "tier": "live_demo_api",
        "status": TierStatus.PASS.value,
        "reason": "one complete candle read from fxTrade Practice",
        "verdict": Verdict.PASS.value,
    }


# ------------------------------------------------------------------
# Tier 7: fault injection
# ------------------------------------------------------------------
@dataclass
class FaultCase:
    """One fault-injection case that probes recovery behavior."""

    name: str
    fault: str  # "empty", "gap", "stale", "schema_invalid"
    expected_contained: bool = True


def fault_injection_tier(
    provider: MockOandaProvider | None = None,
) -> dict[str, Any]:
    """Inject faults and confirm the pipeline contains them.

    Fault injection probes the system's recovery behavior by
    deliberately breaking an input. An empty candle frame, a gap in
    the candle series, a stale frame served for the wrong
    instrument, and a schema-invalid LLM output each test a different
    recovery path. The tier passes when every fault is contained:
    the pipeline reports the fault rather than propagating an
    unhandled exception or staging a trade on broken data.
    """
    prov = provider or MockOandaProvider()
    cases = [
        FaultCase("empty_candles", "empty"),
        FaultCase("gap_candles", "gap"),
        FaultCase("stale_candles", "stale"),
    ]
    results: list[dict[str, Any]] = []
    for case in cases:
        contained = False
        error: str | None = None
        try:
            instrument = "GBP_USD" if case.fault == "stale" else "EUR_USD"
            rows = prov.fetch_candles(instrument, fault=case.fault)
            validate_mock_candles(rows, instrument)
            error = "fault passed validation"
        except (ValueError, KeyError, TypeError) as exc:
            contained = True
            error = str(exc)
        results.append(
            {
                "case": case.name,
                "fault": case.fault,
                "contained": contained,
                "error": error,
            }
        )
    # Schema-invalid LLM output: construct a malformed interpretation
    # and confirm the workflow rejects it rather than crashing.
    schema_contained = False
    try:
        Interpretation(
            instrument="EUR_USD",
            direction_assessment="sideways",
            score_reading="",
            stability_reading="",
            key_features=[],
        )
    except (ValueError, TypeError):
        schema_contained = True
    results.append(
        {
            "case": "schema_invalid_llm_output",
            "fault": "schema_invalid",
            "contained": schema_contained,
            "error": "local validation rejected malformed output",
        }
    )
    all_contained = all(r["contained"] for r in results)
    status = TierStatus.PASS if all_contained else TierStatus.FAIL
    return {
        "tier": "fault_injection",
        "status": status.value,
        "cases": results,
        "verdict": Verdict.PASS.value if all_contained else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Tier 8: recovery testing
# ------------------------------------------------------------------
class _SimulatedCrash(Exception):
    """Internal sentinel exception that simulates a mid-run crash."""


def recovery_tier(
    reports: list[AnalyticalReport] | None = None,
) -> dict[str, Any]:
    """Verify a simulated interruption is visible and restart succeeds.

    Chapter 27's workflow has no durable stage checkpoint, so this is
    deliberately a clean-restart test, not a resume test. A client
    fails at the anomaly stage; a fresh workflow then reprocesses the
    same immutable analytical input from the beginning.
    """
    reps = reports or run_analytical_core()

    class FailingAnomalyClient(MockLLMClient):
        def anomaly(self, signal, features):  # type: ignore[no-untyped-def]
            del signal, features
            raise _SimulatedCrash("simulated anomaly-stage interruption")

    workflow = LLMReviewWorkflow(client=FailingAnomalyClient())
    interrupted = False
    try:
        workflow.run(reps)
    except _SimulatedCrash:
        interrupted = True
    transitions = workflow.transition_log()
    logged_targets = [t["to"] for t in transitions]
    interruption_visible = (
        interrupted
        and workflow.state is ReviewState.ANOMALY
        and ReviewState.INTERPRETING.name in logged_targets
        and ReviewState.RATIONALE.name in logged_targets
    )
    recovery = handoff_to_review(reps, use_live=False)
    recovered = recovery.state is ReviewState.DONE
    ok = interruption_visible and recovered
    status = TierStatus.PASS if ok else TierStatus.FAIL
    return {
        "tier": "recovery",
        "status": status.value,
        "transitions": transitions,
        "interruption_visible": interruption_visible,
        "restart_mode": "from_beginning",
        "recovered": recovered,
        "verdict": Verdict.PASS.value if ok else Verdict.REJECT.value,
    }


# ------------------------------------------------------------------
# Reliability budget: turns a red tier into a stop signal
# ------------------------------------------------------------------
@dataclass
class ReliabilityBudget:
    """Budget that stops the autonomous loop when a tier breaches.

    The budget counts failures per tier. When a tier's failures
    exceed its declared threshold, the budget flips to stop, which
    is the signal the autonomous loop reads before deciding whether
    to run the next cycle. The budget is the mechanism that turns a
    testing failure into an operational decision.
    """

    thresholds: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)

    def record(self, tier: str, ok: bool) -> None:
        """Record one tier outcome and update the failure count."""
        if ok:
            return
        self.failures[tier] = self.failures.get(tier, 0) + 1

    @property
    def stop(self) -> bool:
        """Return True when any tier has breached its threshold."""
        return any(
            self.failures.get(tier, 0) >= limit
            for tier, limit in self.thresholds.items()
        )

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the budget state."""
        return {
            "thresholds": dict(self.thresholds),
            "failures": dict(self.failures),
            "stop": self.stop,
        }


# ------------------------------------------------------------------
# Testing program: orchestrates all tiers
# ------------------------------------------------------------------
@dataclass
class TestingProgram:
    """The integrated testing program for the capstone.

    The program runs every tier, collects the results, records each
    tier's outcome in the reliability budget, and returns a summary
    that the operator and the autonomous loop both read. The
    program is the single entry point for the capstone's testing
    surface, so an operator or a scheduler can run the whole
    reliability check with one call.
    """

    __test__ = False  # tell pytest not to collect this dataclass

    instruments: tuple[str, ...] = SYMBOLS
    budget: ReliabilityBudget = field(
        default_factory=lambda: ReliabilityBudget(
            thresholds={
                "deterministic_validation": 1,
                "signal_sanity": 2,
                "evaluator": 2,
                "offline_scenarios": 2,
                "regression": 1,
                "fault_injection": FAULT_BUDGET,
                "recovery": 1,
            }
        )
    )

    def run(self) -> dict[str, Any]:
        """Run every tier and return the integrated summary."""
        reports = run_analytical_core(self.instruments)
        tiers: list[dict[str, Any]] = []

        det = deterministic_validation(self.instruments)
        tiers.append(det)
        self.budget.record(
            "deterministic_validation",
            det["status"] == TierStatus.PASS.value,
        )

        sanity = signal_sanity_checks(reports)
        tiers.append(sanity)
        self.budget.record(
            "signal_sanity",
            sanity["status"] == TierStatus.PASS.value,
        )

        eval_tier = evaluator_tier(reports)
        tiers.append(eval_tier)
        self.budget.record(
            "evaluator",
            eval_tier["status"] == TierStatus.PASS.value,
        )

        offline = offline_scenarios_tier(self.instruments)
        tiers.append(offline)
        self.budget.record(
            "offline_scenarios",
            offline["status"] == TierStatus.PASS.value,
        )

        reg = regression_tier()
        tiers.append(reg)
        self.budget.record(
            "regression",
            reg["status"] == TierStatus.PASS.value,
        )

        live = live_demo_api_check()
        tiers.append(live)
        # A skipped live check does not count as a failure.

        faults = fault_injection_tier()
        tiers.append(faults)
        self.budget.record(
            "fault_injection",
            faults["status"] == TierStatus.PASS.value,
        )

        rec = recovery_tier(reports)
        tiers.append(rec)
        self.budget.record(
            "recovery",
            rec["status"] == TierStatus.PASS.value,
        )

        all_pass = all(
            t["status"] in (TierStatus.PASS.value, TierStatus.SKIPPED.value)
            for t in tiers
        )
        return {
            "tiers": {t["tier"]: t for t in tiers},
            "all_pass": all_pass,
            "budget": self.budget.summary(),
            "overall_verdict": (
                Verdict.PASS.value if all_pass and not self.budget.stop
                else Verdict.ESCALATE.value
            ),
        }


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def main() -> None:
    """Run the integrated testing program and print a tier summary."""
    print("Chapter 28 - Capstone Testing Program")
    print("=" * 64)
    print(f"instruments    : {len(SYMBOLS)}")
    print(f"score threshold: {EVALUATOR_SCORE_THRESHOLD}")
    print(f"conf threshold : {EVALUATOR_CONFIDENCE_THRESHOLD}")
    print(f"retry budget   : {MAX_RETRIES}")
    print(f"fault budget   : {FAULT_BUDGET}")
    print()

    program = TestingProgram()
    summary = program.run()

    print("Tier-by-tier results:")
    for tier_name, result in summary["tiers"].items():
        status = result["status"]
        verdict = result.get("verdict", "-")
        print(f"  {tier_name:<24} status={status:<8} verdict={verdict}")
    print()

    print("Reliability budget:")
    budget = summary["budget"]
    print(f"  thresholds : {budget['thresholds']}")
    print(f"  failures   : {budget['failures']}")
    print(f"  stop       : {budget['stop']}")
    print()

    print(f"Overall verdict: {summary['overall_verdict']}")
    print(f"All tiers pass : {summary['all_pass']}")
    print()

    # Show one evaluator verdict distribution for inspection.
    reports = run_analytical_core()
    eval_tier = evaluator_tier(reports)
    print("Evaluator verdict distribution:")
    for verdict_name, count in eval_tier["counts"].items():
        print(f"  {verdict_name:<10} {count}")
    print()

    print("Capstone testing program verified:")
    print("  - deterministic validation: core is reproducible")
    print("  - signal sanity: every signal is well-formed")
    print("  - evaluator: pass, retry, escalate, reject decisions")
    print("  - offline scenarios: mocked Oanda data, no network")
    print("  - replay smoke test: current-run pins detect nondeterminism")
    print("  - Practice probe: real, read-only, and opt-in")
    print("  - fault injection: malformed inputs are rejected")
    print("  - recovery: interruption is visible and clean restart works")
    print("  - reliability budget: red tiers can stop the loop")


if __name__ == "__main__":
    main()
