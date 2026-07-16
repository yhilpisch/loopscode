"""The AI Engineering Stack.
Chapter 27 - Adding the LLM Workflow.

Implements the interpretive review workflow that sits on top of the
analytical core from Chapter 26. The workflow uses an LLM for
diagnostics interpretation, rationale generation, anomaly narration,
and a cross-instrument directional-agreement summary. Structured
outputs constrain successful live responses; local validation checks
both live and mock records. The handoff deep-copies analytical reports
so review code cannot mutate the caller's objects.

The script runs in two modes:

- **Mock mode** (default): produces deterministic structured outputs
  without calling the OpenAI API, so the workflow is exercisable
  without credentials or network access.
- **Live mode**: uses the OpenAI Responses API with structured outputs
  to generate interpretations, rationales, anomaly reports, and
  coherence reviews from the analytical signal.

Run from the project root:

    python code/chapters/ch27_llm_workflow.py

The script imports the analytical core from Chapter 26, runs it to
produce deterministic signals, and then feeds those signals through
the LLM review pipeline.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# Import the deterministic analytical core from Chapter 26
sys.path.insert(0, os.path.dirname(__file__))
from ch26_analytical_core import (  # noqa: E402
    AnalyticalReport,
    AnalyticalSignal,
    run_analytical_core,
)

# ------------------------------------------------------------------
# Module-level parameters
# ------------------------------------------------------------------
MODEL = "gpt-4o-mini"  # low-cost model for the LLM review layer
USE_LIVE_API = False  # default to mock mode for reproducibility

# State machine labels for the review workflow
REVIEW_STATES = (
    "INIT",
    "INTERPRETING",
    "RATIONALE",
    "ANOMALY",
    "COHERENCE",
    "DONE",
)


# ------------------------------------------------------------------
# Structured output schemas (enforced by dataclasses)
# ------------------------------------------------------------------
@dataclass
class Interpretation:
    """Structured output from the diagnostics interpretation stage."""

    instrument: str
    direction_assessment: str  # "long", "short", "neutral"
    score_reading: str  # plain-language reading of the score
    stability_reading: str  # plain-language reading of the stability proxy
    key_features: list[str]  # named features that drove the signal
    timestamp: str = "2027-01-15"

    def __post_init__(self) -> None:
        if self.direction_assessment not in {"long", "short", "neutral"}:
            raise ValueError("invalid direction assessment")
        if not self.score_reading.strip() or not self.stability_reading.strip():
            raise ValueError("interpretation readings must be nonempty")
        if not self.key_features or not all(
            isinstance(item, str) and item.strip() for item in self.key_features
        ):
            raise ValueError("key_features must contain nonempty strings")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "instrument": self.instrument,
            "direction_assessment": self.direction_assessment,
            "score_reading": self.score_reading,
            "stability_reading": self.stability_reading,
            "key_features": self.key_features,
            "timestamp": self.timestamp,
        }


@dataclass
class Rationale:
    """Structured output from the rationale generation stage."""

    instrument: str
    summary: str  # one-sentence summary of why the signal fired
    market_context: str  # how the signal fits the current market
    risk_factors: list[str]  # factors that weaken the signal
    recommendation: str  # "review", "watch", "hold", "escalate"

    def __post_init__(self) -> None:
        if self.recommendation not in {"review", "watch", "hold", "escalate"}:
            raise ValueError("invalid rationale recommendation")
        if not self.summary.strip() or not self.market_context.strip():
            raise ValueError("rationale text must be nonempty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "instrument": self.instrument,
            "summary": self.summary,
            "market_context": self.market_context,
            "risk_factors": self.risk_factors,
            "recommendation": self.recommendation,
        }


@dataclass
class AnomalyReport:
    """Structured output from the anomaly identification stage."""

    instrument: str
    anomalies_found: bool
    anomaly_types: list[str]  # e.g. "volatility_spike", "score_conflict"
    description: str  # plain-language description of the anomaly
    severity: str  # "low", "medium", "high"

    def __post_init__(self) -> None:
        if self.severity not in {"low", "medium", "high"}:
            raise ValueError("invalid anomaly severity")
        if self.anomalies_found != bool(self.anomaly_types):
            raise ValueError("anomaly flag and types disagree")
        if not self.description.strip():
            raise ValueError("anomaly description must be nonempty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "instrument": self.instrument,
            "anomalies_found": self.anomalies_found,
            "anomaly_types": self.anomaly_types,
            "description": self.description,
            "severity": self.severity,
        }


@dataclass
class CoherenceReview:
    """A directional-agreement summary, not market coherence proof."""

    universe_size: int
    directional_signals: int
    majority_direction: str  # "long", "short", or "none"
    agreement_ratio: float  # majority share among directional signals
    assessment: str

    def __post_init__(self) -> None:
        if (
            self.universe_size < 0
            or not 0 <= self.directional_signals <= self.universe_size
        ):
            raise ValueError("invalid directional signal counts")
        if self.majority_direction not in {"long", "short", "none"}:
            raise ValueError("invalid majority direction")
        if (
            not math.isfinite(self.agreement_ratio)
            or not 0.0 <= self.agreement_ratio <= 1.0
        ):
            raise ValueError("agreement_ratio must be finite and bounded")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "universe_size": self.universe_size,
            "directional_signals": self.directional_signals,
            "majority_direction": self.majority_direction,
            "agreement_ratio": self.agreement_ratio,
            "assessment": self.assessment,
        }


@dataclass
class ReviewRecord:
    """Aggregated structured output from all review stages."""

    interpretations: list[Interpretation] = field(default_factory=list)
    rationales: list[Rationale] = field(default_factory=list)
    anomalies: list[AnomalyReport] = field(default_factory=list)
    coherence: CoherenceReview | None = None
    final_state: str = "INIT"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return {
            "interpretations": [i.to_dict() for i in self.interpretations],
            "rationales": [r.to_dict() for r in self.rationales],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "coherence": self.coherence.to_dict()
            if self.coherence
            else None,
            "final_state": self.final_state,
        }


# ------------------------------------------------------------------
# Review state machine
# ------------------------------------------------------------------
class ReviewState(Enum):
    """States the LLM review workflow passes through."""

    INIT = "INIT"
    INTERPRETING = "INTERPRETING"
    RATIONALE = "RATIONALE"
    ANOMALY = "ANOMALY"
    COHERENCE = "COHERENCE"
    DONE = "DONE"


# ------------------------------------------------------------------
# Mock LLM client: deterministic structured outputs without API calls
# ------------------------------------------------------------------
class MockLLMClient:
    """Deterministic mock that produces structured outputs.

    The mock generates interpretation, rationale, anomaly, and
    coherence outputs from the analytical signal's features, without
    calling the OpenAI API. This keeps the workflow exercisable
    without credentials and makes the review pipeline reproducible.
    """

    def __init__(self) -> None:
        self._call_count = 0

    def interpret(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> Interpretation:
        """Produce a deterministic interpretation of one signal."""
        self._call_count += 1
        key_features = []
        if abs(features["momentum_z"]) > 1.0:
            key_features.append("strong momentum z-score")
        if features["rsi"] > 70 or features["rsi"] < 30:
            key_features.append("RSI in extreme zone")
        if features["volatility"] > 0.15:
            key_features.append("elevated volatility")
        if not key_features:
            key_features.append("moderate momentum and volatility")
        return Interpretation(
            instrument=signal.instrument,
            direction_assessment=signal.direction,
            score_reading=f"score {signal.score:.2f} indicates "
            f"{'strong' if signal.score > 0.7 else 'moderate'} "
            f"signal strength",
            stability_reading=f"stability proxy {signal.confidence:.2f} "
            f"shows {'consistent' if signal.confidence > 0.6 else 'variable'} "
            f"direction across the sampled sub-windows",
            key_features=key_features,
        )

    def rationale(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> Rationale:
        """Produce a deterministic rationale for one signal."""
        self._call_count += 1
        if signal.direction == "neutral":
            summary = (
                f"{signal.instrument} is neutral: momentum within "
                f"the neutral band"
            )
            recommendation = "hold"
        elif signal.score > 0.6 and signal.confidence > 0.6:
            summary = (
                f"{signal.instrument} {signal.direction} signal with "
                f"score {signal.score:.2f} and stability proxy "
                f"{signal.confidence:.2f}"
            )
            recommendation = "review"
        elif signal.score > 0.6 and signal.confidence <= 0.6:
            summary = (
                f"{signal.instrument} {signal.direction} signal is "
                f"strong but unstable"
            )
            recommendation = "escalate"
        else:
            summary = (
                f"{signal.instrument} {signal.direction} signal is "
                f"weak (score {signal.score:.2f})"
            )
            recommendation = "watch"

        risk_factors = []
        if features["volatility"] > 0.15:
            risk_factors.append("high volatility reduces reliability")
        if signal.confidence < 0.6:
            risk_factors.append("low sub-window agreement suggests instability")
        if 45 < features["rsi"] < 55:
            risk_factors.append("RSI near neutral weakens direction")
        if not risk_factors:
            risk_factors.append("no significant risk factors detected")

        return Rationale(
            instrument=signal.instrument,
            summary=summary,
            market_context=f"momentum z={features['momentum_z']:.2f}, "
            f"RSI {features['rsi']:.0f}, vol {features['volatility']:.3f}",
            risk_factors=risk_factors,
            recommendation=recommendation,
        )

    def anomaly(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> AnomalyReport:
        """Flag anomalies the analytics surface for one signal."""
        self._call_count += 1
        anomaly_types: list[str] = []
        desc_parts: list[str] = []

        # Score-stability conflict
        if signal.score > 0.6 and signal.confidence < 0.4:
            anomaly_types.append("score_conflict")
            desc_parts.append(
                "high score with low sub-window agreement needs review"
            )

        # Volatility spike
        if features["volatility"] > 0.20:
            anomaly_types.append("volatility_spike")
            desc_parts.append(
                f"volatility {features['volatility']:.3f} is elevated"
            )

        # RSI extreme without directional signal
        if signal.direction == "neutral" and (
            features["rsi"] > 75 or features["rsi"] < 25
        ):
            anomaly_types.append("rsi_divergence")
            desc_parts.append(
                f"RSI {features['rsi']:.0f} extreme but signal neutral"
            )

        if not anomaly_types:
            return AnomalyReport(
                instrument=signal.instrument,
                anomalies_found=False,
                anomaly_types=[],
                description="no anomalies detected",
                severity="low",
            )

        severity = "high" if len(anomaly_types) >= 2 else "medium"
        return AnomalyReport(
            instrument=signal.instrument,
            anomalies_found=True,
            anomaly_types=anomaly_types,
            description="; ".join(desc_parts),
            severity=severity,
        )

    def coherence(
        self, reports: list[AnalyticalReport],
    ) -> CoherenceReview:
        """Review coherence of signals across the instrument universe."""
        self._call_count += 1
        directional = [
            r for r in reports if r.signal.direction != "neutral"
        ]
        longs = sum(
            1 for r in directional if r.signal.direction == "long"
        )
        shorts = sum(
            1 for r in directional if r.signal.direction == "short"
        )
        total = len(directional)
        if total == 0:
            agreement_ratio = 0.0
            majority_direction = "none"
            assessment = "all instruments are neutral"
        else:
            majority = max(longs, shorts)
            agreement_ratio = round(majority / total, 4)
            majority_direction = "long" if longs >= shorts else "short"
            if agreement_ratio > 0.7:
                assessment = (
                    f"high directional agreement: {majority}/{total} "
                    f"signals are {majority_direction}"
                )
            elif agreement_ratio > 0.5:
                assessment = (
                    f"moderate directional agreement: {majority}/{total} "
                    f"signals are {majority_direction}"
                )
            else:
                assessment = (
                    f"directions are evenly split "
                    f"({longs} long, {shorts} short)"
                )
        return CoherenceReview(
            universe_size=len(reports),
            directional_signals=total,
            majority_direction=majority_direction,
            agreement_ratio=agreement_ratio,
            assessment=assessment,
        )


# ------------------------------------------------------------------
# Live LLM client: OpenAI Responses API with structured outputs
# ------------------------------------------------------------------
class LiveLLMClient:
    """Live LLM client using the OpenAI Responses API.

    The client uses structured outputs to enforce the schema for each
    review stage. When the API key is unavailable or a call fails, the
    client raises so the workflow can handle the error rather than
    silently producing mock data.
    """

    def __init__(self, model: str = MODEL) -> None:
        from openai import OpenAI  # imported lazily

        self._client = OpenAI()
        self._model = model

    def _call(
        self, instructions: str, payload: dict[str, Any],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Call the Responses API with a structured output schema."""
        resp = self._client.responses.create(
            model=self._model,
            instructions=instructions,
            input=json.dumps(payload),
            text_format={
                "type": "json_schema",
                "name": schema["name"],
                "schema": schema["schema"],
                "strict": True,
            },
        )
        if getattr(resp, "status", None) != "completed":
            raise RuntimeError(
                f"review response did not complete: {getattr(resp, 'status', None)}"
            )
        output_text = getattr(resp, "output_text", "")
        if not output_text or not output_text.strip():
            raise RuntimeError("review response contained no structured output")
        result = json.loads(output_text)
        if not isinstance(result, dict):
            raise ValueError("structured review output must be an object")
        return result

    @staticmethod
    def _signal_payload(
        signal: AnalyticalSignal, features: dict[str, float],
    ) -> dict[str, Any]:
        """Return the bounded analytical payload supplied to a stage."""
        return {
            "instrument": signal.instrument,
            "direction": signal.direction,
            "score": signal.score,
            "stability_proxy": signal.confidence,
            "features": {k: round(v, 4) for k, v in features.items()},
        }

    def interpret(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> Interpretation:
        """Call the LLM to interpret one analytical signal."""
        schema = {
            "name": "interpretation",
            "schema": {
                "type": "object",
                "properties": {
                    "direction_assessment": {
                        "type": "string",
                        "enum": ["long", "short", "neutral"],
                    },
                    "score_reading": {"type": "string"},
                    "stability_reading": {"type": "string"},
                    "key_features": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "direction_assessment",
                    "score_reading",
                    "stability_reading",
                    "key_features",
                ],
                "additionalProperties": False,
            },
        }
        instructions = (
            "You are a diagnostics interpreter for a trading-signal "
            "system. Interpret the analytical signal and its features "
            "in plain language. Do not recompute any values. Return "
            "only the structured output."
        )
        payload = self._signal_payload(signal, features)
        result = self._call(instructions, payload, schema)
        return Interpretation(
            instrument=signal.instrument,
            direction_assessment=result["direction_assessment"],
            score_reading=result["score_reading"],
            stability_reading=result["stability_reading"],
            key_features=result["key_features"],
        )

    def rationale(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> Rationale:
        """Call the LLM for a non-authoritative explanatory rationale."""
        schema = {
            "name": "rationale",
            "schema": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "market_context": {"type": "string"},
                    "risk_factors": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "recommendation": {
                        "type": "string",
                        "enum": ["review", "watch", "hold", "escalate"],
                    },
                },
                "required": [
                    "summary",
                    "market_context",
                    "risk_factors",
                    "recommendation",
                ],
                "additionalProperties": False,
            },
        }
        result = self._call(
            "Explain the supplied diagnostics without changing or inventing "
            "values. The recommendation is operator context, never an action.",
            self._signal_payload(signal, features),
            schema,
        )
        return Rationale(instrument=signal.instrument, **result)

    def anomaly(
        self, signal: AnalyticalSignal, features: dict[str, float],
    ) -> AnomalyReport:
        """Call the LLM to narrate potential review conditions."""
        schema = {
            "name": "anomaly_report",
            "schema": {
                "type": "object",
                "properties": {
                    "anomalies_found": {"type": "boolean"},
                    "anomaly_types": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "description": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                },
                "required": [
                    "anomalies_found",
                    "anomaly_types",
                    "description",
                    "severity",
                ],
                "additionalProperties": False,
            },
        }
        result = self._call(
            "Narrate review conditions visible in the supplied diagnostics. "
            "Do not claim to detect facts outside the payload.",
            self._signal_payload(signal, features),
            schema,
        )
        return AnomalyReport(instrument=signal.instrument, **result)

    def coherence(
        self, reports: list[AnalyticalReport],
    ) -> CoherenceReview:
        """Call the LLM to describe a deterministic agreement summary."""
        summary = MockLLMClient().coherence(reports)
        schema = {
            "name": "directional_agreement_review",
            "schema": {
                "type": "object",
                "properties": {"assessment": {"type": "string"}},
                "required": ["assessment"],
                "additionalProperties": False,
            },
        }
        payload = summary.to_dict()
        result = self._call(
            "Explain the supplied directional-agreement summary. Do not "
            "describe it as market coherence or a trading gate.",
            payload,
            schema,
        )
        summary.assessment = result["assessment"]
        return summary


# ------------------------------------------------------------------
# LLM review workflow: stateful handoff across stages
# ------------------------------------------------------------------
class LLMReviewWorkflow:
    """In-memory LLM review workflow with explicit stage handoffs.

    The workflow receives analytical reports from the deterministic
    core and passes them through four review stages: interpretation,
    rationale, anomaly identification, and coherence review. Each
    stage produces a validated structured output, and the state
    machine records the stage order for inspection. This class does
    not persist checkpoints and therefore does not promise process
    recovery. The caller supplies isolated copies of analytical data.
    """

    def __init__(
        self, client: MockLLMClient | LiveLLMClient | None = None,
    ) -> None:
        self._client = client or MockLLMClient()
        self._state = ReviewState.INIT
        self._record = ReviewRecord()
        self._transition_log: list[dict[str, str]] = []

    @property
    def state(self) -> ReviewState:
        """Return the current workflow state."""
        return self._state

    @property
    def record(self) -> ReviewRecord:
        """Return the accumulated review record."""
        return self._record

    def _transition(self, new_state: ReviewState) -> None:
        """Log and apply a state transition."""
        old = self._state.name
        self._state = new_state
        self._transition_log.append(
            {"from": old, "to": new_state.name}
        )

    def run(
        self, reports: list[AnalyticalReport],
    ) -> ReviewRecord:
        """Execute the full review pipeline across all stages."""
        if self._state is not ReviewState.INIT:
            raise RuntimeError("a review workflow instance can run only once")
        self._transition(ReviewState.INTERPRETING)
        self._stage_interpret(reports)

        self._transition(ReviewState.RATIONALE)
        self._stage_rationale(reports)

        self._transition(ReviewState.ANOMALY)
        self._stage_anomaly(reports)

        self._transition(ReviewState.COHERENCE)
        self._stage_coherence(reports)

        self._transition(ReviewState.DONE)
        self._record.final_state = self._state.name
        return self._record

    def _stage_interpret(
        self, reports: list[AnalyticalReport],
    ) -> None:
        """Stage 1: interpret diagnostics for each instrument."""
        for r in reports:
            interp = self._client.interpret(
                r.signal, r.features
            )
            self._record.interpretations.append(interp)

    def _stage_rationale(
        self, reports: list[AnalyticalReport],
    ) -> None:
        """Stage 2: generate a rationale for each instrument."""
        for r in reports:
            rat = self._client.rationale(r.signal, r.features)
            self._record.rationales.append(rat)

    def _stage_anomaly(
        self, reports: list[AnalyticalReport],
    ) -> None:
        """Stage 3: identify anomalies the analytics surface."""
        for r in reports:
            anom = self._client.anomaly(r.signal, r.features)
            self._record.anomalies.append(anom)

    def _stage_coherence(
        self, reports: list[AnalyticalReport],
    ) -> None:
        """Stage 4: review signal coherence across the universe."""
        self._record.coherence = self._client.coherence(reports)

    def transition_log(self) -> list[dict[str, str]]:
        """Return the ordered list of state transitions for audit."""
        return list(self._transition_log)


# ------------------------------------------------------------------
# Read-only handoff: analytics to LLM review
# ------------------------------------------------------------------
def handoff_to_review(
    reports: list[AnalyticalReport],
    use_live: bool = USE_LIVE_API,
) -> LLMReviewWorkflow:
    """Hand off analytical reports to the LLM review workflow.

    This function is the single handoff point between the
    deterministic analytical core and the LLM review layer. The
    reports are deep-copied at the boundary. Review stages receive
    only those isolated copies, so mutations cannot write back to the
    caller's analytical objects.
    """
    if use_live:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for live review")
        client: MockLLMClient | LiveLLMClient = LiveLLMClient()
    else:
        client = MockLLMClient()
    workflow = LLMReviewWorkflow(client=client)
    workflow.run(copy.deepcopy(reports))
    return workflow


# ------------------------------------------------------------------
# Demonstration
# ------------------------------------------------------------------
def main() -> None:
    """Run the LLM review workflow on the analytical core output."""
    print("Chapter 27 - LLM Review Workflow (mock mode)")
    print("=" * 64)
    print(f"model         : {MODEL} (mock mode, no API calls)")
    print(f"review states : {' -> '.join(REVIEW_STATES)}")
    print()

    # Step 1: run the deterministic analytical core
    print("Step 1: Running deterministic analytical core (Ch. 26)...")
    reports = run_analytical_core()
    for r in reports:
        print(f"  {r.summary()}")
    print()

    # Step 2: hand off to the LLM review workflow
    print("Step 2: Handing off to LLM review workflow...")
    workflow = handoff_to_review(reports, use_live=False)
    print(f"  initial state : {ReviewState.INIT.name}")
    print(f"  final state   : {workflow.state.name}")
    print()

    # Step 3: display transition log
    print("Step 3: State transition log (audit trail):")
    for t in workflow.transition_log():
        print(f"  {t['from']:>14} -> {t['to']}")
    print()

    # Step 4: display structured outputs
    record = workflow.record
    print("Step 4: Structured outputs from review stages:")
    print()
    print("  Interpretations (first 3):")
    for interp in record.interpretations[:3]:
        print(f"    {interp.instrument}: {interp.direction_assessment}")
        print(f"      {interp.score_reading}")
        print(f"      features: {', '.join(interp.key_features)}")
    print()
    print("  Rationales (first 3):")
    for rat in record.rationales[:3]:
        print(f"    {rat.instrument}: {rat.recommendation}")
        print(f"      {rat.summary}")
        if rat.risk_factors:
            print(f"      risks: {', '.join(rat.risk_factors)}")
    print()
    print("  Anomaly reports (anomalies only):")
    found = [a for a in record.anomalies if a.anomalies_found]
    if found:
        for a in found:
            print(f"    {a.instrument}: {a.severity} - {a.description}")
    else:
        print("    no anomalies detected across the universe")
    print()
    if record.coherence:
        print("  Directional-agreement review:")
        print(f"    {record.coherence.assessment}")
        print(f"    ratio: {record.coherence.agreement_ratio:.2f}")
    print()

    # Step 5: verify the responsibility boundary
    print("Step 5: Responsibility boundary verification:")
    print("  - analytical core: deterministic, no LLM calls")
    print("  - LLM review layer: interpretation only, no writeback")
    print("  - handoff: one-directional (core -> review)")
    print("  - structured outputs: schema-constrained and locally validated")
    print("  - state machine: in-memory stage-order record")
    print()

    # Step 6: serialize the review record to JSON
    print("Step 6: Review record (JSON, first 500 chars):")
    record_json = json.dumps(record.to_dict(), indent=2)
    print(record_json[:500])
    if len(record_json) > 500:
        print(f"  ... ({len(record_json)} chars total)")
    print()

    print("LLM review workflow verified:")
    print("  - LLM interprets diagnostics without recomputing them")
    print("  - rationales are generated separate from the score")
    print("  - anomalies are flagged from the analytics output")
    print("  - directional agreement is summarized, not treated as a gate")
    print("  - successful outputs pass local validation")
    print("  - the handoff isolates caller-owned analytical objects")


if __name__ == "__main__":
    main()
