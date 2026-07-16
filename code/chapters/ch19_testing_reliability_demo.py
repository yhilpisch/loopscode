"""The AI Engineering Stack.
Chapter 19 - Testing and Reliability Engineering.

Demonstrates the testing patterns this chapter develops for an LLM
workflow: a small state machine with a model-driven generator and a
separated evaluator, a schema and tool contract, mocked model
responses, a recorded fixture, tolerance-based assertions, retry and
idempotency behavior, fault injection, a live-API tier that stays
off by default, and a reliability budget that turns a red tier into
a stop signal. The script runs in sketch mode by default and prints
the test-tier summary, the verdicts, and the budget status without
making API calls. Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set
to exercise a model-backed generator through the same path.

Run from the project root:

    python code/chapters/ch19_testing_reliability_demo.py

The companion pytest module test_ch19_reliability.py imports the
classes below and exercises the deterministic, mocked, schema,
state-transition, idempotency, retry, fault-injection, and budget
tiers. Run it with:

    python -m pytest code/chapters/test_ch19_reliability.py -q

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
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
# Schemas: the hard-coded shapes the workflow emits and consumes
# ------------------------------------------------------------------
class Status(Enum):
    """Terminal status for one harness run."""

    DONE = "done"
    FAILED = "failed"
    RETRY = "retry"


class Phase(Enum):
    """Workflow state-machine phases."""

    INIT = "init"
    GENERATE = "generate"
    EVALUATE = "evaluate"
    FINALIZE = "finalize"


CLAIM_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["topic", "claims", "confidence"],
    "properties": {
        "topic": {"type": "string", "minLength": 1},
        "claims": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}


def validate_against_schema(payload: dict[str, Any],
                            schema: dict[str, Any]) -> list[str]:
    """Return a list of schema violations, empty when the payload is valid.

    The checker is deliberately small and dependency-free so the test
    tier runs without jsonschema installed; it covers the keys, types,
    and bounds the chapter's contract depends on.
    """
    errors: list[str] = []
    for key in schema.get("required", []):
        if key not in payload:
            errors.append(f"missing required key: {key}")
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        for key in sorted(set(payload) - set(props)):
            errors.append(f"unexpected key: {key}")
    for key, spec in props.items():
        if key not in payload:
            continue
        value = payload[key]
        typ = spec.get("type")
        type_ok = (
            (typ == "object" and isinstance(value, dict))
            or (typ == "array" and isinstance(value, list))
            or (typ == "string" and isinstance(value, str))
            or (
                typ == "number"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            )
        )
        if not type_ok:
            errors.append(f"{key}: expected {typ}, got {type(value)}")
            continue
        if typ == "string" and "minLength" in spec:
            if len(value) < spec["minLength"]:
                errors.append(f"{key}: shorter than {spec['minLength']}")
        if typ == "array":
            if "minItems" in spec and len(value) < spec["minItems"]:
                errors.append(f"{key}: fewer than {spec['minItems']} items")
            item_spec = spec.get("items", {})
            if "minLength" in item_spec:
                for item in value:
                    if not isinstance(item, str):
                        errors.append(f"{key}: non-string item")
                    elif len(item) < item_spec["minLength"]:
                        errors.append(f"{key}: item too short")
        if typ == "number":
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"{key}: below minimum {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"{key}: above maximum {spec['maximum']}")
    return errors


# ------------------------------------------------------------------
# Tool contract: a governed interface the workflow may call
# ------------------------------------------------------------------
class ToolContract(Protocol):
    """Minimal contract every governed tool must satisfy."""

    name: str

    def call(self, payload: dict[str, Any]) -> dict[str, Any]: ...


class CacheTool:
    """A side-effecting tool that is safe to retry only if idempotent.

    The tool records every call so tests can assert idempotency: an
    idempotent call with the same payload twice produces one stored
    value and two recorded attempts, not two stored values.
    """

    def __init__(self) -> None:
        self.name = "cache"
        self.store: dict[str, dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        key = payload["key"]
        self.calls.append(deepcopy(payload))
        if key not in self.store:
            self.store[key] = deepcopy(payload["value"])
        elif self.store[key] != payload["value"]:
            raise ValueError("idempotency key reused with different value")
        return {"key": key, "value": deepcopy(self.store[key])}


# ------------------------------------------------------------------
# Model interface: real client, mock, or recorded fixture
# ------------------------------------------------------------------
class ModelClient(Protocol):
    """A callable that turns a prompt into a structured payload."""

    def complete(self, prompt: str) -> dict[str, Any]: ...


class MockModel:
    """Deterministic stand-in for the Responses API.

    Tests inject this client to make the workflow around the generator
    reproducible
    without network access, latency, or token cost.
    """

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.recorded_prompts: list[str] = []

    def complete(self, prompt: str) -> dict[str, Any]:
        self.recorded_prompts.append(prompt)
        return json.loads(json.dumps(self.response))


class FaultyModel:
    """A model client that fails a set number of times then succeeds.

    Retry tests use this client to assert that the harness retries
    transient failures and gives up after the attempt budget.
    """

    def __init__(self, final: dict[str, Any], fail_n: int,
                 exc: Exception | None = None) -> None:
        self.final = final
        self.fail_n = fail_n
        self.exc = exc or TransientModelError("transient model failure")
        self.attempts = 0

    def complete(self, prompt: str) -> dict[str, Any]:
        self.attempts += 1
        if self.attempts <= self.fail_n:
            raise self.exc
        return json.loads(json.dumps(self.final))


class FixtureModel:
    """Replays a recorded response captured from a real API call.

    A fixture is a JSON document saved on disk. The replayed payload
    is byte-for-byte stable, so prompt-regression tests can compare
    against it without re-running the model.
    """

    def __init__(self, recorded: dict[str, Any]) -> None:
        self.recorded = recorded

    def complete(self, prompt: str) -> dict[str, Any]:
        return json.loads(json.dumps(self.recorded))


class TransientModelError(RuntimeError):
    """A retryable provider or transport failure in the teaching sketch."""


class LiveModel:
    """Small gated live client used only when RUN_LIVE is enabled."""

    def complete(self, prompt: str) -> dict[str, Any]:
        if client is None:
            raise RuntimeError("live client is not configured")
        response = client.responses.create(
            model=LIVE_MODEL,
            instructions=(
                "Return only a JSON object with topic, claims, and "
                "confidence fields."
            ),
            input=prompt,
        )
        if response.status != "completed" or not response.output_text:
            raise RuntimeError("live response did not complete")
        parsed = json.loads(response.output_text)
        if not isinstance(parsed, dict):
            raise ValueError("live response must be a JSON object")
        return parsed


def record_fixture(path: str, payload: dict[str, Any]) -> str:
    """Persist a model payload as a recorded fixture."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True, indent=2)
    return path


def load_fixture(path: str) -> dict[str, Any]:
    """Load a recorded fixture from disk."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------
# Run state, evaluator, and harness
# ------------------------------------------------------------------
@dataclass
class RunState:
    """State carried by one harness run."""

    run_id: str
    phase: Phase = Phase.INIT
    attempts: int = 0
    max_attempts: int = 3
    output: dict[str, Any] | None = None
    finalized: bool = False

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")


class Evaluator:
    """Separated evaluator that checks schema and content constraints.

    The evaluator is deliberately independent of the generator so a
    test can swap generators without changing the verdict logic.
    """

    def __init__(self, schema: dict[str, Any],
                 key_terms: set[str]) -> None:
        self.schema = schema
        self.key_terms = key_terms

    def evaluate(self, output: dict[str, Any]) -> Status:
        errors = validate_against_schema(output, self.schema)
        if errors:
            return Status.FAILED
        text = " ".join(output.get("claims", [])).lower()
        if self.key_terms and not any(
            term in text for term in self.key_terms
        ):
            return Status.RETRY
        return Status.DONE


@dataclass
class Harness:
    """Bounded execution environment for one run.

    The harness owns the attempt budget, the phase transitions, and
    the deterministic gates. The generator is the model-driven
    component; the evaluator is the separated component. The harness
    never asks the generator whether the output is good.
    """

    generator: ModelClient
    evaluator: Evaluator
    tool: ToolContract | None = None
    sleep: Callable[[float], None] = time.sleep
    base_backoff: float = 0.01

    def run(self, state: RunState) -> Status:
        """Drive one run from init to a terminal status."""
        state.phase = Phase.GENERATE
        while state.attempts < state.max_attempts:
            state.attempts += 1  # count before the call
            try:
                state.output = self.generator.complete("extract claims")
            except TransientModelError:
                state.phase = Phase.EVALUATE
                if state.attempts < state.max_attempts:
                    self.sleep(self.base_backoff * state.attempts)
                    continue
                return Status.FAILED
            except Exception:
                state.phase = Phase.EVALUATE
                return Status.FAILED
            verdict = self.evaluator.evaluate(state.output)
            state.phase = Phase.EVALUATE
            if verdict == Status.DONE:
                state.phase = Phase.FINALIZE
                state.finalized = True
                if self.tool is not None:
                    self.tool.call({
                        "key": state.run_id,
                        "value": state.output,
                    })
                return Status.DONE
            if verdict == Status.RETRY:
                continue
            return Status.FAILED
        return Status.FAILED  # attempt budget exhausted


# ------------------------------------------------------------------
# Reliability budget: turns a red tier into a stop signal
# ------------------------------------------------------------------
@dataclass
class ReliabilityBudget:
    """Hard-coded failure thresholds, quotas, and stop gates.

    The budget aggregates per-tier outcomes and reports whether the
    workflow may continue. A tier that breaches its threshold flips
    the budget to stop, which is the signal the autonomous loop must
    respect before the next iteration.
    """

    failure_thresholds: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(value <= 0 for value in self.failure_thresholds.values()):
            raise ValueError("failure thresholds must be positive")

    def record(self, tier: str, ok: bool) -> None:
        self.counts[tier] = self.counts.get(tier, 0) + (0 if ok else 1)

    @property
    def stop(self) -> bool:
        """True when any tier has breached its failure threshold."""
        for tier, threshold in self.failure_thresholds.items():
            if self.counts.get(tier, 0) >= threshold:
                return True
        return False

    def report(self) -> dict[str, Any]:
        return {
            "counts": dict(self.counts),
            "thresholds": dict(self.failure_thresholds),
            "stop": self.stop,
        }


# ------------------------------------------------------------------
# Demo entry point
# ------------------------------------------------------------------
def build_demo_response() -> dict[str, Any]:
    """A valid payload the mock and fixture clients return."""
    return {
        "topic": "evaluation",
        "claims": [
            "Deterministic checks run first.",
            "Judges are bounded by anchored descriptors.",
        ],
        "confidence": 0.82,
    }


def run_demo() -> dict[str, Any]:
    """Run the sketch-mode demonstration of every test tier."""
    evaluator = Evaluator(
        schema=CLAIM_SCHEMA,
        key_terms={"deterministic"},
    )
    results: dict[str, str] = {}

    # Tier 1 + 2: deterministic unit path with a mocked model.
    mock = MockModel(build_demo_response())
    state = RunState(run_id="run-mock")
    harness = Harness(generator=mock, evaluator=evaluator)
    results["mocked"] = harness.run(state).value

    # Tier 2: recorded fixture replay.
    fixture_payload = build_demo_response()
    fixture = FixtureModel(fixture_payload)
    state_f = RunState(run_id="run-fixture")
    harness_f = Harness(generator=fixture, evaluator=evaluator)
    results["fixture"] = harness_f.run(state_f).value

    # Tier 5: retry behavior against a transiently failing model.
    faulty = FaultyModel(build_demo_response(), fail_n=1)
    state_r = RunState(run_id="run-retry", max_attempts=3)
    harness_r = Harness(generator=faulty, evaluator=evaluator)
    results["retry"] = harness_r.run(state_r).value

    # Tier 5: attempt budget exhausted against a persistently failing model.
    dead = FaultyModel(build_demo_response(), fail_n=10)
    state_d = RunState(run_id="run-dead", max_attempts=2)
    harness_d = Harness(generator=dead, evaluator=evaluator)
    results["exhausted"] = harness_d.run(state_d).value

    # Tier 6: fault injection through a schema-invalid payload.
    bad_model = MockModel({"topic": "", "claims": [], "confidence": 2.0})
    state_b = RunState(run_id="run-bad")
    harness_b = Harness(generator=bad_model, evaluator=evaluator)
    results["fault_injection"] = harness_b.run(state_b).value

    if RUN_LIVE:
        live_state = RunState(run_id="run-live")
        live_harness = Harness(generator=LiveModel(), evaluator=evaluator)
        results["live"] = live_harness.run(live_state).value

    # Reliability budget: the retry and fault tiers each fail once.
    budget = ReliabilityBudget(
        failure_thresholds={"retry": 3, "fault_injection": 2},
    )
    budget.record("mocked", results["mocked"] == "done")
    budget.record("fixture", results["fixture"] == "done")
    budget.record("retry", results["retry"] == "done")
    budget.record("fault_injection", results["fault_injection"] == "done")

    return {
        "tiers": results,
        "budget": budget.report(),
        "schema_valid": validate_against_schema(
            build_demo_response(), CLAIM_SCHEMA
        )
        == [],
    }


def main() -> None:
    data = run_demo()
    print("Chapter 19 - Testing and Reliability Engineering (sketch mode)")
    print()
    print("Test-tier outcomes:")
    for tier, status in data["tiers"].items():
        print(f"  {tier:<16} -> {status}")
    print()
    print("Reliability budget:")
    report = data["budget"]
    print(f"  counts     : {report['counts']}")
    print(f"  thresholds : {report['thresholds']}")
    print(f"  stop       : {report['stop']}")
    print()
    print(f"schema valid : {data['schema_valid']}")


if __name__ == "__main__":
    main()
