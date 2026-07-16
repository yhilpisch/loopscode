"""The AI Engineering Stack.
Chapter 17 - Observability for LLM Systems.

Demonstrates a minimal observability layer around a single-run
harness: structured logs, a trace of spans, metrics, run histories,
tool-call visibility, state-transition visibility, prompt and context
inspection, cost observability, and an append-only hash-chained
audit trail. The script runs in sketch mode by default and prints
the logs, the trace, the metrics, the run histories, the tool-call
records, the state-transition records, the prompt and context
records, the cost ledger, and the audit chain without making API
calls. Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to
exercise a model-backed run through the same instrumentation.

Run from the project root:

    python code/chapters/ch17_observability_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

LIVE_MODEL = "gpt-5-nano"
client = OpenAI() if RUN_LIVE else None


# ------------------------------------------------------------------
# Schemas: the hard-coded shapes the observability layer emits
# ------------------------------------------------------------------
class EventType(Enum):
    """One discrete event in the log stream."""

    RUN_STARTED = "run_started"
    STATE_ENTERED = "state_entered"
    STATE_LEFT = "state_left"
    SPAN_OPENED = "span_opened"
    SPAN_CLOSED = "span_closed"
    TOOL_CALLED = "tool_called"
    TOOL_RETURNED = "tool_returned"
    MODEL_CALLED = "model_called"
    MODEL_RETURNED = "model_returned"
    EVALUATOR_VERDICT = "evaluator_verdict"
    RUN_FINISHED = "run_finished"


class Severity(Enum):
    """Log severity levels with discipline."""

    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class RunStatus(Enum):
    """Final status of one run."""

    PASSED = "passed"
    RETRIED = "retried"
    FAILED = "failed"
    ESCALATED = "escalated"


@dataclass(frozen=True)
class LogRecord:
    """One structured log line with a fixed schema."""

    run_id: str
    span_id: str
    ts: float
    event: str
    severity: str
    step: str
    payload: dict[str, Any]


@dataclass
class Span:
    """One step in a trace tree."""

    run_id: str
    span_id: str
    parent_id: str | None
    name: str
    start: float
    end: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    """One tool invocation captured at the tool boundary."""

    run_id: str
    span_id: str
    tool: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    status: str
    latency_ms: float


@dataclass
class StateTransition:
    """One orchestrator state change with its cause."""

    run_id: str
    ts: float
    source: str
    target: str
    event: str
    guard: str


@dataclass
class PromptRecord:
    """Verbatim capture of what was sent to the model."""

    run_id: str
    span_id: str
    model: str
    system_instruction: str
    developer_instruction: str
    user_message: str
    tool_definitions: list[dict[str, Any]]
    generation_params: dict[str, Any]
    context: dict[str, Any]


@dataclass
class CostRecord:
    """One model call's spend attributed to a run and a span."""

    run_id: str
    span_id: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    dollars: float


@dataclass
class RunHistory:
    """Durable record of one run, persisted beyond the run."""

    run_id: str
    started_at: float
    finished_at: float
    final_state: str
    status: str
    trace_id: str
    metrics: dict[str, Any]
    cost_dollars: float
    evaluator_verdict: str


# ------------------------------------------------------------------
# Sinks: append-only stores with hash-chained audit
# ------------------------------------------------------------------
class HashChainedStore:
    """Append-only store that chains record hashes for auditability.

    Each record carries the SHA-256 of the previous record's JSON,
    so a gap or a rewrite is detectable while a trusted chain anchor
    remains available. This in-memory sketch retains records for the
    process lifetime; production retention operates on immutable,
    access-controlled segments rather than retaining sensitive data
    forever.
    """

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []
        self._last_hash = "0" * 64

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        chained = dict(record)
        chained["seq"] = len(self._records)
        chained["prev_hash"] = self._last_hash
        serialized = json.dumps(chained, sort_keys=True)
        chained["hash"] = hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()
        self._records.append(chained)
        self._last_hash = chained["hash"]
        return chained

    def all(self) -> list[dict[str, Any]]:
        return list(self._records)

    def verify(self) -> bool:
        """Recompute the chain to detect tampering or gaps."""
        prev = "0" * 64
        for rec in self._records:
            if rec["prev_hash"] != prev:
                return False
            check = {k: rec[k] for k in rec if k != "hash"}
            serialized = json.dumps(check, sort_keys=True)
            digest = hashlib.sha256(
                serialized.encode("utf-8")
            ).hexdigest()
            if digest != rec["hash"]:
                return False
            prev = rec["hash"]
        return True


# ------------------------------------------------------------------
# The observability layer: hard-coded taps around the harness
# ------------------------------------------------------------------
class ObservabilityLayer:
    """Read-only boundary that taps the harness without changing it.

    Owns the log store, the trace, the metrics, the tool-call records,
    the state-transition records, the prompt records, the cost
    ledger, the run history, and the audit trail. The model decides
    what to generate; this layer records what happened, what it cost,
    and what the model saw.
    """

    def __init__(self) -> None:
        self.logs: list[LogRecord] = []
        self.spans: list[Span] = []
        self.tool_calls: list[ToolCallRecord] = []
        self.transitions: list[StateTransition] = []
        self.prompts: list[PromptRecord] = []
        self.costs: list[CostRecord] = []
        self.runs: list[RunHistory] = []
        self.audit = HashChainedStore()
        self._span_stacks: dict[str, list[Span]] = {}

    def log(
        self,
        run_id: str,
        span_id: str,
        event: EventType,
        severity: Severity,
        step: str,
        payload: dict[str, Any] | None = None,
    ) -> LogRecord:
        """Emit one structured log line and chain it to the audit trail."""
        record = LogRecord(
            run_id=run_id,
            span_id=span_id,
            ts=time.time(),
            event=event.value,
            severity=severity.value,
            step=step,
            payload=payload or {},
        )
        self.logs.append(record)
        self.audit.append(asdict(record))
        return record

    def open_span(
        self,
        run_id: str,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> Span:
        """Open a span at the harness boundary, not inside the model."""
        stack = self._span_stacks.setdefault(run_id, [])
        parent = stack[-1] if stack else None
        span = Span(
            run_id=run_id,
            span_id=uuid.uuid4().hex[:12],
            parent_id=parent.span_id if parent else None,
            name=name,
            start=time.time(),
            attributes=attributes or {},
        )
        self.spans.append(span)
        stack.append(span)
        self.log(
            run_id,
            span.span_id,
            EventType.SPAN_OPENED,
            Severity.INFO,
            name,
            {"parent_id": span.parent_id},
        )
        return span

    def close_span(self, run_id: str, span: Span) -> Span:
        """Close a span at the harness boundary."""
        stack = self._span_stacks.get(run_id, [])
        if span.run_id != run_id or not stack or stack[-1] is not span:
            raise ValueError("span must close in LIFO order within its run")
        span.end = time.time()
        stack.pop()
        self.log(
            run_id,
            span.span_id,
            EventType.SPAN_CLOSED,
            Severity.INFO,
            span.name,
            {"duration_ms": (span.end - span.start) * 1000},
        )
        return span

    def record_transition(
        self,
        run_id: str,
        source: str,
        target: str,
        event: str,
        guard: str,
    ) -> StateTransition:
        """Record one orchestrator state change with its cause."""
        record = StateTransition(
            run_id=run_id,
            ts=time.time(),
            source=source,
            target=target,
            event=event,
            guard=guard,
        )
        self.transitions.append(record)
        self.audit.append(asdict(record))
        self.log(
            run_id,
            self._span_stacks[run_id][-1].span_id
            if self._span_stacks.get(run_id) else "",
            EventType.STATE_ENTERED,
            Severity.INFO,
            target,
            {"source": source, "event": event, "guard": guard},
        )
        return record

    def record_tool_call(
        self,
        run_id: str,
        span_id: str,
        tool: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        status: str,
        latency_ms: float,
        secret_fields: set[str] | None = None,
    ) -> ToolCallRecord:
        """Capture one tool call at the tool boundary with redaction."""
        redacted_args = self._redact(arguments, secret_fields or set())
        redacted_result = self._redact(result, secret_fields or set())
        record = ToolCallRecord(
            run_id=run_id,
            span_id=span_id,
            tool=tool,
            arguments=redacted_args,
            result=redacted_result,
            status=status,
            latency_ms=latency_ms,
        )
        self.tool_calls.append(record)
        self.audit.append(asdict(record))
        self.log(
            run_id,
            span_id,
            EventType.TOOL_RETURNED,
            Severity.INFO,
            tool,
            {"status": status, "latency_ms": latency_ms},
        )
        return record

    @staticmethod
    def _redact(obj: Any, secret_fields: set[str]) -> Any:
        """Redact by field name, not by value, using the schema marker."""
        if isinstance(obj, dict):
            return {
                key: "[REDACTED]"
                if key in secret_fields
                else ObservabilityLayer._redact(value, secret_fields)
                for key, value in obj.items()
            }
        if isinstance(obj, list):
            return [
                ObservabilityLayer._redact(value, secret_fields)
                for value in obj
            ]
        return obj

    def record_prompt(
        self,
        run_id: str,
        span_id: str,
        model: str,
        system_instruction: str,
        developer_instruction: str,
        user_message: str,
        tool_definitions: list[dict[str, Any]],
        generation_params: dict[str, Any],
        context: dict[str, Any],
        capture_content: bool = False,
        secret_context_fields: set[str] | None = None,
    ) -> PromptRecord:
        """Capture request content only when policy explicitly permits it."""
        stored_user = user_message if capture_content else "[CONTENT OMITTED]"
        stored_context = (
            self._redact(context, secret_context_fields or set())
            if capture_content else {"content_hash": self._content_hash(context)}
        )
        record = PromptRecord(
            run_id=run_id,
            span_id=span_id,
            model=model,
            system_instruction=system_instruction,
            developer_instruction=developer_instruction,
            user_message=stored_user,
            tool_definitions=tool_definitions,
            generation_params=generation_params,
            context=stored_context,
        )
        self.prompts.append(record)
        self.audit.append(asdict(record))
        return record

    @staticmethod
    def _content_hash(value: Any) -> str:
        serialized = json.dumps(value, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def record_cost(
        self,
        run_id: str,
        span_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        price_per_1k_in: float,
        price_per_1k_out: float,
        price_per_1k_cached: float | None = None,
    ) -> CostRecord:
        """Attribute one call's spend to the run and the span."""
        if min(input_tokens, output_tokens, cached_tokens) < 0:
            raise ValueError("token counts cannot be negative")
        if cached_tokens > input_tokens:
            raise ValueError("cached tokens cannot exceed input tokens")
        cached_price = (
            price_per_1k_in
            if price_per_1k_cached is None else price_per_1k_cached
        )
        dollars = (
            (input_tokens - cached_tokens) * price_per_1k_in
            + cached_tokens * cached_price
            + output_tokens * price_per_1k_out
        ) / 1000.0
        record = CostRecord(
            run_id=run_id,
            span_id=span_id,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            dollars=dollars,
        )
        self.costs.append(record)
        self.audit.append(asdict(record))
        return record

    def record_run(self, history: RunHistory) -> RunHistory:
        """Persist one run history, append-only, regardless of verdict."""
        self.runs.append(history)
        self.audit.append(asdict(history))
        return history

    def metrics_for_run(self, run_id: str) -> dict[str, Any]:
        """Derive the three metric families for one run."""
        run_costs = [c for c in self.costs if c.run_id == run_id]
        roots = [
            s for s in self.spans
            if s.run_id == run_id and s.parent_id is None and s.end is not None
        ]
        run_tools = [t for t in self.tool_calls if t.run_id == run_id]
        latency_ms = sum((s.end - s.start) * 1000 for s in roots)
        return {
            "run_id": run_id,
            "latency_ms": latency_ms,
            "tool_calls": len(run_tools),
            "input_tokens": sum(c.input_tokens for c in run_costs),
            "output_tokens": sum(c.output_tokens for c in run_costs),
            "cached_tokens": sum(c.cached_tokens for c in run_costs),
            "dollars": sum(c.dollars for c in run_costs),
        }


# ------------------------------------------------------------------
# A sketch harness: the bounded run the observability layer taps
# ------------------------------------------------------------------
def sketch_model_call(
    obs: ObservabilityLayer,
    run_id: str,
    parent_span: Span,
    context: dict[str, Any],
) -> dict[str, Any]:
    """Sketch one model call inside a span, with full instrumentation."""
    span = obs.open_span(run_id, "model_call", {"parent": parent_span.name})
    obs.log(
        run_id,
        span.span_id,
        EventType.MODEL_CALLED,
        Severity.INFO,
        "model_call",
        {"model": LIVE_MODEL if RUN_LIVE else "sketch-model"},
    )
    obs.record_prompt(
        run_id,
        span.span_id,
        model="sketch-model",
        system_instruction="You are a careful analyst.",
        developer_instruction="Return JSON with a summary field.",
        user_message="Summarize the provided analytics summary.",
        tool_definitions=[],
        generation_params={"temperature": 0.2, "max_output": 200},
        context=context,
        capture_content=True,  # synthetic content in this teaching sketch
    )
    start = time.time()
    if RUN_LIVE and client is not None:
        resp = client.responses.create(
            model=LIVE_MODEL,
            input="Summarize the provided analytics summary.",
            instructions="Return JSON with a summary field.",
        )
        if resp.status != "completed" or not resp.output_text:
            raise RuntimeError("model call did not complete with output")
        output_text = resp.output_text
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", 120) if usage else 120
        out_tok = getattr(usage, "output_tokens", 40) if usage else 40
    else:
        time.sleep(0.01)  # simulate call latency
        output_text = "Signals are mixed; no strong direction."
        in_tok, out_tok = 120, 40
    latency_ms = (time.time() - start) * 1000
    obs.record_cost(
        run_id,
        span.span_id,
        model="sketch-model",
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=0,
        price_per_1k_in=0.15,
        price_per_1k_out=0.60,
    )
    obs.log(
        run_id,
        span.span_id,
        EventType.MODEL_RETURNED,
        Severity.INFO,
        "model_call",
        {"latency_ms": latency_ms, "tokens": out_tok},
    )
    obs.close_span(run_id, span)
    return {"summary": output_text, "tokens": out_tok}


def sketch_tool_call(
    obs: ObservabilityLayer,
    run_id: str,
    parent_span: Span,
    tool: str,
    arguments: dict[str, Any],
    secret_fields: set[str],
) -> dict[str, Any]:
    """Sketch one tool call with full argument capture and redaction."""
    span = obs.open_span(run_id, f"tool:{tool}", {"parent": parent_span.name})
    obs.log(
        run_id,
        span.span_id,
        EventType.TOOL_CALLED,
        Severity.INFO,
        tool,
        {"args_keys": list(arguments.keys())},
    )
    start = time.time()
    time.sleep(0.005)  # simulate tool latency
    if tool == "search":
        result = {"hits": [{"id": "p-1", "score": 0.82, "text": "..."}]}
    else:
        result = {"ok": True}
    latency_ms = (time.time() - start) * 1000
    obs.record_tool_call(
        run_id,
        span.span_id,
        tool,
        arguments,
        result,
        status="ok",
        latency_ms=latency_ms,
        secret_fields=secret_fields,
    )
    obs.close_span(run_id, span)
    return result


def run_one_workflow(
    obs: ObservabilityLayer,
    run_label: str,
) -> RunHistory:
    """Run one orchestrated workflow pass under full instrumentation."""
    run_id = f"r-{uuid.uuid4().hex[:8]}"
    root = obs.open_span(run_id, "run", {"label": run_label})
    obs.log(
        run_id,
        root.span_id,
        EventType.RUN_STARTED,
        Severity.INFO,
        "run",
        {"label": run_label},
    )
    obs.record_transition(
        run_id, source="INIT", target="RETRIEVE", event="start",
        guard="entry",
    )
    ctx = {"analytics_summary": "momentum up, volatility rising"}
    obs.record_transition(
        run_id, source="RETRIEVE", target="MODEL_CALL",
        event="retrieval_done", guard="context_built",
    )
    sketch_tool_call(
        obs, run_id, root, "search",
        {"query": "momentum signal", "top_k": 3, "api_key": "sk-live"},
        secret_fields={"api_key"},
    )
    model_out = sketch_model_call(obs, run_id, root, ctx)
    obs.record_transition(
        run_id, source="MODEL_CALL", target="EVALUATE",
        event="model_done", guard="output_present",
    )
    verdict = "passed" if "summary" in model_out else "failed"
    obs.log(
        run_id,
        root.span_id,
        EventType.EVALUATOR_VERDICT,
        Severity.INFO if verdict == "passed" else Severity.WARN,
        "evaluator",
        {"verdict": verdict},
    )
    obs.record_transition(
        run_id, source="EVALUATE", target="DONE",
        event="evaluator_pass", guard="verdict=passed",
    )
    obs.close_span(run_id, root)
    metrics = obs.metrics_for_run(run_id)
    history = RunHistory(
        run_id=run_id,
        started_at=root.start,
        finished_at=root.end or time.time(),
        final_state="DONE",
        status=RunStatus.PASSED.value,
        trace_id=root.span_id,
        metrics=metrics,
        cost_dollars=metrics["dollars"],
        evaluator_verdict=verdict,
    )
    obs.record_run(history)
    obs.log(
        run_id,
        root.span_id,
        EventType.RUN_FINISHED,
        Severity.INFO,
        "run",
        {"status": history.status, "dollars": history.cost_dollars},
    )
    return history


# ------------------------------------------------------------------
# Main: run two workflows and render the dashboard and audit chain
# ------------------------------------------------------------------
def render_dashboard(obs: ObservabilityLayer) -> None:
    """Render the three metric families plus error-rate by state."""
    print("\n=== Dashboard (derived view) ===")
    print(f"{'run_id':<12} {'latency_ms':>10} {'tools':>6} "
          f"{'in_tok':>7} {'out_tok':>8} {'dollars':>8}")
    for run in obs.runs:
        m = run.metrics
        print(f"{run.run_id:<12} {m['latency_ms']:>10.1f} "
              f"{m['tool_calls']:>6} {m['input_tokens']:>7} "
              f"{m['output_tokens']:>8} {m['dollars']:>8.4f}")
    by_state: dict[str, int] = {}
    for t in obs.transitions:
        if t.target in ("RETRIEVE", "MODEL_CALL", "EVALUATE", "DONE"):
            by_state[t.target] = by_state.get(t.target, 0) + 1
    print("\nTransitions by target state:")
    for state, count in by_state.items():
        print(f"  {state:<12} {count}")


def render_trace(obs: ObservabilityLayer, run_id: str) -> None:
    """Render one run's trace as an indented span tree."""
    print(f"\n=== Trace for {run_id} ===")
    spans = [s for s in obs.spans if s.run_id == run_id]
    by_parent: dict[str | None, list[Span]] = {}
    for s in spans:
        by_parent.setdefault(s.parent_id, []).append(s)

    def render(parent: str | None, depth: int) -> None:
        for s in by_parent.get(parent, []):
            dur = ((s.end or s.start) - s.start) * 1000
            indent = "  " * depth
            print(f"{indent}- {s.name} [{s.span_id}] {dur:.1f}ms")
            render(s.span_id, depth + 1)

    render(None, 0)


def main() -> None:
    obs = ObservabilityLayer()
    print("=== Running two instrumented workflows (sketch mode) ===")
    for label in ("signal-review-a", "signal-review-b"):
        run = run_one_workflow(obs, label)
        print(f"  {label}: {run.run_id} status={run.status} "
              f"cost=${run.cost_dollars:.4f}")

    print(f"\n=== Logs ({len(obs.logs)} records) ===")
    for rec in obs.logs[:6]:
        print(f"  [{rec.severity}] {rec.step:<14} {rec.event} "
              f"span={rec.span_id}")
    print(f"  ... ({len(obs.logs)} total)")

    render_trace(obs, obs.runs[0].run_id)

    print(f"\n=== Tool-call records ({len(obs.tool_calls)}) ===")
    for tc in obs.tool_calls:
        print(f"  {tc.tool} status={tc.status} "
              f"latency={tc.latency_ms:.1f}ms")
        print(f"    args={tc.arguments}")
        print(f"    result={tc.result}")

    print(f"\n=== State transitions ({len(obs.transitions)}) ===")
    for tr in obs.transitions:
        print(f"  {tr.source:>10} -> {tr.target:<10} "
              f"event={tr.event} guard={tr.guard}")

    print(f"\n=== Prompt records ({len(obs.prompts)}) ===")
    for pr in obs.prompts[:1]:
        print(f"  model={pr.model} system={pr.system_instruction!r}")
        print(f"    user={pr.user_message!r}")
        print(f"    context={pr.context}")

    print(f"\n=== Cost ledger ({len(obs.costs)}) ===")
    for c in obs.costs:
        print(f"  {c.run_id} span={c.span_id} "
              f"in={c.input_tokens} out={c.output_tokens} "
              f"${c.dollars:.4f}")

    render_dashboard(obs)

    print(f"\n=== Run histories ({len(obs.runs)}) ===")
    for run in obs.runs:
        print(f"  {run.run_id} final={run.final_state} "
              f"verdict={run.evaluator_verdict} "
              f"trace={run.trace_id}")

    print(f"\n=== Audit trail ({len(obs.audit.all())} chained records) ===")
    chain = obs.audit.all()
    print(f"  first hash: {chain[0]['hash'][:16]}...")
    print(f"  last hash:  {chain[-1]['hash'][:16]}...")
    print(f"  chain verifies: {obs.audit.verify()}")


if __name__ == "__main__":
    main()
