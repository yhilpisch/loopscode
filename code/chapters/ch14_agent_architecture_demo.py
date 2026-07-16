"""The AI Engineering Stack.
Chapter 14 - Agent Architecture.

Demonstrates the three agent topologies from the chapter: a single
agent, two peer specialists linked by a structured handoff, and a
supervisor that delegates subtasks to workers and collects structured
reports. The script runs in sketch mode by default and prints the
routing decisions, handoff artifacts, supervisor verdicts, and a
coordination-cost tally without making API calls. Set RUN_LIVE to 1
and ensure OPENAI_API_KEY is set to exercise the model-backed
single-agent path.

Run from the project root:

    python code/chapters/ch14_agent_architecture_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

MODEL = "gpt-5-nano"
client = OpenAI() if RUN_LIVE else None


# ------------------------------------------------------------------
# Shared data structures
# ------------------------------------------------------------------
@dataclass
class AgentSpec:
    """Identity and configuration for one agent."""
    name: str
    role: str
    instructions: str
    tools: list[str] = field(default_factory=list)


@dataclass
class Handoff:
    """A structured artifact passed between agents."""
    from_agent: str
    to_agent: str
    artifact: dict[str, Any]

    def is_valid_for(self, recipient: str) -> bool:
        """Validate recipient and the research-notes artifact schema."""
        notes = self.artifact.get("notes")
        sources = self.artifact.get("sources")
        return (
            self.to_agent == recipient
            and isinstance(notes, str)
            and bool(notes.strip())
            and isinstance(sources, list)
            and bool(sources)
            and all(isinstance(item, str) and item for item in sources)
        )


@dataclass
class AgentRun:
    """The result of one agent step or subtask."""
    agent: str
    output: dict[str, Any]
    tokens_used: int
    success: bool = True


def _print_section(title: str) -> None:
    """Print a visible section banner for the demo output."""
    bar = "-" * 64
    print(f"\n{bar}\n{title}\n{bar}")


# ------------------------------------------------------------------
# Topology (a): single agent
# ------------------------------------------------------------------
def run_single_agent(
    spec: AgentSpec,
    task: str,
) -> AgentRun:
    """Run one agent that owns the whole task end to end.

    In sketch mode the handler is a deterministic stub. In live mode
    the single agent calls the Responses API once with its full
    instruction set and tool list.
    """
    if RUN_LIVE and client is not None:
        prompt = (
            f"Role: {spec.role}\n"
            f"Instructions: {spec.instructions}\n"
            f"Tools: {', '.join(spec.tools)}\n"
            f"Task: {task}"
        )
        resp = client.responses.create(
            model=MODEL, input=prompt, max_output_tokens=200,
        )
        if resp.status != "completed" or not resp.output_text:
            return AgentRun(spec.name, {"answer": ""}, 0, success=False)
        text = resp.output_text.strip()
        tokens = resp.usage.total_tokens
        return AgentRun(
            agent=spec.name,
            output={"answer": text},
            tokens_used=tokens,
        )
    # Sketch mode: deterministic placeholder answer.
    return AgentRun(
        agent=spec.name,
        output={"answer": f"[{spec.name}] drafted answer for: {task}"},
        tokens_used=120,  # one context window, one model call
    )


# ------------------------------------------------------------------
# Topology (b): peer specialists with a handoff
# ------------------------------------------------------------------
def run_specialist(
    spec: AgentSpec,
    task: str,
    incoming: Handoff | None = None,
) -> AgentRun:
    """Run one specialist that may consume an incoming handoff."""
    base_tokens = 90
    payload: dict[str, Any] = {"task": task}
    if incoming is not None:
        if not incoming.is_valid_for(spec.name):
            return AgentRun(
                agent=spec.name,
                output={"error": "invalid handoff"},
                tokens_used=0,
                success=False,
            )
        payload["input_artifact"] = incoming.artifact
        base_tokens += 40  # extra context to parse the handoff
    return AgentRun(
        agent=spec.name,
        output={"draft": f"[{spec.name}] handled: {task}"},
        tokens_used=base_tokens,
    )


def run_peer_handoff(
    researcher: AgentSpec,
    writer: AgentSpec,
    task: str,
) -> tuple[AgentRun, Handoff, AgentRun]:
    """Run two specialists linked by one structured handoff."""
    research = run_specialist(researcher, task)
    handoff = Handoff(
        from_agent=researcher.name,
        to_agent=writer.name,
        artifact={"notes": research.output["draft"],
                  "sources": ["corpus-A", "corpus-B"]},
    )
    writing = run_specialist(writer, "finalize report", incoming=handoff)
    return research, handoff, writing


# ------------------------------------------------------------------
# Topology (c): supervisor with workers
# ------------------------------------------------------------------
def run_worker(
    spec: AgentSpec,
    subtask: str,
) -> AgentRun:
    """Run a worker that handles one delegated subtask."""
    return AgentRun(
        agent=spec.name,
        output={"report": f"[{spec.name}] result for: {subtask}"},
        tokens_used=70,
    )


def run_supervisor(
    spec: AgentSpec,
    task: str,
    workers: list[AgentSpec],
    delegate: Callable[[AgentSpec, str], AgentRun],
    accept: Callable[[list[AgentRun]], bool],
) -> tuple[AgentRun, list[AgentRun], AgentRun]:
    """Supervisor delegates, collects reports, and owns the verdict.

    The accept callable is the deterministic gate that decides whether
    the worker reports are good enough to consolidate. If the gate
    rejects, the supervisor escalates instead of producing a verdict.
    """
    subtasks = [f"subtask-{i + 1} of {task}" for i in range(len(workers))]
    reports = [delegate(w, s) for w, s in zip(workers, subtasks)]
    if not accept(reports):
        return (
            AgentRun(spec.name, {"decision": "escalate"}, 50,
                     success=False),
            reports,
            AgentRun(spec.name, {"verdict": "rejected"}, 0,
                     success=False),
        )
    verdict = AgentRun(
        agent=spec.name,
        output={"verdict": f"[{spec.name}] consolidated {len(reports)} "
                           "reports into a final answer"},
        tokens_used=60,  # supervisor's own context budget
    )
    return (
        AgentRun(spec.name, {"decision": "consolidate"}, 50),
        reports,
        verdict,
    )


def accept_all(reports: list[AgentRun]) -> bool:
    """Accept successful reports that satisfy the report schema."""
    return bool(reports) and all(
        run.success
        and isinstance(run.output.get("report"), str)
        and bool(run.output["report"].strip())
        for run in reports
    )


# ------------------------------------------------------------------
# Coordination-cost tally
# ------------------------------------------------------------------
def tally(tokens: list[int], handoffs: int, agents: int) -> dict[str, int]:
    """Summarize the coordination cost of one topology run."""
    return {
        "agents": agents,
        "model_calls": len(tokens),
        "handoffs": handoffs,
        "total_tokens": sum(tokens),
    }


# ------------------------------------------------------------------
# Demo driver
# ------------------------------------------------------------------
def main() -> None:
    """Run all three topologies and print a coordination-cost tally."""
    single = AgentSpec(
        name="Solo",
        role="generalist",
        instructions="Handle the whole task end to end.",
        tools=["retrieve", "read", "write"],
    )
    researcher = AgentSpec(
        name="Researcher",
        role="research specialist",
        instructions="Gather and verify sources only.",
        tools=["retrieve", "read"],
    )
    writer = AgentSpec(
        name="Writer",
        role="writing specialist",
        instructions="Produce the final report from notes.",
        tools=["write"],
    )
    supervisor = AgentSpec(
        name="Supervisor",
        role="routing and verdict",
        instructions="Delegate, collect, and decide.",
        tools=["read"],
    )
    worker_a = AgentSpec(
        name="Worker-A",
        role="analysis",
        instructions="Run the analytical subtask.",
        tools=["read"],
    )
    worker_b = AgentSpec(
        name="Worker-B",
        role="validation",
        instructions="Run the validation subtask.",
        tools=["read"],
    )

    task = "produce a one-page research brief"

    # --- Topology (a): single agent ---
    _print_section("(a) Single agent")
    run_a = run_single_agent(single, task)
    print(f"agent={run_a.agent} tokens={run_a.tokens_used}")
    print(f"output={run_a.output['answer']}")
    cost_a = tally([run_a.tokens_used], handoffs=0, agents=1)

    # --- Topology (b): peer specialists with handoff ---
    _print_section("(b) Peer specialists with handoff")
    research, handoff, writing = run_peer_handoff(
        researcher, writer, task,
    )
    print(f"research: agent={research.agent} "
          f"tokens={research.tokens_used}")
    print(f"handoff: {handoff.from_agent} -> {handoff.to_agent} "
          f"payload_valid={handoff.is_valid_for(writer.name)}")
    print(f"writing:  agent={writing.agent} "
          f"tokens={writing.tokens_used}")
    cost_b = tally(
        [research.tokens_used, writing.tokens_used],
        handoffs=1, agents=2,
    )

    # --- Topology (c): supervisor with workers ---
    _print_section("(c) Supervisor with workers")
    routing, reports, verdict = run_supervisor(
        supervisor, task, [worker_a, worker_b],
        delegate=run_worker, accept=accept_all,
    )
    print(f"supervisor decision={routing.output['decision']}")
    for r in reports:
        print(f"  report: agent={r.agent} tokens={r.tokens_used} "
              f"ok={r.success}")
    print(f"verdict: {verdict.output['verdict']} "
          f"success={verdict.success}")
    report_tokens = [r.tokens_used for r in reports]
    cost_c = tally(
        [routing.tokens_used, *report_tokens, verdict.tokens_used],
        handoffs=len(reports), agents=1 + len(reports),
    )

    # --- Coordination-cost comparison ---
    _print_section("Coordination-cost tally")
    print(f"(a) single:        {cost_a}")
    print(f"(b) peer handoff:  {cost_b}")
    print(f"(c) supervisor:    {cost_c}")
    print("\nDecision rule: prefer (a) unless measured quality or")
    print("permission isolation justifies specialization; use (b) or")
    print("(c) only when that gain outweighs coordination cost.")


if __name__ == "__main__":
    main()
