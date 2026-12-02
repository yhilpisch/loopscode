"""The AI Engineering Stack.
Chapter 14 - Agent Architecture and Graph Engineering.

Execute a fixed research DAG with explicit joins and operator-owned control.
This sequential, offline example demonstrates dependency and acceptance
semantics; it is not a concurrent scheduler or a security sandbox.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from typing import Callable


@dataclass(frozen=True)
class Node:
    """One operation and its required input artifacts."""

    name: str
    requires: tuple[str, ...]
    role: str


@dataclass(frozen=True)
class Graph:
    """A versioned task DAG with a mandatory verification dependency."""

    version: str
    nodes: tuple[Node, ...]
    verifier: str = "verify"
    acceptance: str = "accept"

    def validate(self) -> None:
        """Reject ambiguous, cyclic, or verification-bypassing specifications."""
        names = {node.name for node in self.nodes}
        if not self.version or len(names) != len(self.nodes):
            raise ValueError("graph version and unique node names are required")
        if self.verifier not in names or self.acceptance not in names:
            raise ValueError("verification and acceptance nodes are required")
        dependencies = {node.name: set(node.requires) for node in self.nodes}
        for node in self.nodes:
            if not node.name or not node.role:
                raise ValueError("node identity and role are required")
            if len(set(node.requires)) != len(node.requires):
                raise ValueError("duplicate dependencies")
            if set(node.requires) - names:
                raise ValueError("unknown dependency")
        try:
            tuple(TopologicalSorter(dependencies).static_order())
        except CycleError as exc:
            raise ValueError("task dependencies must be acyclic") from exc
        # Acceptance consumes verification directly, not a free-form route.
        if dependencies[self.acceptance] != {self.verifier}:
            raise ValueError("acceptance must depend on verification alone")
        if not dependencies[self.verifier]:
            raise ValueError("verification must consume a candidate")
        if any(self.acceptance in deps for deps in dependencies.values()):
            raise ValueError("acceptance must be terminal")


@dataclass(frozen=True)
class Control:
    """A snapshot supplied by the host's authorized control channel."""

    epoch: int
    grants: frozenset[tuple[str, str]]
    stopped: bool = False


@dataclass(frozen=True)
class Output:
    """A small, immutable evidence artifact schema."""

    text: str
    sources: tuple[str, ...]
    approved: bool = False


@dataclass(frozen=True)
class Artifact:
    """A committed node result with input lineage and control identity."""

    identity: str
    node: str
    graph_version: str
    epoch: int
    consumed: tuple[str, ...]
    output: Output


@dataclass(frozen=True)
class Request:
    """Worker inputs; workers receive no control-channel mutation interface."""

    node: Node
    graph_version: str
    epoch: int
    inputs: tuple[Artifact, ...]


@dataclass(frozen=True)
class Event:
    """One observable dispatch, rejection, or commit."""

    node: str
    attempt: int
    epoch: int
    action: str


@dataclass
class Result:
    """Committed partial work, evidence, and the final run disposition."""

    disposition: str
    artifacts: dict[str, Artifact]
    events: list[Event]
    blocked: tuple[str, ...]


def valid_output(request: Request, output: object, verifier: str) -> bool:
    """Validate structure and lineage, not factual truth of the text."""
    if not isinstance(output, Output):
        return False
    if not isinstance(output.text, str) or not output.text.strip():
        return False
    if not isinstance(output.sources, tuple) or not output.sources:
        return False
    if not all(isinstance(item, str) and item for item in output.sources):
        return False
    if len(set(output.sources)) != len(output.sources):
        return False
    expected = {request.node.name} if not request.inputs else {
        source for item in request.inputs for source in item.output.sources
    }
    if set(output.sources) != expected or type(output.approved) is not bool:
        return False
    return request.node.name != verifier or output.approved


def run_graph(
    graph: Graph,
    workers: dict[str, Callable[[Request], Output]],
    read_control: Callable[[], Control],
    max_attempts: int = 2,
    max_dispatches: int = 8,
) -> Result:
    """Execute ready work sequentially, checking control before and after calls.

    A changed epoch ends this invocation. Partial artifacts remain available
    for audit, but cannot be reused automatically by a later invocation.
    """
    graph.validate()
    if max_attempts < 1 or max_dispatches < 1:
        raise ValueError("attempt and dispatch budgets must be positive")
    initial = read_control()
    artifacts: dict[str, Artifact] = {}
    events: list[Event] = []
    pending = {node.name: node for node in graph.nodes}
    dispatches = 0

    def finish(disposition: str) -> Result:
        return Result(disposition, artifacts, events, tuple(sorted(pending)))

    def control_reason(node: Node) -> str | None:
        control = read_control()
        if control.stopped:
            return "operator_stop"
        if control.epoch != initial.epoch:
            return "superseded"
        if (node.role, node.name) not in control.grants:
            return "permission_denied"
        if control.grants != initial.grants:
            return "superseded"
        return None

    while pending:
        ready = [node for node in pending.values()
                 if all(name in artifacts for name in node.requires)]
        if not ready:
            return finish("blocked")
        for node in ready:
            reason = control_reason(node)
            if reason:
                events.append(Event(node.name, 0, initial.epoch, reason))
                return finish(reason)
            inputs = tuple(artifacts[name] for name in node.requires)
            if any(item.graph_version != graph.version
                   or item.epoch != initial.epoch for item in inputs):
                return finish("stale_input")
            request = Request(node, graph.version, initial.epoch, inputs)
            for attempt in range(1, max_attempts + 1):
                reason = control_reason(node)
                if reason:
                    events.append(Event(node.name, attempt, initial.epoch, reason))
                    return finish(reason)
                if dispatches >= max_dispatches:
                    return finish("budget_exhausted")
                # Acceptance is deterministic and still consumes dispatch budget.
                if node.name == graph.acceptance:
                    if not inputs[0].output.approved:
                        return finish("verification_failed")
                    worker = lambda req: req.inputs[0].output
                else:
                    worker = workers.get(node.name)
                if worker is None:
                    events.append(Event(node.name, attempt, initial.epoch,
                                        "missing_worker"))
                    break
                dispatches += 1
                events.append(Event(node.name, attempt, initial.epoch, "dispatch"))
                try:
                    output = worker(request)
                except (ValueError, TimeoutError):
                    output = None
                # A worker finishing is not permission to accept a stale result.
                reason = control_reason(node)
                if reason:
                    events.append(Event(node.name, attempt, initial.epoch, reason))
                    return finish(reason)
                if not valid_output(request, output, graph.verifier):
                    events.append(Event(node.name, attempt, initial.epoch,
                                        "invalid_output"))
                    continue
                identity = f"{graph.version}:{node.name}:{initial.epoch}:{attempt}"
                artifacts[node.name] = Artifact(
                    identity, node.name, graph.version, initial.epoch,
                    tuple(item.identity for item in inputs), output,
                )
                events.append(Event(node.name, attempt, initial.epoch, "commit"))
                break
            del pending[node.name]
    return finish("accepted" if graph.acceptance in artifacts else "blocked")


def research_graph() -> Graph:
    """Return two independent sources, a join, verification, and acceptance."""
    return Graph("research-v1", (
        Node("source_a", (), "reader"),
        Node("source_b", (), "reader"),
        Node("synthesize", ("source_a", "source_b"), "writer"),
        Node("verify", ("synthesize",), "verifier"),
        Node("accept", ("verify",), "runner"),
    ))


def fixture_worker(request: Request) -> Output:
    """Use deterministic fixtures; verification checks an evidence marker only."""
    if not request.inputs:
        return Output(f"Evidence from {request.node.name}", (request.node.name,))
    sources = tuple(sorted({source for item in request.inputs
                            for source in item.output.sources}))
    if request.node.name == "synthesize":
        return Output("[supported] Research brief", sources)
    candidate = request.inputs[0].output
    return Output(candidate.text, sources,
                  approved=candidate.text.startswith("[supported]"))


def demo(scenario: str = "success") -> Result:
    """Run success, missing evidence, authorized stop, or stale-result cases."""
    graph = research_graph()
    control = Control(1, frozenset((n.role, n.name) for n in graph.nodes))

    def worker(request: Request) -> Output:
        nonlocal control
        if scenario == "missing" and request.node.name == "source_b":
            raise TimeoutError("source unavailable")
        if request.node.name == "synthesize":
            if scenario == "stop":
                control = Control(control.epoch, control.grants, stopped=True)
            if scenario == "correction":
                control = Control(control.epoch + 1, control.grants)
        return fixture_worker(request)

    workers = {n.name: worker for n in graph.nodes if n.name != "accept"}
    return run_graph(graph, workers, lambda: control)


def main() -> None:
    """Print deterministic dispositions and partial-work evidence."""
    for scenario in ("success", "missing", "stop", "correction"):
        result = demo(scenario)
        print(f"{scenario}: {result.disposition}; "
              f"committed={','.join(result.artifacts)}")


if __name__ == "__main__":
    main()
