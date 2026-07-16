"""The AI Engineering Stack.
Chapter 11 - Context, Memory, Knowledge, and History.

Demonstrates the four-concept synthesis: how knowledge, memory,
history, and working state flow into one budgeted context window
through different channels, and how a stateful workflow orchestrates
them and captures outcomes back into history and memory. The script
runs in sketch mode by default and prints channel contents, the
assembled context window, provenance tags, and the outcome-capture
log without making API calls. Set RUN_LIVE to 1 and ensure
OPENAI_API_KEY is set to exercise the model-backed path.

Run from the project root:

    python code/chapters/ch11_context_assembly_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import ceil

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
RUN_LIVE = os.environ.get("RUN_LIVE", "0") == "1"

if RUN_LIVE:
    from openai import OpenAI

    client: OpenAI | None = OpenAI()
else:
    client = None

MODEL = "gpt-5-nano"


def _call(
    instructions: str,
    context_block: str,
    max_tokens: int = 500,
) -> str:
    """Make a Responses API call with assembled context."""
    assert client is not None  # noqa: S101  # guarded by RUN_LIVE
    response = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=context_block,
        max_output_tokens=max_tokens,
    )
    if response.status != "completed" or not response.output_text:
        raise RuntimeError(
            f"response did not complete cleanly: {response.status}"
        )
    return response.output_text


def estimate_tokens(text: str) -> int:
    """Return a transparent rough token estimate for the sketch."""
    return max(1, ceil(len(text) / 4))


# ------------------------------------------------------------------
# Core data structures
# ------------------------------------------------------------------


@dataclass
class ContextBlock:
    """One assembled block in the context window.

    Each block carries its source channel, provenance, and a configured
    assembly priority. Priority controls software-side selection; it is
    not a probability that the content is true.
    """

    source: str  # "knowledge", "memory", "history", "working"
    content: str
    provenance: str
    priority: float
    token_cost: int
    topics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        allowed_sources = {"knowledge", "memory", "history", "working"}
        if self.source not in allowed_sources:
            raise ValueError(f"unsupported source channel: {self.source}")
        if not self.content.strip() or not self.provenance.strip():
            raise ValueError("content and provenance are required")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("priority must be between 0.0 and 1.0")
        if self.token_cost <= 0:
            raise ValueError("token_cost must be positive")


@dataclass
class AssembledContext:
    """The context window assembled from all four channels.

    The window is a budgeted assembly: blocks are added only if they
    fit the remaining token budget, and blocks that do not fit are
    dropped (or compressed and retried by the caller).
    """

    blocks: list[ContextBlock] = field(default_factory=list)
    budget_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.budget_tokens <= 0:
            raise ValueError("budget_tokens must be positive")

    @property
    def used_tokens(self) -> int:
        """Total tokens consumed by the assembled blocks."""
        return sum(b.token_cost for b in self.blocks)

    @property
    def remaining_tokens(self) -> int:
        """Tokens still available in the budget."""
        return self.budget_tokens - self.used_tokens

    def add_block(self, block: ContextBlock) -> bool:
        """Add a block if it fits the budget, else drop it.

        Returns True when the block was added and False when the
        budget was exhausted and the block was dropped.
        """
        if block.token_cost > self.remaining_tokens:
            return False  # budget exhausted, block dropped
        self.blocks.append(block)
        return True

    def render(self) -> str:
        """Render the assembled window with provenance tags."""
        lines: list[str] = []
        for block in self.blocks:
            tag = f"[{block.source}|provenance={block.provenance}]"
            lines.append(f"{tag}\n{block.content}")
        return "\n\n".join(lines)


# ------------------------------------------------------------------
# History and memory stores (sketch backends)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class HistoryRecord:
    """A logically append-only history record.

    History records are never edited after they are written. Memory
    is derived from history through consolidation, not copied from
    it verbatim.
    """

    run_id: str
    task: str
    actions: tuple[str, ...]
    outcome: str
    timestamp: str


class HistoryStore:
    """A logically append-only store of retained history records.

    The active log does not rewrite records. A production implementation
    still applies access, retention, and deletion policy.
    """

    def __init__(self) -> None:
        self._records: list[HistoryRecord] = []

    def append(self, record: HistoryRecord) -> None:
        """Append a record. History is immutable after write."""
        if any(item.run_id == record.run_id for item in self._records):
            raise ValueError(f"duplicate run ID: {record.run_id}")
        self._records.append(record)

    def select(
        self, task_keyword: str, max_records: int = 3
    ) -> list[HistoryRecord]:
        """Select recent records whose task matches the keyword."""
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        matches = [
            r for r in self._records
            if task_keyword.lower() in r.task.lower()
        ]
        return matches[-max_records:]

    def all_records(self) -> list[HistoryRecord]:
        """Return all records (for inspection and audit)."""
        return list(self._records)


class MemoryStore:
    """A governed memory store sketch.

    A production store would apply the five-stage lifecycle from
    Chapter 10 (capture, consolidate, store, retrieve, prune). This
    sketch keeps the retrieval interface so the workflow can recall
    memory entries by user and topic.
    """

    def __init__(self) -> None:
        self._entries: dict[str, list[ContextBlock]] = {}

    def store(self, user_id: str, entry: ContextBlock) -> None:
        """Store a governed memory entry for a user."""
        self._entries.setdefault(user_id, []).append(entry)

    def recall(
        self, user_id: str, topic: str, max_entries: int = 3
    ) -> list[ContextBlock]:
        """Recall memory entries for a user and topic.

        A production retriever would apply the privacy gate and the
        stale check before returning entries. This sketch returns
        the most recent matching entries.
        """
        entries = self._entries.get(user_id, [])
        normalized = topic.lower()
        matches = [
            entry
            for entry in entries
            if "*" in entry.topics
            or any(normalized in item.lower() for item in entry.topics)
        ]
        return matches[-max_entries:]

    def promote(self, user_id: str, entry: ContextBlock) -> str:
        """Promote a validated learning into memory.

        Promotion is a governance act, not an automatic copy. The
        caller decides whether the learning earned its place.
        """
        self.store(user_id, entry)
        return f"Promoted to memory for user {user_id}: {entry.content[:40]}"


# ------------------------------------------------------------------
# Stateful workflow run
# ------------------------------------------------------------------


@dataclass
class WorkflowRun:
    """A minimal stateful workflow run that orchestrates four channels.

    The adapters are software-controlled and may run in an order chosen
    for the task. This research sketch requires corpus evidence, then
    recalls preferences and selects relevant history before assembly.
    """

    task_id: str
    user_id: str
    query: str
    budget_tokens: int = 8000
    history: list[ContextBlock] = field(default_factory=list)
    memory: list[ContextBlock] = field(default_factory=list)
    knowledge: list[ContextBlock] = field(default_factory=list)
    context: AssembledContext = field(init=False)
    model_output: str = ""
    outcome: str = ""
    capture_status: str = "not_captured"
    capture_log: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Build the budgeted context window from the run's budget.
        self.context = AssembledContext(budget_tokens=self.budget_tokens)

    def step_consult_history(
        self, store: HistoryStore
    ) -> list[ContextBlock]:
        """Select relevant history records for this task.

        History selection is optional and governed by retention policy.
        """
        records = store.select(task_keyword=self.query, max_records=2)
        blocks: list[ContextBlock] = []
        for record in records:
            summary = (
                f"Prior run {record.run_id}: {record.task} "
                f"-> {record.outcome}"
            )
            blocks.append(
                ContextBlock(
                    source="history",
                    content=summary,
                    provenance=f"history:{record.run_id}",
                    priority=0.55,
                    token_cost=estimate_tokens(summary),
                )
            )
        self.history = blocks
        return blocks

    def step_recall_memory(
        self, store: MemoryStore
    ) -> list[ContextBlock]:
        """Recall governed memory entries for this user.

        Recalled preferences can shape presentation but do not replace
        corpus evidence for factual claims.
        """
        entries = store.recall(
            user_id=self.user_id,
            topic=self.query,
            max_entries=3,
        )
        self.memory = entries
        return entries

    def step_retrieve_knowledge(self) -> list[ContextBlock]:
        """Retrieve knowledge passages from the corpus.

        The sketch returns a deterministic stand-in for a corpus lookup.
        """
        passage = (
            f"Retrieved passage relevant to '{self.query}': "
            "the retrieval evaluation framework measures precision, "
            "recall, and hit-rate against a held-out query set."
        )
        block = ContextBlock(
            source="knowledge",
            content=passage,
            provenance="sketch_corpus:retrieval-evaluation",
            priority=0.9,
            token_cost=estimate_tokens(passage),
            topics=(self.query,),
        )
        self.knowledge = [block]
        return [block]

    def step_assemble_context(self) -> AssembledContext:
        """Assemble all channels into the budgeted window.

        The assembler treats knowledge, memory, and history as
        competitors for the same token budget, following the
        budgeting discipline from Chapter 8.
        """
        self.context = AssembledContext(budget_tokens=self.budget_tokens)
        working_content = f"Task: {self.query}\nUser: {self.user_id}"
        working = ContextBlock(
            source="working",
            content=working_content,
            provenance=f"request:{self.task_id}",
            priority=1.0,
            token_cost=estimate_tokens(working_content),
        )
        self.context.add_block(working)
        candidates = self.history + self.memory + self.knowledge
        for block in sorted(
            candidates, key=lambda item: item.priority, reverse=True
        ):
            self.context.add_block(block)
        return self.context

    def step_call_model(self) -> str:
        """Send the assembled context to the model.

        This step is model-directed: the model reads the context
        window and produces a response. In sketch mode a placeholder
        is returned; in live mode the Responses API is called.
        """
        if RUN_LIVE and client is not None:
            self.model_output = _call(
                instructions="Summarize the retrieved passage concisely.",
                context_block=self.context.render(),
            )
        else:
            self.model_output = (
                "Sketch response: the framework measures "
                "precision, recall, and hit-rate."
            )
        self.outcome = "completed"
        return self.model_output

    def step_capture_outcome(
        self,
        history_store: HistoryStore,
        memory_store: MemoryStore,
        validated_learning: ContextBlock | None = None,
    ) -> str:
        """Append the outcome to history and maybe promote memory.

        History is logically append-only within its retention period.
        Memory promotion requires an explicitly validated learning.
        """
        record = HistoryRecord(
            run_id=self.task_id,
            task=self.query,
            actions=("retrieve", "recall", "assemble", "call"),
            outcome=self.outcome,
            timestamp="2027-07-12T12:00:00",
        )
        history_store.append(record)
        self.capture_log.append(
            f"Appended to history: run {self.task_id} outcome {self.outcome}"
        )
        if validated_learning is not None:
            note = memory_store.promote(self.user_id, validated_learning)
            self.capture_log.append(note)
        self.capture_status = "captured"
        return self.capture_status

    def run(
        self,
        history_store: HistoryStore,
        memory_store: MemoryStore,
    ) -> dict[str, str]:
        """Execute the research-specific query plan and return a summary."""
        self.step_retrieve_knowledge()
        self.step_recall_memory(memory_store)
        self.step_consult_history(history_store)
        self.step_assemble_context()
        self.step_call_model()
        self.step_capture_outcome(history_store, memory_store)
        return {
            "task_id": self.task_id,
            "used_tokens": str(self.context.used_tokens),
            "remaining_tokens": str(self.context.remaining_tokens),
            "block_count": str(len(self.context.blocks)),
            "outcome": self.outcome,
            "capture_status": self.capture_status,
        }


# ------------------------------------------------------------------
# Demo driver
# ------------------------------------------------------------------


def _seed_history(store: HistoryStore) -> None:
    """Seed the history store with two prior runs."""
    store.append(
        HistoryRecord(
            run_id="run-001",
            task="summarize retrieval evaluation",
            actions=("retrieve", "call"),
            outcome="success",
            timestamp="2027-07-10T09:00:00",
        )
    )
    store.append(
        HistoryRecord(
            run_id="run-002",
            task="summarize reranking methods",
            actions=("retrieve", "call"),
            outcome="failure",
            timestamp="2027-07-11T14:00:00",
        )
    )


def _seed_memory(store: MemoryStore, user_id: str) -> None:
    """Seed the memory store with one personal preference.

    A semantic preference and one procedural entry relevant to the
    demo query are stored so the recall step returns content.
    """
    store.store(
        user_id,
        ContextBlock(
            source="memory",
            content="User prefers concise summaries with bullet points.",
            provenance="authenticated_user_preference",
            priority=0.8,
            token_cost=50,
            topics=("*",),
        ),
    )
    store.store(
        user_id,
        ContextBlock(
            source="memory",
            content=(
                "Procedural note on retrieval evaluation: "
                "prefer precision and recall over raw hit-rate."
            ),
            provenance="validated_procedure:retrieval-evaluation-v1",
            priority=0.7,
            token_cost=45,
            topics=("retrieval evaluation",),
        ),
    )


def main() -> None:
    """Run the four-concept synthesis demo from the project root."""
    history_store = HistoryStore()
    memory_store = MemoryStore()
    _seed_history(history_store)
    _seed_memory(memory_store, user_id="researcher-1")

    run = WorkflowRun(
        task_id="run-003",
        user_id="researcher-1",
        query="retrieval evaluation",
        budget_tokens=4000,
    )
    summary = run.run(history_store, memory_store)

    print("=" * 60)
    print("Chapter 11 - Four-concept synthesis demo")
    print("=" * 60)

    print("\nHistory channel (selected):")
    for block in run.history:
        print(f"  [{block.source}] {block.content}")

    print("\nMemory channel (recalled):")
    for block in run.memory:
        print(f"  [{block.source}] {block.content}")

    print("\nKnowledge channel (retrieved):")
    for block in run.knowledge:
        print(f"  [{block.source}] {block.content}")

    print("\nAssembled context window:")
    print(run.context.render())

    print("\nBudget summary:")
    print(f"  used:      {summary['used_tokens']} tokens")
    print(f"  remaining: {summary['remaining_tokens']} tokens")
    print(f"  blocks:    {summary['block_count']}")

    print("\nModel output:")
    print(f"  {run.model_output}")

    print("\nCapture log:")
    for line in run.capture_log:
        print(f"  - {line}")

    print("\nRetained history after run (logically append-only):")
    for record in history_store.all_records():
        print(f"  {record.run_id}: {record.task} -> {record.outcome}")

    print("\nDone.")


if __name__ == "__main__":
    main()
