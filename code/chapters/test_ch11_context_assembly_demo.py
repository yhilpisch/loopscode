"""Tests for the Chapter 11 context-assembly teaching demo."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch11_context_assembly_demo as demo  # noqa: E402


def _block(
    source: str = "memory",
    content: str = "content",
    priority: float = 0.5,
    token_cost: int = 10,
    topics: tuple[str, ...] = (),
) -> demo.ContextBlock:
    return demo.ContextBlock(
        source=source,
        content=content,
        provenance="test",
        priority=priority,
        token_cost=token_cost,
        topics=topics,
    )


@pytest.mark.parametrize(
    ("priority", "token_cost"),
    [(1.1, 1), (0.5, 0)],
)
def test_context_block_rejects_invalid_policy_values(
    priority: float, token_cost: int
) -> None:
    with pytest.raises(ValueError):
        _block(priority=priority, token_cost=token_cost)


def test_context_budget_never_overfills() -> None:
    context = demo.AssembledContext(budget_tokens=10)

    assert context.add_block(_block(token_cost=8))
    assert not context.add_block(_block(content="too large", token_cost=3))
    assert context.used_tokens == 8
    assert context.remaining_tokens == 2


def test_memory_recall_includes_global_and_topic_entries() -> None:
    store = demo.MemoryStore()
    store.store("user-1", _block(content="preference", topics=("*",)))
    store.store(
        "user-1",
        _block(content="procedure", topics=("retrieval evaluation",)),
    )

    recalled = store.recall("user-1", "retrieval evaluation")

    assert [entry.content for entry in recalled] == ["preference", "procedure"]


def test_history_rejects_duplicate_run_ids() -> None:
    store = demo.HistoryStore()
    record = demo.HistoryRecord(
        run_id="run-1",
        task="task",
        actions=("call",),
        outcome="completed",
        timestamp="2027-07-01T00:00:00",
    )
    store.append(record)

    with pytest.raises(ValueError, match="duplicate run ID"):
        store.append(record)


def test_workflow_captures_history_without_automatic_promotion() -> None:
    history = demo.HistoryStore()
    memory = demo.MemoryStore()
    run = demo.WorkflowRun("run-1", "user-1", "retrieval evaluation", 500)

    summary = run.run(history, memory)

    assert summary["outcome"] == "completed"
    assert summary["capture_status"] == "captured"
    assert len(history.all_records()) == 1
    assert memory.recall("user-1", "retrieval evaluation") == []


def test_explicit_validated_learning_can_be_promoted() -> None:
    history = demo.HistoryStore()
    memory = demo.MemoryStore()
    run = demo.WorkflowRun("run-1", "user-1", "retrieval evaluation", 500)
    run.step_call_model()
    learning = _block(
        content="validated procedure",
        topics=("retrieval evaluation",),
    )

    run.step_capture_outcome(history, memory, validated_learning=learning)

    assert memory.recall("user-1", "retrieval evaluation") == [learning]
