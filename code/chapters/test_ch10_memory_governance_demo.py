"""Tests for the Chapter 10 governed-memory teaching demo."""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch10_memory_governance_demo as demo  # noqa: E402


def _entry(entry_id: str, value: str, timestamp: str = "2027-06-01"):
    return demo.capture(
        entry_id=entry_id,
        mem_type="semantic",
        key="preferred_language",
        value=value,
        timestamp=timestamp,
        provenance="authenticated_user",
        permissions=["user-1"],
    )


@pytest.mark.parametrize(
    ("mem_type", "trust", "ttl_days"),
    [("unknown", 0.5, None), ("semantic", 1.1, None), ("semantic", 0.5, -1)],
)
def test_capture_rejects_invalid_policy_fields(
    mem_type: str, trust: float, ttl_days: int | None
) -> None:
    with pytest.raises(ValueError):
        demo.capture(
            "entry-1",
            mem_type,
            "key",
            "value",
            "2027-06-01",
            "test",
            trust=trust,
            ttl_days=ttl_days,
        )


def test_consolidation_preserves_scope_and_lineage() -> None:
    entries = [
        demo.capture(
            f"episode-{index}",
            "episodic",
            "review",
            f"run {index}",
            f"2027-06-0{index}",
            "run_history",
            ttl_days=30,
            tags=["success"],
            permissions=["user-1"],
        )
        for index in (1, 2)
    ]
    consolidated = demo.consolidate_episodic(entries)

    assert len(consolidated) == 1
    assert consolidated[0].permissions == ["user-1"]
    assert consolidated[0].source_entry_ids == ["episode-1", "episode-2"]


def test_expiration_retires_entry_at_ttl_boundary() -> None:
    entry = demo.capture(
        "episode-1",
        "episodic",
        "review",
        "completed",
        "2027-06-01",
        "run_history",
        ttl_days=30,
    )

    assert demo.expire_entries([entry], "2027-07-01") == ["episode-1"]


def test_conflicts_quarantine_without_approved_update_path() -> None:
    entries = [_entry("old", "Python"), _entry("new", "Rust", "2027-06-02")]

    demo.resolve_conflicts(entries)

    assert all(entry.is_quarantined for entry in entries)
    assert demo.retrieve_memory(entries, requester_scope="user-1") == []


def test_approved_update_path_retires_older_value() -> None:
    entries = [_entry("old", "Python"), _entry("new", "Rust", "2027-06-02")]

    demo.resolve_conflicts(entries, auto_replace_keys={"preferred_language"})

    assert entries[0].is_retired
    assert not entries[1].is_retired


def test_deletion_follows_explicit_consolidation_lineage() -> None:
    source = demo.capture(
        "episode-1",
        "episodic",
        "review",
        "completed",
        "2027-06-01",
        "run_history",
        permissions=["user-1"],
    )
    duplicate = demo.capture(
        "episode-2",
        "episodic",
        "review",
        "completed again",
        "2027-06-02",
        "run_history",
        permissions=["user-1"],
    )
    consolidated = demo.consolidate_episodic([source, duplicate])[0]
    entries = [source, duplicate, consolidated]

    deleted = demo.delete_entry(entries, "episode-1", "user-1")

    assert set(deleted) == {"episode-1", consolidated.entry_id}
    assert [entry.entry_id for entry in entries] == ["episode-2"]


def test_validation_requires_repeated_isolated_trials() -> None:
    trials = [
        demo.MemoryTrial("task-1", "memory-a", 0.8, 0.7),
        demo.MemoryTrial("task-2", "memory-a", 0.9, 0.7),
        demo.MemoryTrial("task-3", "memory-b", 0.7, 0.7),
    ]

    result = demo.validate_memory(trials, min_delta=0.05, min_trials=2)

    assert result == {
        "keep": ["memory-a"],
        "prune": [],
        "insufficient": ["memory-b"],
    }
