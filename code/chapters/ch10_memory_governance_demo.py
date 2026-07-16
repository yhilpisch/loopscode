"""The AI Engineering Stack.
Chapter 10 - Memory and Persistent State.

Demonstrates governed memory types, the five-stage lifecycle
(capture, consolidate, store, retrieve, prune), stale and conflict
detection, privacy and deletion, and outcome-based validation of
memory value. The script runs in sketch mode by default and prints
memory entries, consolidation results, expiration actions, conflict
resolution logs, and outcome validation summaries without making
API calls. Set RUN_LIVE to 1 and ensure OPENAI_API_KEY is set to
exercise the model-backed paths.

Run from the project root:

    python code/chapters/ch10_memory_governance_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from datetime import datetime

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


# ------------------------------------------------------------------
# Memory entry model
# ------------------------------------------------------------------


@dataclass
class MemoryEntry:
    """One governed memory item."""

    entry_id: str
    mem_type: str  # "semantic", "episodic", "procedural"
    key: str  # lookup key or topic
    value: str  # the fact, event, or procedure
    timestamp: str  # ISO format creation date
    provenance: str  # what produced this entry
    trust: float = 0.5  # confidence in the entry
    ttl_days: int | None = None  # expiration in days
    is_stale: bool = False
    is_quarantined: bool = False
    is_retired: bool = False
    tags: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    source_entry_ids: list[str] = field(default_factory=list)


# ------------------------------------------------------------------
# Capture stage
# ------------------------------------------------------------------


def capture(
    entry_id: str,
    mem_type: str,
    key: str,
    value: str,
    timestamp: str,
    provenance: str,
    trust: float = 0.5,
    ttl_days: int | None = None,
    tags: list[str] | None = None,
    permissions: list[str] | None = None,
) -> MemoryEntry:
    """Validate and create a memory entry from a capture event."""
    allowed_types = {"semantic", "episodic", "procedural"}
    if mem_type not in allowed_types:
        raise ValueError(f"unsupported memory type: {mem_type}")
    if not all((entry_id.strip(), key.strip(), value.strip(), provenance.strip())):
        raise ValueError("entry ID, key, value, and provenance are required")
    datetime.fromisoformat(timestamp)
    if not 0.0 <= trust <= 1.0:
        raise ValueError("trust must be between 0.0 and 1.0")
    if ttl_days is not None and ttl_days < 0:
        raise ValueError("ttl_days cannot be negative")
    return MemoryEntry(
        entry_id=entry_id,
        mem_type=mem_type,
        key=key,
        value=value,
        timestamp=timestamp,
        provenance=provenance,
        trust=trust,
        ttl_days=ttl_days,
        tags=list(tags or []),
        permissions=list(permissions or []),
        source_entry_ids=[entry_id],
    )


# ------------------------------------------------------------------
# Consolidation stage
# ------------------------------------------------------------------


def consolidate_episodic(
    entries: list[MemoryEntry],
) -> list[MemoryEntry]:
    """Merge episodic entries with the same key into summaries."""
    grouped: dict[tuple[str, tuple[str, ...]], list[MemoryEntry]] = {}
    for entry in entries:
        if entry.mem_type != "episodic":
            continue
        scope = tuple(sorted(entry.permissions))
        grouped.setdefault((entry.key, scope), []).append(entry)
    consolidated: list[MemoryEntry] = []
    for (key, scope), group in grouped.items():
        if len(group) == 1:
            consolidated.append(group[0])
            continue
        successes = sum(1 for e in group if "success" in e.tags)
        failures = sum(1 for e in group if "failure" in e.tags)
        unresolved = len(group) - successes - failures
        latest = max(
            group, key=lambda e: datetime.fromisoformat(e.timestamp)
        )
        finite_ttls = [e.ttl_days for e in group if e.ttl_days is not None]
        ttl_days = min(finite_ttls) if finite_ttls else None
        digest = hashlib.sha256(
            f"{key}|{'|'.join(scope)}".encode()
        ).hexdigest()[:8]
        consolidated.append(
            MemoryEntry(
                entry_id=f"consolidated-{digest}",
                mem_type="episodic",
                key=key,
                value=(
                    f"{len(group)} runs: "
                    f"{successes} succeeded, "
                    f"{failures} failed, "
                    f"{unresolved} unresolved. "
                    f"Latest: {latest.value}"
                ),
                timestamp=latest.timestamp,
                provenance="consolidation",
                trust=min(e.trust for e in group),
                ttl_days=ttl_days,
                tags=sorted({tag for e in group for tag in e.tags}),
                permissions=list(scope),
                source_entry_ids=[e.entry_id for e in group],
            )
        )
    # Preserve non-episodic entries unchanged
    non_episodic = [
        e for e in entries if e.mem_type != "episodic"
    ]
    return consolidated + non_episodic


# ------------------------------------------------------------------
# Forgetting and expiration
# ------------------------------------------------------------------


def expire_entries(
    entries: list[MemoryEntry],
    reference_date: str = "2027-07-01",
) -> list[str]:
    """Retire entries whose TTL has elapsed."""
    ref = datetime.fromisoformat(reference_date)
    retired: list[str] = []
    for entry in entries:
        if entry.ttl_days is None or entry.is_retired:
            continue
        created = datetime.fromisoformat(entry.timestamp)
        age_days = (ref - created).days
        if age_days >= entry.ttl_days:
            entry.is_retired = True
            retired.append(entry.entry_id)
    return retired


# ------------------------------------------------------------------
# Stale and conflict detection
# ------------------------------------------------------------------


def mark_stale(
    entries: list[MemoryEntry],
    cutoff_date: str = "2027-06-01",
) -> list[str]:
    """Flag entries older than the cutoff as potentially stale."""
    flagged: list[str] = []
    for entry in entries:
        if entry.is_retired:
            continue
        if datetime.fromisoformat(entry.timestamp) < datetime.fromisoformat(
            cutoff_date
        ):
            entry.is_stale = True
            flagged.append(entry.entry_id)
    return flagged


def resolve_conflicts(
    entries: list[MemoryEntry],
    auto_replace_keys: set[str] | None = None,
) -> list[str]:
    """Apply an explicit replacement policy or quarantine conflicts."""
    replaceable = auto_replace_keys or set()
    grouped: dict[tuple[str, str], list[MemoryEntry]] = {}
    for entry in entries:
        if entry.is_retired:
            continue
        grouped.setdefault(
            (entry.mem_type, entry.key), []
        ).append(entry)
    actions: list[str] = []
    for (mtype, key), group in grouped.items():
        if len(group) <= 1:
            continue
        distinct_values = {e.value for e in group}
        if len(distinct_values) <= 1:
            continue  # same value, no conflict
        if mtype == "semantic" and key in replaceable:
            winner = max(
                group, key=lambda e: datetime.fromisoformat(e.timestamp)
            )
            for e in group:
                if e is not winner:
                    e.is_retired = True
                    actions.append(
                        f"Retired {e.entry_id} "
                        f"(lost to {winner.entry_id})"
                    )
        else:
            for e in group:
                e.is_quarantined = True
                actions.append(
                    f"Quarantined {e.entry_id} "
                    f"(conflict on {key})"
                )
    return actions


# ------------------------------------------------------------------
# Privacy and deletion
# ------------------------------------------------------------------


def delete_entry(
    entries: list[MemoryEntry],
    entry_id: str,
    requester_scope: str,
) -> list[str]:
    """Erase an entry if the requester has permission.

    Returns a list of deleted entry IDs, including consolidated
    entries that incorporated the target.
    """
    target = next(
        (e for e in entries if e.entry_id == entry_id), None
    )
    if target is None:
        return []
    if requester_scope not in target.permissions:
        return []  # permission denied, no deletion
    deleted = [target.entry_id]
    deleted.extend(
        entry.entry_id
        for entry in entries
        if target.entry_id in entry.source_entry_ids
        and entry.entry_id != target.entry_id
    )
    deleted_set = set(deleted)
    entries[:] = [e for e in entries if e.entry_id not in deleted_set]
    return deleted


# ------------------------------------------------------------------
# Outcome-based validation
# ------------------------------------------------------------------


@dataclass
class MemoryTrial:
    """A paired trial that isolates one memory entry."""

    task_id: str
    memory_entry_id: str
    score_with_entry: float
    score_without_entry: float

    @property
    def delta(self) -> float:
        """How much memory helped (positive) or hurt (negative)."""
        return (
            self.score_with_entry
            - self.score_without_entry
        )


def validate_memory(
    trials: list[MemoryTrial],
    min_delta: float = 0.02,
    min_trials: int = 2,
) -> dict[str, list[str]]:
    """Screen isolated entries using repeated paired trials."""
    if min_trials <= 0:
        raise ValueError("min_trials must be positive")
    entry_deltas: dict[str, list[float]] = {}
    for trial in trials:
        entry_deltas.setdefault(trial.memory_entry_id, []).append(
            trial.delta
        )
    keep: list[str] = []
    prune: list[str] = []
    insufficient: list[str] = []
    for entry_id, deltas in entry_deltas.items():
        if len(deltas) < min_trials:
            insufficient.append(entry_id)
            continue
        avg_delta = sum(deltas) / len(deltas)
        if avg_delta >= min_delta:
            keep.append(entry_id)
        else:
            prune.append(entry_id)
    return {
        "keep": keep,
        "prune": prune,
        "insufficient": insufficient,
    }


# ------------------------------------------------------------------
# Retrieval stage (with privacy gate)
# ------------------------------------------------------------------


def retrieve_memory(
    entries: list[MemoryEntry],
    mem_type: str | None = None,
    key: str | None = None,
    requester_scope: str = "",
    include_stale: bool = False,
) -> list[MemoryEntry]:
    """Retrieve memory entries with privacy gate and filtering."""
    results: list[MemoryEntry] = []
    for entry in entries:
        if entry.is_retired or entry.is_quarantined:
            continue
        if not include_stale and entry.is_stale:
            continue
        if mem_type and entry.mem_type != mem_type:
            continue
        if key and entry.key != key:
            continue
        # Privacy gate: default deny
        if requester_scope not in entry.permissions:
            continue
        results.append(entry)
    return results


# ------------------------------------------------------------------
# Demo: research case study
# ------------------------------------------------------------------


def demo_research_case() -> None:
    """Demonstrate governed memory for the research workflow."""
    print("=" * 60)
    print("Research and Knowledge Workflow: Memory Demo")
    print("=" * 60)

    # --- Capture stage ---
    entries: list[MemoryEntry] = [
        capture(
            entry_id="sem-001",
            mem_type="semantic",
            key="preferred_language",
            value="Python",
            timestamp="2027-05-15",
            provenance="user_statement",
            trust=0.95,
            ttl_days=365,
            permissions=["research_user"],
        ),
        capture(
            entry_id="sem-002",
            mem_type="semantic",
            key="preferred_format",
            value="concise summaries",
            timestamp="2027-05-20",
            provenance="user_statement",
            trust=0.90,
            ttl_days=180,
            permissions=["research_user"],
        ),
        capture(
            entry_id="epi-001",
            mem_type="episodic",
            key="literature_review",
            value="RAG pipeline query about sampling methods",
            timestamp="2027-06-10",
            provenance="run_42",
            trust=0.70,
            ttl_days=90,
            tags=["success"],
            permissions=["research_user"],
        ),
        capture(
            entry_id="epi-002",
            mem_type="episodic",
            key="literature_review",
            value="RAG pipeline query about evaluation metrics",
            timestamp="2027-06-15",
            provenance="run_43",
            trust=0.65,
            ttl_days=90,
            tags=["success"],
            permissions=["research_user"],
        ),
        capture(
            entry_id="epi-003",
            mem_type="episodic",
            key="literature_review",
            value="RAG pipeline query about variance reduction",
            timestamp="2027-06-20",
            provenance="run_44",
            trust=0.60,
            ttl_days=90,
            tags=["failure"],
            permissions=["research_user"],
        ),
        capture(
            entry_id="proc-001",
            mem_type="procedural",
            key="review_template",
            value="Use structured extraction then rerank by trust",
            timestamp="2027-04-01",
            provenance="consolidation",
            trust=0.80,
            ttl_days=300,
            permissions=["research_user"],
        ),
    ]

    print(f"\nCaptured {len(entries)} memory entries:")
    for e in entries:
        print(
            f"  {e.entry_id} [{e.mem_type}] "
            f"key={e.key} trust={e.trust:.2f}"
        )

    # --- Consolidation stage ---
    consolidated = consolidate_episodic(entries)
    episodic_after = [
        e for e in consolidated if e.mem_type == "episodic"
    ]
    print(f"\nConsolidation: {len(entries)} -> "
          f"{len(consolidated)} entries")
    print(f"  Episodic entries merged: "
          f"{len([e for e in entries if e.mem_type == 'episodic'])}"
          f" -> {len(episodic_after)}")
    for e in episodic_after:
        print(f"  {e.entry_id}: {e.value}")

    # --- Expiration stage ---
    expired = expire_entries(consolidated, "2027-07-01")
    print(f"\nExpired entries: {expired}")

    # --- Stale check ---
    stale = mark_stale(consolidated, "2027-06-01")
    print(f"Stale-flagged entries: {stale}")

    # --- Conflict resolution ---
    # Add a conflicting semantic entry
    consolidated.append(
        capture(
            entry_id="sem-001b",
            mem_type="semantic",
            key="preferred_language",
            value="Rust",
            timestamp="2027-06-25",
            provenance="user_statement",
            trust=0.95,
            ttl_days=365,
            permissions=["research_user"],
        )
    )
    conflicts = resolve_conflicts(
        consolidated, auto_replace_keys={"preferred_language"}
    )
    print(f"\nConflict resolution actions: {conflicts}")

    # --- Retrieval with privacy gate ---
    retrieved = retrieve_memory(
        consolidated,
        mem_type="semantic",
        requester_scope="research_user",
    )
    print(f"\nRetrieved semantic entries for research_user: "
          f"{len(retrieved)}")
    for e in retrieved:
        print(f"  {e.entry_id}: {e.key}={e.value}")

    # Privacy gate: wrong scope
    leaked = retrieve_memory(
        consolidated,
        mem_type="semantic",
        requester_scope="other_user",
    )
    print(f"Retrieved for other_user (should be 0): "
          f"{len(leaked)}")

    # --- Deletion ---
    deleted = delete_entry(
        consolidated, "sem-002", "research_user"
    )
    print(f"\nDeletion of sem-002: {deleted}")

    # --- Outcome validation ---
    trials = [
        MemoryTrial(
            task_id="task-A",
            memory_entry_id="sem-001b",
            score_with_entry=0.88,
            score_without_entry=0.72,
        ),
        MemoryTrial(
            task_id="task-B",
            memory_entry_id="sem-001b",
            score_with_entry=0.91,
            score_without_entry=0.80,
        ),
        MemoryTrial(
            task_id="task-C",
            memory_entry_id="proc-001",
            score_with_entry=0.75,
            score_without_entry=0.74,
        ),
    ]
    verdict = validate_memory(trials, min_delta=0.02)
    print(f"\nOutcome validation:")
    print(f"  Keep: {verdict['keep']}")
    print(f"  Prune: {verdict['prune']}")
    print(f"  Insufficient trials: {verdict['insufficient']}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main() -> None:
    """Run the memory governance demo."""
    print("The AI Engineering Stack")
    print("Chapter 10 - Memory and Persistent State")
    print(f"RUN_LIVE={RUN_LIVE}, MODEL={MODEL}")
    print()

    demo_research_case()

    print("\n" + "=" * 60)
    print("Demo complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
