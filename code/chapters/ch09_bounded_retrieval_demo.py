"""The AI Engineering Stack.
Chapter 9 - Bounded Iterative Retrieval.

Builds on the chapter's single-pass RAG components with an explicit
coverage check, bounded query refinement, evidence deduplication,
source allowlists, and auditable stop reasons.

Run from the project root:

    python code/chapters/ch09_bounded_retrieval_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from ch09_rag_pipeline_demo import (
    Chunk,
    SimpleEmbedder,
    VectorIndex,
    chunk_documents,
    embed_chunks,
    ingest_documents,
    rerank,
    retrieve,
)


class StopReason(str, Enum):
    """Terminal reasons emitted by the retrieval controller."""

    COVERAGE_SATISFIED = "coverage_satisfied"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DUPLICATE_QUERY = "duplicate_query"
    NO_FOLLOW_UP = "no_follow_up"


@dataclass(frozen=True)
class InformationNeed:
    """Question plus the evidence elements needed to answer it."""

    question: str
    required_terms: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalPolicy:
    """Deterministic limits and authority boundaries for the loop."""

    max_rounds: int = 2
    retrieval_budget: int = 2
    top_k: int = 1
    category: str | None = None
    allowed_sources: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        if self.retrieval_budget <= 0:
            raise ValueError("retrieval_budget must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True)
class RefinementProposal:
    """One proposed follow-up query and its evidence-based reason."""

    query: str
    reason: str


@dataclass(frozen=True)
class RetrievalStep:
    """Audit record for one retrieval round."""

    round_number: int
    query: str
    accepted_chunk_ids: tuple[str, ...]
    refused_chunk_ids: tuple[str, ...]
    missing_terms: tuple[str, ...]
    refinement_reason: str | None


@dataclass(frozen=True)
class BoundedRetrievalResult:
    """Terminal result with evidence, trace, and explicit stop reason."""

    sufficient: bool
    stop_reason: StopReason
    evidence: tuple[Chunk, ...]
    trace: tuple[RetrievalStep, ...]
    retrievals_used: int


Refiner = Callable[
    [InformationNeed, str, tuple[Chunk, ...], tuple[str, ...]],
    RefinementProposal | None,
]


def missing_terms(
    need: InformationNeed,
    evidence: tuple[Chunk, ...],
) -> tuple[str, ...]:
    """Return required evidence terms absent from accumulated chunks."""
    combined = " ".join(chunk.text for chunk in evidence).lower()
    return tuple(
        term for term in need.required_terms if term.lower() not in combined
    )


def bounded_retrieve(
    need: InformationNeed,
    index: VectorIndex,
    embedder: SimpleEmbedder,
    policy: RetrievalPolicy,
    refine: Refiner,
) -> BoundedRetrievalResult:
    """Retrieve, assess coverage, and refine within hard limits."""
    current_query = need.question
    query_history: set[str] = set()
    evidence_by_id: dict[str, Chunk] = {}
    trace: list[RetrievalStep] = []
    retrievals_used = 0

    for round_number in range(1, policy.max_rounds + 1):
        normalized = " ".join(current_query.lower().split())
        if normalized in query_history:
            return BoundedRetrievalResult(
                False,
                StopReason.DUPLICATE_QUERY,
                tuple(evidence_by_id.values()),
                tuple(trace),
                retrievals_used,
            )
        if retrievals_used >= policy.retrieval_budget:
            return BoundedRetrievalResult(
                False,
                StopReason.BUDGET_EXHAUSTED,
                tuple(evidence_by_id.values()),
                tuple(trace),
                retrievals_used,
            )

        query_history.add(normalized)
        retrievals_used += 1
        results = rerank(
            retrieve(
                current_query,
                index,
                embedder,
                top_k=policy.top_k,
                category_filter=policy.category,
            ),
            current_query,
        )
        accepted: list[str] = []
        refused: list[str] = []
        for result in results:
            chunk = result.chunk
            if (
                policy.allowed_sources
                and chunk.source not in policy.allowed_sources
            ):
                refused.append(chunk.chunk_id)
                continue
            if chunk.chunk_id not in evidence_by_id:
                evidence_by_id[chunk.chunk_id] = chunk
                accepted.append(chunk.chunk_id)

        evidence = tuple(evidence_by_id.values())
        missing = missing_terms(need, evidence)
        if not missing:
            trace.append(
                RetrievalStep(
                    round_number,
                    current_query,
                    tuple(accepted),
                    tuple(refused),
                    (),
                    None,
                )
            )
            return BoundedRetrievalResult(
                True,
                StopReason.COVERAGE_SATISFIED,
                evidence,
                tuple(trace),
                retrievals_used,
            )

        if (
            round_number >= policy.max_rounds
            or retrievals_used >= policy.retrieval_budget
        ):
            trace.append(
                RetrievalStep(
                    round_number,
                    current_query,
                    tuple(accepted),
                    tuple(refused),
                    missing,
                    None,
                )
            )
            return BoundedRetrievalResult(
                False,
                StopReason.BUDGET_EXHAUSTED,
                evidence,
                tuple(trace),
                retrievals_used,
            )

        proposal = refine(need, current_query, evidence, missing)
        trace.append(
            RetrievalStep(
                round_number,
                current_query,
                tuple(accepted),
                tuple(refused),
                missing,
                proposal.reason if proposal else None,
            )
        )
        if proposal is None or not proposal.query.strip():
            return BoundedRetrievalResult(
                False,
                StopReason.NO_FOLLOW_UP,
                evidence,
                tuple(trace),
                retrievals_used,
            )
        current_query = proposal.query

    raise AssertionError("validated loop bounds must return a terminal result")


SAMPLE_DOCS = [
    {
        "doc_id": "atlas",
        "text": (
            "Project Atlas uses a cobalt battery in its field sensor. "
            "The design record identifies cobalt chemistry as the relevant "
            "component family."
        ),
        "source": "design_record",
        "timestamp": "2027-05-01",
        "trust": 0.95,
        "category": "research",
    },
    {
        "doc_id": "battery",
        "text": (
            "Cobalt batteries require a thermal runaway inspection before "
            "deployment. The inspection result must be retained."
        ),
        "source": "safety_manual",
        "timestamp": "2027-05-15",
        "trust": 0.98,
        "category": "research",
    },
]


def build_sample_index() -> tuple[VectorIndex, SimpleEmbedder]:
    """Build the deterministic two-document teaching index."""
    chunks = chunk_documents(
        ingest_documents(SAMPLE_DOCS), target_size=60, overlap=0
    )
    embedder = SimpleEmbedder()
    embedder.fit(chunks)
    embed_chunks(chunks, embedder)
    index = VectorIndex()
    index.add(chunks)
    return index, embedder


def cobalt_refiner(
    need: InformationNeed,
    query: str,
    evidence: tuple[Chunk, ...],
    missing: tuple[str, ...],
) -> RefinementProposal | None:
    """Propose one follow-up from the component named in evidence."""
    del need, query
    combined = " ".join(chunk.text for chunk in evidence).lower()
    if "cobalt" in combined and "thermal runaway inspection" in missing:
        return RefinementProposal(
            "cobalt batteries thermal runaway inspection",
            "The first result names the component but not its safety review.",
        )
    return None


def main() -> None:
    """Run one answerable multi-hop retrieval case."""
    index, embedder = build_sample_index()
    need = InformationNeed(
        "What safety review does Project Atlas require?",
        ("project atlas", "thermal runaway inspection"),
    )
    policy = RetrievalPolicy(
        max_rounds=2,
        retrieval_budget=2,
        top_k=1,
        category="research",
        allowed_sources=frozenset({"design_record", "safety_manual"}),
    )
    result = bounded_retrieve(
        need, index, embedder, policy, cobalt_refiner
    )
    print("Chapter 9 - Bounded Iterative Retrieval")
    for step in result.trace:
        print(
            f"round={step.round_number} query={step.query!r} "
            f"accepted={step.accepted_chunk_ids} "
            f"missing={step.missing_terms}"
        )
    print(f"sufficient={result.sufficient}")
    print(f"stop_reason={result.stop_reason.value}")
    print(f"retrievals_used={result.retrievals_used}")


if __name__ == "__main__":
    main()
