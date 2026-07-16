"""Tests for the Chapter 9 bounded iterative retriever."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ch09_bounded_retrieval_demo as bounded  # noqa: E402
import ch09_rag_pipeline_demo as rag  # noqa: E402


def default_need() -> bounded.InformationNeed:
    """Return the answerable multi-hop teaching need."""
    return bounded.InformationNeed(
        "What safety review does Project Atlas require?",
        ("project atlas", "thermal runaway inspection"),
    )


def default_policy(**overrides) -> bounded.RetrievalPolicy:
    """Return the normal policy with selected fields overridden."""
    values = {
        "max_rounds": 2,
        "retrieval_budget": 2,
        "top_k": 1,
        "category": "research",
        "allowed_sources": frozenset(
            {"design_record", "safety_manual"}
        ),
    }
    values.update(overrides)
    return bounded.RetrievalPolicy(**values)


def test_multi_hop_query_refines_once_and_satisfies_coverage():
    index, embedder = bounded.build_sample_index()
    result = bounded.bounded_retrieve(
        default_need(),
        index,
        embedder,
        default_policy(),
        bounded.cobalt_refiner,
    )
    assert result.sufficient is True
    assert result.stop_reason is bounded.StopReason.COVERAGE_SATISFIED
    assert result.retrievals_used == 2
    assert [step.query for step in result.trace] == [
        "What safety review does Project Atlas require?",
        "cobalt batteries thermal runaway inspection",
    ]
    assert len({chunk.chunk_id for chunk in result.evidence}) == 2


def test_answerable_single_pass_query_stops_without_refinement():
    index, embedder = bounded.build_sample_index()
    need = bounded.InformationNeed(
        "Which project uses a cobalt battery?",
        ("project atlas", "cobalt battery"),
    )

    def fail_if_called(*args):
        raise AssertionError("refiner must not run after coverage passes")

    result = bounded.bounded_retrieve(
        need, index, embedder, default_policy(), fail_if_called
    )
    assert result.stop_reason is bounded.StopReason.COVERAGE_SATISFIED
    assert result.retrievals_used == 1


def test_unanswerable_query_returns_insufficient_evidence():
    index, embedder = bounded.build_sample_index()
    need = bounded.InformationNeed(
        "Who approved Project Atlas?",
        ("project atlas", "approval owner"),
    )
    result = bounded.bounded_retrieve(
        need,
        index,
        embedder,
        default_policy(),
        lambda *args: None,
    )
    assert result.sufficient is False
    assert result.stop_reason is bounded.StopReason.NO_FOLLOW_UP


def test_duplicate_follow_up_query_is_stopped():
    index, embedder = bounded.build_sample_index()

    def duplicate(need, query, evidence, missing):
        del need, evidence, missing
        return bounded.RefinementProposal(query, "No useful rewrite.")

    result = bounded.bounded_retrieve(
        default_need(), index, embedder, default_policy(), duplicate
    )
    assert result.stop_reason is bounded.StopReason.DUPLICATE_QUERY
    assert result.retrievals_used == 1


def test_budget_exhaustion_stops_before_follow_up():
    index, embedder = bounded.build_sample_index()
    result = bounded.bounded_retrieve(
        default_need(),
        index,
        embedder,
        default_policy(retrieval_budget=1),
        bounded.cobalt_refiner,
    )
    assert result.stop_reason is bounded.StopReason.BUDGET_EXHAUSTED
    assert result.retrievals_used == 1


def test_source_allowlist_refuses_otherwise_relevant_evidence():
    index, embedder = bounded.build_sample_index()
    result = bounded.bounded_retrieve(
        default_need(),
        index,
        embedder,
        default_policy(allowed_sources=frozenset({"design_record"})),
        bounded.cobalt_refiner,
    )
    assert result.sufficient is False
    assert result.trace[-1].refused_chunk_ids == ("battery_c0",)


def test_evidence_deduplicates_chunks_across_queries():
    docs = [
        {
            "doc_id": "complete",
            "text": "Project Atlas requires thermal runaway inspection.",
            "source": "design_record",
            "timestamp": "2027-05-01",
            "trust": 0.95,
            "category": "research",
        }
    ]
    chunks = rag.chunk_documents(rag.ingest_documents(docs))
    embedder = rag.SimpleEmbedder()
    embedder.fit(chunks)
    rag.embed_chunks(chunks, embedder)
    index = rag.VectorIndex()
    index.add(chunks)
    result = bounded.bounded_retrieve(
        default_need(), index, embedder, default_policy(), lambda *args: None
    )
    assert len(result.evidence) == 1
