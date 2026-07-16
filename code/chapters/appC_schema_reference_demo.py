"""The AI Engineering Stack.
Appendix C - API and Schema Reference.

Prints the canonical record fields and representative serialized values
from Chapters 26 through 31. The chapter modules remain the source of
truth; this script imports them instead of duplicating their dataclasses.

Run from the project root:
    python code/chapters/appC_schema_reference_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from enum import Enum
from typing import Any

from ch26_analytical_core import AnalyticalReport, AnalyticalSignal
from ch27_llm_workflow import (
    AnomalyReport,
    CoherenceReview,
    Interpretation,
    Rationale,
    ReviewRecord,
)
from ch28_testing_program import TierStatus, Verdict
from ch29_autonomous_loop import (
    CycleRecord,
    LoopPhase,
    OrderCandidateRecord,
)
from ch29_practice_order_demo import ApprovalRecord
from ch30_bounded_adaptation import (
    AdaptationProposal,
    AdjudicatedOutcome,
    AuditRecord,
    UpdateStatus,
)
from ch31_operations_playbook import (
    DashboardSnapshot,
    OperationsLogger,
    RecoveryProcedure,
    ScheduleDecision,
)
from oanda_practice import PracticeOrder


RECORD_GROUPS: dict[str, tuple[type[Any], ...]] = {
    "Chapter 26 - analytical": (AnalyticalSignal, AnalyticalReport),
    "Chapter 27 - review": (
        Interpretation,
        Rationale,
        AnomalyReport,
        CoherenceReview,
        ReviewRecord,
    ),
    "Chapter 29 - persistence": (CycleRecord, OrderCandidateRecord),
    "Chapter 29 - Practice execution": (ApprovalRecord, PracticeOrder),
    "Chapter 30 - adaptation": (
        AdjudicatedOutcome,
        AdaptationProposal,
        AuditRecord,
    ),
    "Chapter 31 - operations": (
        ScheduleDecision,
        OperationsLogger,
        RecoveryProcedure,
        DashboardSnapshot,
    ),
}


def enum_values(enum_type: type[Enum]) -> list[str]:
    """Return the serialized values of an enum."""
    return [str(member.value) for member in enum_type]


def schema_fields(record_type: type[Any]) -> list[str]:
    """Return dataclass field names in declared order."""
    return [item.name for item in fields(record_type)]


def serializable(value: Any) -> Any:
    """Convert nested dataclasses and enums to JSON-compatible values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def representative_records() -> dict[str, Any]:
    """Build one representative record at each capstone boundary."""
    signal = AnalyticalSignal(
        instrument="EUR_USD",
        direction="long",
        score=0.72,
        confidence=0.68,
        rationale="positive momentum with confirming RSI",
    )
    report = AnalyticalReport(
        instrument="EUR_USD",
        features={"momentum_z": 1.2, "rsi": 58.0, "volatility": 0.004},
        signal=signal,
        source="cache",
    )
    interpretation = Interpretation(
        instrument="EUR_USD",
        direction_assessment="long",
        score_reading="rule strength is above the configured threshold",
        stability_reading="direction agrees across most subwindows",
        key_features=["momentum_z", "rsi"],
    )
    rationale = Rationale(
        instrument="EUR_USD",
        summary="The analytical rule emits a long direction.",
        market_context="Synthetic offline candle fixture.",
        risk_factors=["stability is not a probability"],
        recommendation="review",
    )
    anomaly = AnomalyReport(
        instrument="EUR_USD",
        anomalies_found=False,
        anomaly_types=[],
        description="No configured anomaly was detected.",
        severity="low",
    )
    coherence = CoherenceReview(
        universe_size=2,
        directional_signals=1,
        majority_direction="long",
        agreement_ratio=1.0,
        assessment="One directional signal; no market-coherence claim.",
    )
    review = ReviewRecord(
        interpretations=[interpretation],
        rationales=[rationale],
        anomalies=[anomaly],
        coherence=coherence,
        final_state="DONE",
    )
    cycle = CycleRecord(
        cycle=1,
        phase=LoopPhase.DONE.value,
        timestamp="2027-01-15T08:00:00Z",
        instruments=1,
        verdicts={"EUR_USD": Verdict.PASS.value},
        order_candidates_created=1,
        review_final_state="DONE",
    )
    candidate = OrderCandidateRecord(
        candidate_id="cycle-1:EUR_USD:long",
        instrument="EUR_USD",
        direction="long",
        score=0.72,
        stability_proxy=0.68,
        units=100,
        reference_price=1.085,
        stop_loss=1.08,
        take_profit=1.095,
        cycle=1,
    )
    approval = ApprovalRecord(
        candidate_id=candidate.candidate_id,
        operator="book-reader",
        approved_at="2027-01-15T08:05:00Z",
    )
    order = PracticeOrder(
        candidate_id=candidate.candidate_id,
        instrument=candidate.instrument,
        units=1,
        stop_loss="1.08000",
        take_profit="1.09500",
    )
    outcome = AdjudicatedOutcome(
        outcome_id="heldout-001",
        instrument="EUR_USD",
        score=0.72,
        stability_proxy=0.68,
        direction_correct=True,
        source="held_out_replay",
        policy_version="policy-v1",
    )
    proposal = AdaptationProposal(
        target="score_threshold",
        direction=1.0,
        reason="accepted error rate exceeded the configured band",
        evidence_ids=(outcome.outcome_id,),
        evidence_sources=(outcome.source,),
    )
    audit = AuditRecord(
        cycle=2,
        target="score_threshold",
        old_value=0.6,
        proposed_value=0.62,
        applied_value=0.62,
        status=UpdateStatus.APPLIED,
        reason=proposal.reason,
        evidence_ids=proposal.evidence_ids,
        evidence_sources=proposal.evidence_sources,
    )
    return {
        "AnalyticalReport": report,
        "ReviewRecord": review,
        "CycleRecord": cycle,
        "OrderCandidateRecord": candidate,
        "ApprovalRecord": approval,
        "PracticeOrder": order,
        "AdjudicatedOutcome": outcome,
        "AdaptationProposal": proposal,
        "AuditRecord": audit,
    }


def main() -> None:
    """Print field inventories, enum values, and representative records."""
    print("=== Canonical field inventory ===")
    for group, record_types in RECORD_GROUPS.items():
        print(f"\n{group}")
        for record_type in record_types:
            print(f"  {record_type.__name__}: {schema_fields(record_type)}")

    print("\n=== Decision values ===")
    for enum_type in (Verdict, TierStatus, LoopPhase, UpdateStatus):
        print(f"  {enum_type.__name__}: {enum_values(enum_type)}")

    print("\n=== Representative serialized records ===")
    payload = {
        name: serializable(asdict(record))
        for name, record in representative_records().items()
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
