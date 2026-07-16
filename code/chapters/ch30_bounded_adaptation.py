"""The AI Engineering Stack.
Chapter 30 - Bounded Automatic Adaptation.

Demonstrates bounded policy updates from labeled, held-out analytical
outcomes. The Chapter 26 ``confidence`` field is treated as a
stability proxy, never as a probability of profit. Each proposal
carries evidence identifiers and source provenance, targets a small
allowlist, and changes at most one declared step. The adapter exposes
an evaluator built from the current policy so threshold changes affect
an executable consumer.

Rollback is intentionally narrow: only the most recently applied
cycle can be restored, and only local policy values are affected. The
module neither changes permissions nor submits orders.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ch26_analytical_core import AnalyticalReport  # noqa: E402
from ch28_testing_program import CapstoneEvaluator, Verdict  # noqa: E402

SCORE_THRESHOLD_MIN = 0.50
SCORE_THRESHOLD_MAX = 0.80
SCORE_THRESHOLD_STEP = 0.02
SCORE_THRESHOLD_INIT = 0.60

STABILITY_THRESHOLD_MIN = 0.50
STABILITY_THRESHOLD_MAX = 0.80
STABILITY_THRESHOLD_STEP = 0.02
STABILITY_THRESHOLD_INIT = 0.60

CUTOFF_MIN = 0.45
CUTOFF_MAX = 0.80
CUTOFF_STEP = 0.02
CUTOFF_INIT = 0.55

MIN_OUTCOMES_FOR_TRIGGER = 30
MAX_ADAPTATIONS_PER_CYCLE = 3
MAX_TOTAL_ADAPTATIONS = 20

PROTECTED_CONTROLS = frozenset(
    {
        "execution_endpoint",
        "account_type",
        "instrument_universe",
        "human_review_requirement",
        "position_limit",
    }
)

INSTRUMENT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "major": ("EUR_USD", "GBP_USD", "USD_JPY", "AUD_USD", "USD_CAD"),
    "cross": ("EUR_GBP", "EUR_JPY", "GBP_JPY"),
    "metal": ("XAU_USD",),
}


class UpdateStatus(Enum):
    """Disposition of one policy proposal."""

    APPLIED = "applied"
    REFUSED = "refused"
    SKIPPED = "skipped"
    ROLLED_BACK = "rolled_back"


@dataclass(frozen=True)
class TargetSpec:
    """Immutable bounds for one adaptable policy value."""

    minimum: float
    maximum: float
    max_step: float

    def bounded(self, current: float, proposed: float) -> float:
        stepped = max(
            current - self.max_step,
            min(current + self.max_step, proposed),
        )
        bounded = max(self.minimum, min(self.maximum, stepped))
        return round(bounded, 10)


@dataclass(frozen=True)
class AdjudicatedOutcome:
    """One labeled replay or operator-adjudicated analytical signal."""

    outcome_id: str
    instrument: str
    score: float
    stability_proxy: float
    direction_correct: bool
    source: str
    policy_version: str

    def __post_init__(self) -> None:
        if self.source not in {"held_out_replay", "operator_adjudication"}:
            raise ValueError("outcome source is not eligible for adaptation")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be bounded")
        if not 0.0 <= self.stability_proxy <= 1.0:
            raise ValueError("stability proxy must be bounded")


class OutcomeCollector:
    """Deduplicate labeled outcomes and expose policy diagnostics."""

    def __init__(self, minimum: int = MIN_OUTCOMES_FOR_TRIGGER) -> None:
        self._minimum = minimum
        self._outcomes: dict[str, AdjudicatedOutcome] = {}

    def add(self, outcome: AdjudicatedOutcome) -> None:
        existing = self._outcomes.get(outcome.outcome_id)
        if existing is not None and existing != outcome:
            raise ValueError("outcome identifier reused with different evidence")
        self._outcomes[outcome.outcome_id] = outcome

    @property
    def outcomes(self) -> tuple[AdjudicatedOutcome, ...]:
        return tuple(self._outcomes.values())

    @property
    def count(self) -> int:
        return len(self._outcomes)

    @property
    def ready(self) -> bool:
        return self.count >= self._minimum

    def policy_metrics(
        self, score_threshold: float, stability_threshold: float,
    ) -> dict[str, float]:
        """Return descriptive error rates for the current labeled set."""
        if not self._outcomes:
            return {
                "accepted_error_rate": 0.0,
                "missed_correct_rate": 0.0,
                "coverage": 0.0,
            }
        values = self.outcomes
        accepted = [
            item
            for item in values
            if item.score >= score_threshold
            and item.stability_proxy >= stability_threshold
        ]
        rejected = [item for item in values if item not in accepted]
        accepted_errors = sum(not item.direction_correct for item in accepted)
        missed_correct = sum(item.direction_correct for item in rejected)
        return {
            "accepted_error_rate": (
                accepted_errors / len(accepted) if accepted else 0.0
            ),
            "missed_correct_rate": (
                missed_correct / len(rejected) if rejected else 0.0
            ),
            "coverage": len(accepted) / len(values),
        }

    def category_error_rate(self, category: str) -> float | None:
        instruments = set(INSTRUMENT_CATEGORIES[category])
        selected = [item for item in self.outcomes if item.instrument in instruments]
        if len(selected) < 10:
            return None
        return sum(not item.direction_correct for item in selected) / len(selected)


@dataclass(frozen=True)
class AdaptationProposal:
    """One attributed, bounded policy proposal."""

    target: str
    direction: float
    reason: str
    evidence_ids: tuple[str, ...]
    evidence_sources: tuple[str, ...]


@dataclass(frozen=True)
class AuditRecord:
    """One append-only in-memory adaptation record."""

    cycle: int
    target: str
    old_value: float
    proposed_value: float
    applied_value: float | None
    status: UpdateStatus
    reason: str
    evidence_ids: tuple[str, ...]
    evidence_sources: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["status"] = self.status.value
        return record


class BoundedAdapter:
    """Apply small allowlisted updates from fresh labeled evidence."""

    def __init__(self, collector: OutcomeCollector | None = None) -> None:
        self.collector = collector or OutcomeCollector()
        self._specs = self._target_specs()
        self._values = {
            "score_threshold": SCORE_THRESHOLD_INIT,
            "stability_threshold": STABILITY_THRESHOLD_INIT,
            "cutoff_major": CUTOFF_INIT,
            "cutoff_cross": CUTOFF_INIT,
            "cutoff_metal": CUTOFF_INIT,
        }
        self._audit: list[AuditRecord] = []
        self._snapshots: dict[int, dict[str, float]] = {}
        self._last_applied_cycle: int | None = None
        self._processed_ids: set[str] = set()
        self._total_applied = 0

    @staticmethod
    def _target_specs() -> dict[str, TargetSpec]:
        return {
            "score_threshold": TargetSpec(
                SCORE_THRESHOLD_MIN,
                SCORE_THRESHOLD_MAX,
                SCORE_THRESHOLD_STEP,
            ),
            "stability_threshold": TargetSpec(
                STABILITY_THRESHOLD_MIN,
                STABILITY_THRESHOLD_MAX,
                STABILITY_THRESHOLD_STEP,
            ),
            "cutoff_major": TargetSpec(CUTOFF_MIN, CUTOFF_MAX, CUTOFF_STEP),
            "cutoff_cross": TargetSpec(CUTOFF_MIN, CUTOFF_MAX, CUTOFF_STEP),
            "cutoff_metal": TargetSpec(CUTOFF_MIN, CUTOFF_MAX, CUTOFF_STEP),
        }

    @property
    def values(self) -> dict[str, float]:
        return dict(self._values)

    @property
    def audit_trail(self) -> list[AuditRecord]:
        return list(self._audit)

    def evaluator(self) -> CapstoneEvaluator:
        """Build the executable evaluator that consumes current values."""
        return CapstoneEvaluator(
            score_threshold=self._values["score_threshold"],
            confidence_threshold=self._values["stability_threshold"],
        )

    def candidate_allowed(self, report: AnalyticalReport) -> bool:
        """Apply evaluator and category cutoff to one analytical report."""
        if self.evaluator().evaluate(report.signal) is not Verdict.PASS:
            return False
        category = self._category(report.instrument)
        return report.signal.score >= self._values[f"cutoff_{category}"]

    @staticmethod
    def _category(instrument: str) -> str:
        for category, instruments in INSTRUMENT_CATEGORIES.items():
            if instrument in instruments:
                return category
        raise ValueError(f"instrument has no declared category: {instrument}")

    def proposals(self) -> list[AdaptationProposal]:
        """Derive proposals only when a fresh eligible batch is ready."""
        fresh = [
            item
            for item in self.collector.outcomes
            if item.outcome_id not in self._processed_ids
        ]
        if not self.collector.ready or len(fresh) < MIN_OUTCOMES_FOR_TRIGGER:
            return []
        ids = tuple(item.outcome_id for item in fresh)
        sources = tuple(sorted({item.source for item in fresh}))
        metrics = self.collector.policy_metrics(
            self._values["score_threshold"],
            self._values["stability_threshold"],
        )
        proposals: list[AdaptationProposal] = []
        if metrics["accepted_error_rate"] > 0.30:
            proposals.extend(
                [
                    AdaptationProposal(
                        "score_threshold",
                        1.0,
                        "held-out accepted-error rate exceeded 0.30",
                        ids,
                        sources,
                    ),
                    AdaptationProposal(
                        "stability_threshold",
                        1.0,
                        "held-out accepted-error rate exceeded 0.30",
                        ids,
                        sources,
                    ),
                ]
            )
        elif metrics["missed_correct_rate"] > 0.55:
            proposals.append(
                AdaptationProposal(
                    "score_threshold",
                    -1.0,
                    "held-out missed-correct rate exceeded 0.55",
                    ids,
                    sources,
                )
            )
        for category in INSTRUMENT_CATEGORIES:
            error_rate = self.collector.category_error_rate(category)
            if error_rate is not None and error_rate > 0.40:
                proposals.append(
                    AdaptationProposal(
                        f"cutoff_{category}",
                        1.0,
                        f"{category} labeled error rate exceeded 0.40",
                        ids,
                        sources,
                    )
                )
        return proposals

    def adapt(self, cycle: int) -> list[AuditRecord]:
        """Apply at most the declared number of allowlisted proposals."""
        proposals = self.proposals()
        if not proposals:
            return []
        self._snapshots[cycle] = dict(self._values)
        records: list[AuditRecord] = []
        applied_this_cycle = 0
        for proposal in proposals:
            if proposal.target in PROTECTED_CONTROLS:
                record = self._record_refusal(cycle, proposal, "protected control")
            elif proposal.target not in self._specs:
                record = self._record_refusal(
                    cycle, proposal, "target not allowlisted"
                )
            elif (
                applied_this_cycle >= MAX_ADAPTATIONS_PER_CYCLE
                or self._total_applied >= MAX_TOTAL_ADAPTATIONS
            ):
                record = self._record_refusal(
                    cycle, proposal, "adaptation limit reached"
                )
            else:
                old = self._values[proposal.target]
                spec = self._specs[proposal.target]
                proposed = old + proposal.direction * spec.max_step
                bounded = spec.bounded(old, proposed)
                if bounded == old:
                    record = AuditRecord(
                        cycle,
                        proposal.target,
                        old,
                        proposed,
                        None,
                        UpdateStatus.SKIPPED,
                        "proposal reached a declared bound",
                        proposal.evidence_ids,
                        proposal.evidence_sources,
                    )
                else:
                    self._values[proposal.target] = bounded
                    self._total_applied += 1
                    applied_this_cycle += 1
                    record = AuditRecord(
                        cycle,
                        proposal.target,
                        old,
                        proposed,
                        bounded,
                        UpdateStatus.APPLIED,
                        proposal.reason,
                        proposal.evidence_ids,
                        proposal.evidence_sources,
                    )
            self._audit.append(record)
            records.append(record)
        self._processed_ids.update(
            outcome.outcome_id for outcome in self.collector.outcomes
        )
        if applied_this_cycle:
            self._last_applied_cycle = cycle
        return records

    def _record_refusal(
        self, cycle: int, proposal: AdaptationProposal, reason: str,
    ) -> AuditRecord:
        old = self._values.get(proposal.target, 0.0)
        return AuditRecord(
            cycle,
            proposal.target,
            old,
            old,
            None,
            UpdateStatus.REFUSED,
            reason,
            proposal.evidence_ids,
            proposal.evidence_sources,
        )

    def rollback_latest(self, cycle: int) -> list[AuditRecord]:
        """Restore only the most recently applied local policy batch."""
        if cycle != self._last_applied_cycle or cycle not in self._snapshots:
            raise ValueError("only the latest applied cycle can be rolled back")
        before = self._snapshots[cycle]
        rolled: list[AuditRecord] = []
        for target, restored in before.items():
            current = self._values[target]
            if current == restored:
                continue
            self._values[target] = restored
            record = AuditRecord(
                cycle,
                target,
                current,
                current,
                restored,
                UpdateStatus.ROLLED_BACK,
                "latest local policy batch rolled back",
                (),
                (),
            )
            self._audit.append(record)
            rolled.append(record)
        self._last_applied_cycle = None
        return rolled

    def audit_summary(self) -> dict[str, Any]:
        return {
            "values": self.values,
            "total_applied": self._total_applied,
            "records": [record.to_dict() for record in self._audit],
        }


def build_capstone_adapter() -> BoundedAdapter:
    """Return the capstone's bounded local policy adapter."""
    return BoundedAdapter()


def _demo_outcomes() -> list[AdjudicatedOutcome]:
    instruments = tuple(
        instrument
        for values in INSTRUMENT_CATEGORIES.values()
        for instrument in values
    )
    return [
        AdjudicatedOutcome(
            outcome_id=f"replay-{index:03d}",
            instrument=instruments[index % len(instruments)],
            score=0.72 if index % 3 else 0.58,
            stability_proxy=0.70 if index % 4 else 0.55,
            direction_correct=index % 3 == 0,
            source="held_out_replay",
            policy_version="baseline-v1",
        )
        for index in range(45)
    ]


def main() -> None:
    """Run one attributed held-out adaptation and latest-batch rollback."""
    adapter = build_capstone_adapter()
    for outcome in _demo_outcomes():
        adapter.collector.add(outcome)
    records = adapter.adapt(cycle=1)
    print("Chapter 30 - Bounded Policy Adaptation")
    print("=" * 64)
    for record in records:
        print(json.dumps(record.to_dict(), sort_keys=True))
    print("current evaluator:", adapter.evaluator())
    print("rollback:", len(adapter.rollback_latest(1)), "value(s) restored")


if __name__ == "__main__":
    main()
