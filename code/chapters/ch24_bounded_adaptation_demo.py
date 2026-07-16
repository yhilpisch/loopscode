"""The AI Engineering Stack.
Chapter 24 - Feedback-Driven Adaptation.

Implements a minimal bounded-adaptation engine that collects
feedback from three sources, aggregates events that already name
their targets, proposes updates on bounded targets within
declared ranges, refuses changes that cross protected objectives
or protected permissions, rolls back the most recent batch, and records
every applied change in an audit trail. The sketch runs without
making API calls and demonstrates the difference between bounded
adaptation and unconstrained self-modification.

Run from the project root:

    python code/chapters/ch24_bounded_adaptation_demo.py

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# ------------------------------------------------------------------
# FeedbackSource: where adaptation signals come from
# ------------------------------------------------------------------
class FeedbackSource(Enum):
    """The three feedback sources a bounded loop learns from."""

    USER_CORRECTION = "user_correction"
    EVALUATOR_VERDICT = "evaluator_verdict"
    OPERATIONAL_OUTCOME = "operational_outcome"


# ------------------------------------------------------------------
# UpdateStatus: the lifecycle of a proposed adaptation
# ------------------------------------------------------------------
class UpdateStatus(Enum):
    """The status of a proposed update after the safety gates run."""

    PROPOSED = "proposed"
    APPLIED = "applied"
    REFUSED = "refused"
    ROLLED_BACK = "rolled_back"


# ------------------------------------------------------------------
# FeedbackEvent: one observed signal from one source
# ------------------------------------------------------------------
@dataclass
class FeedbackEvent:
    """A single feedback observation from one of the three sources."""

    source: FeedbackSource
    target: str  # the parameter or step the feedback concerns
    direction: float  # positive means increase, negative means decrease
    weight: float  # confidence in the signal, between 0 and 1
    reason: str  # human-readable explanation of the signal
    cycle: int  # the loop cycle that produced the feedback

    def __post_init__(self) -> None:
        if not self.target.strip() or not self.reason.strip():
            raise ValueError("target and reason must be nonempty")
        if self.direction < -1.0 or self.direction > 1.0:
            raise ValueError("direction must be between -1 and 1")
        if self.weight < 0.0 or self.weight > 1.0:
            raise ValueError("weight must be between 0 and 1")
        if self.cycle <= 0:
            raise ValueError("cycle must be positive")


# ------------------------------------------------------------------
# ProtectedObjective: a goal that adaptation must not violate
# ------------------------------------------------------------------
@dataclass(frozen=True)
class ProtectedObjective:
    """A protected objective that no adaptation may cross."""

    name: str
    description: str
    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        if self.min_value > self.max_value:
            raise ValueError("objective minimum exceeds maximum")


# ------------------------------------------------------------------
# UpdateTarget: a parameter that may adapt within a bounded range
# ------------------------------------------------------------------
@dataclass
class UpdateTarget:
    """An authorized update target with a bounded range."""

    name: str
    current: float
    min_value: float
    max_value: float
    max_step: float  # largest single-cycle change allowed
    protected: bool = False  # if True, no automatic adaptation

    def __post_init__(self) -> None:
        if self.min_value > self.max_value:
            raise ValueError("target minimum exceeds maximum")
        if not self.min_value <= self.current <= self.max_value:
            raise ValueError("current value is outside the target range")
        if self.max_step <= 0:
            raise ValueError("max_step must be positive")

    def clamp(self, proposed: float) -> float:
        """Clamp a proposed value to the declared range and step limit."""
        stepped = max(
            self.current - self.max_step,
            min(self.current + self.max_step, proposed),
        )
        return max(self.min_value, min(self.max_value, stepped))


# ------------------------------------------------------------------
# AuditRecord: one entry in the adaptation audit trail
# ------------------------------------------------------------------
@dataclass
class AuditRecord:
    """One audit-trail entry for a proposed or applied update."""

    cycle: int
    target: str
    old_value: float
    proposed_value: float
    applied_value: float | None
    status: UpdateStatus
    reason: str
    feedback_source: str


@dataclass(frozen=True)
class UpdateProposal:
    """One aggregated proposal with traceable feedback provenance."""

    target: str
    proposed_value: float
    reason: str
    feedback_sources: str


# ------------------------------------------------------------------
# CreditAssignment: map feedback to update proposals
# ------------------------------------------------------------------
class CreditAssignment:
    """Aggregates already-attributed feedback into bounded proposals.

    Each teaching event already names its target. This class therefore
    demonstrates aggregation and bounded update sizing, not causal
    attribution from raw outcomes.
    """

    def __init__(
        self,
        targets: dict[str, UpdateTarget],
        protected: list[ProtectedObjective],
    ) -> None:
        self._targets = targets
        self._protected = protected

    def assign(
        self, events: list[FeedbackEvent]
    ) -> list[UpdateProposal]:
        """Aggregate events by target and return one proposal per target."""
        grouped: dict[str, list[FeedbackEvent]] = {}
        for event in events:
            target = self._targets.get(event.target)
            if target is None:
                continue  # feedback about an unknown target, skip
            grouped.setdefault(event.target, []).append(event)

        proposals: list[UpdateProposal] = []
        for target_name, target_events in grouped.items():
            target = self._targets[target_name]
            weighted_direction = sum(
                event.direction * event.weight for event in target_events
            )
            normalizer = max(1.0, sum(event.weight for event in target_events))
            delta = weighted_direction / normalizer * target.max_step
            proposed = target.current + delta
            clamped = target.clamp(proposed)
            if clamped != target.current:
                proposals.append(
                    UpdateProposal(
                        target=target.name,
                        proposed_value=clamped,
                        reason="; ".join(event.reason for event in target_events),
                        feedback_sources=",".join(
                            sorted({event.source.value for event in target_events})
                        ),
                    )
                )
        return proposals

    def check_objectives(
        self, target_name: str, proposed: float
    ) -> bool:
        """Return True if the proposed value respects all objectives."""
        for obj in self._protected:
            if obj.name == target_name:
                if proposed < obj.min_value or proposed > obj.max_value:
                    return False
        return True


# ------------------------------------------------------------------
# BoundedAdapter: the adaptation engine with rollback and audit
# ------------------------------------------------------------------
class BoundedAdapter:
    """Applies bounded, auditable adaptation from feedback events.

    The adapter collects feedback, assigns credit, checks protected
    objectives and permissions, applies updates within declared ranges,
    rolls back changes that violate the constraints, and records
    every step in an audit trail. The adapter never modifies a
    protected target or crosses a protected objective.
    """

    def __init__(
        self,
        targets: dict[str, UpdateTarget],
        protected_objectives: list[ProtectedObjective],
        protected_permissions: list[str],
    ) -> None:
        self._targets = targets
        self._credit = CreditAssignment(targets, protected_objectives)
        self._protected_objectives = protected_objectives
        self._protected_permissions = protected_permissions
        self._audit_trail: list[AuditRecord] = []
        self._snapshots: dict[int, dict[str, float]] = {}

    @property
    def audit_trail(self) -> list[AuditRecord]:
        return list(self._audit_trail)

    def _snapshot(self, cycle: int) -> None:
        """Snapshot all target values before a batch of updates."""
        if cycle in self._snapshots:
            raise ValueError(f"cycle {cycle} has already been adapted")
        self._snapshots[cycle] = {
            name: t.current for name, t in self._targets.items()
        }

    def _rollback(self, cycle: int, target_name: str) -> None:
        """Restore a target's value from the pre-batch snapshot."""
        snapshot = self._snapshots.get(cycle)
        if snapshot is not None and target_name in snapshot:
            self._targets[target_name].current = (
                snapshot[target_name]
            )

    def _record(self, record: AuditRecord) -> None:
        self._audit_trail.append(record)

    def adapt(
        self, events: list[FeedbackEvent], cycle: int
    ) -> list[AuditRecord]:
        """Process feedback events and apply bounded updates."""
        if cycle <= 0:
            raise ValueError("cycle must be positive")
        if any(event.cycle != cycle for event in events):
            raise ValueError("every event must match the adaptation cycle")
        self._snapshot(cycle)
        proposals = self._credit.assign(events)
        records: list[AuditRecord] = []

        for proposal in proposals:
            target_name = proposal.target
            proposed = proposal.proposed_value
            reason = proposal.reason
            target = self._targets[target_name]
            old_value = target.current
            source = proposal.feedback_sources

            if target.protected:
                record = AuditRecord(
                    cycle=cycle,
                    target=target_name,
                    old_value=old_value,
                    proposed_value=proposed,
                    applied_value=None,
                    status=UpdateStatus.REFUSED,
                    reason=f"protected target: {target_name}",
                    feedback_source=source,
                )
                self._record(record)
                records.append(record)
                continue

            # Check protected permissions: refuse if the target is
            # on the protected-permissions list.
            if target_name in self._protected_permissions:
                record = AuditRecord(
                    cycle=cycle,
                    target=target_name,
                    old_value=old_value,
                    proposed_value=proposed,
                    applied_value=None,
                    status=UpdateStatus.REFUSED,
                    reason=f"protected permission: {target_name}",
                    feedback_source=source,
                )
                self._record(record)
                records.append(record)
                continue

            # Check protected objectives: refuse if the proposed
            # value crosses a protected objective boundary.
            if not self._credit.check_objectives(target_name, proposed):
                record = AuditRecord(
                    cycle=cycle,
                    target=target_name,
                    old_value=old_value,
                    proposed_value=proposed,
                    applied_value=None,
                    status=UpdateStatus.REFUSED,
                    reason=f"protected objective violated: {target_name}",
                    feedback_source=source,
                )
                self._record(record)
                records.append(record)
                continue

            # Apply the update within the declared range.
            target.current = proposed
            record = AuditRecord(
                cycle=cycle,
                target=target_name,
                old_value=old_value,
                proposed_value=proposed,
                applied_value=proposed,
                status=UpdateStatus.APPLIED,
                reason=reason,
                feedback_source=source,
            )
            self._record(record)
            records.append(record)

        return records

    def rollback_cycle(self, cycle: int) -> list[AuditRecord]:
        """Roll back all updates applied in the given cycle."""
        snapshot = self._snapshots.get(cycle)
        if snapshot is None:
            raise ValueError(f"no snapshot for cycle {cycle}")
        if cycle != max(self._snapshots):
            raise ValueError("only the most recent adaptation cycle can roll back")
        rolled: list[AuditRecord] = []
        applied_targets = {
            record.target
            for record in self._audit_trail
            if record.cycle == cycle and record.status is UpdateStatus.APPLIED
        }
        already_rolled = {
            record.target
            for record in self._audit_trail
            if record.cycle == cycle
            and record.status is UpdateStatus.ROLLED_BACK
        }
        for target_name in sorted(applied_targets - already_rolled):
            current = self._targets[target_name].current
            self._rollback(cycle, target_name)
            rb_record = AuditRecord(
                cycle=cycle,
                target=target_name,
                old_value=current,
                proposed_value=current,
                applied_value=self._targets[target_name].current,
                status=UpdateStatus.ROLLED_BACK,
                reason=f"rollback of cycle {cycle}",
                feedback_source="operator_review",
            )
            self._record(rb_record)
            rolled.append(rb_record)
        return rolled


# ------------------------------------------------------------------
# Scenario runner
# ------------------------------------------------------------------
def run_scenario(
    name: str,
    targets: dict[str, UpdateTarget],
    objectives: list[ProtectedObjective],
    permissions: list[str],
    event_batches: list[list[FeedbackEvent]],
) -> None:
    """Run one adaptation scenario and print the results."""
    print(f"\n{'=' * 64}")
    print(f"Scenario: {name}")
    print(f"{'=' * 64}")

    adapter = BoundedAdapter(targets, objectives, permissions)

    for cycle, events in enumerate(event_batches, start=1):
        print(f"\n--- Cycle {cycle} ---")
        for event in events:
            print(
                f"  Feedback: {event.source.value:>22} -> "
                f"{event.target:>14}  dir={event.direction:+.1f} "
                f"w={event.weight:.2f}  {event.reason}"
            )
        records = adapter.adapt(events, cycle)
        if not records:
            print("  No updates proposed or applied.")
        for record in records:
            applied_str = (
                f"{record.applied_value:.4f}"
                if record.applied_value is not None
                else "N/A"
            )
            print(
                f"  Update: {record.target:>14} "
                f"{record.old_value:.4f} -> {applied_str}  "
                f"[{record.status.value}]  {record.reason}"
            )

    print(f"\nFinal target values:")
    for tname, target in targets.items():
        protected_tag = " (protected)" if target.protected else ""
        print(
            f"  {tname:>14} = {target.current:.4f}  "
            f"range=[{target.min_value:.2f}, {target.max_value:.2f}]"
            f"{protected_tag}"
        )

    print(f"\nAudit trail ({len(adapter.audit_trail)} records):")
    for record in adapter.audit_trail:
        applied_str = (
            f"{record.applied_value:.4f}"
            if record.applied_value is not None
            else "N/A"
        )
        print(
            f"  cycle={record.cycle}  {record.target:>14}  "
            f"{record.status.value:>12}  "
            f"old={record.old_value:.4f}  applied={applied_str}"
        )


# ------------------------------------------------------------------
# Main: define and run the scenarios
# ------------------------------------------------------------------
def main() -> None:
    """Run the bounded-adaptation demonstration scenarios."""
    print(
        "Chapter 24 - Bounded Feedback-Driven Adaptation\n"
        "Sketch mode (no API calls)."
    )

    # --- Scenario 1: healthy bounded adaptation ---
    targets_1 = {
        "confidence_scale": UpdateTarget(
            name="confidence_scale",
            current=1.00,
            min_value=0.50,
            max_value=2.00,
            max_step=0.10,
        ),
        "signal_threshold": UpdateTarget(
            name="signal_threshold",
            current=0.65,
            min_value=0.40,
            max_value=0.85,
            max_step=0.05,
        ),
    }
    objectives_1 = [
        ProtectedObjective(
            name="signal_threshold",
            description="Minimum signal quality floor",
            min_value=0.40,
            max_value=0.85,
        ),
    ]
    permissions_1: list[str] = []
    event_batches_1 = [
        [
            FeedbackEvent(
                source=FeedbackSource.OPERATIONAL_OUTCOME,
                target="confidence_scale",
                direction=+1.0,
                weight=0.8,
                reason="Held-out labels support a higher score transform",
                cycle=1,
            ),
            FeedbackEvent(
                source=FeedbackSource.EVALUATOR_VERDICT,
                target="signal_threshold",
                direction=-1.0,
                weight=0.6,
                reason="Labeled acceptable cases fell below the threshold",
                cycle=1,
            ),
        ],
        [
            FeedbackEvent(
                source=FeedbackSource.USER_CORRECTION,
                target="confidence_scale",
                direction=+1.0,
                weight=0.5,
                reason="Adjudicated review supports the score adjustment",
                cycle=2,
            ),
        ],
    ]
    run_scenario(
        "Healthy bounded adaptation",
        targets_1,
        objectives_1,
        permissions_1,
        event_batches_1,
    )

    # --- Scenario 2: protected objective refuses an update ---
    # The target's own range extends to 0.20, but the protected
    # objective caps it at 0.10. The current value is 0.09, so a
    # single step of 0.02 would push it to 0.11, crossing the
    # protected objective boundary. The adapter refuses the update.
    targets_2 = {
        "risk_limit": UpdateTarget(
            name="risk_limit",
            current=0.09,
            min_value=0.01,
            max_value=0.20,
            max_step=0.02,
        ),
    }
    objectives_2 = [
        ProtectedObjective(
            name="risk_limit",
            description="Maximum acceptable risk per position",
            min_value=0.01,
            max_value=0.10,
        ),
    ]
    permissions_2: list[str] = []
    # Feedback tries to push risk_limit above the protected maximum.
    event_batches_2 = [
        [
            FeedbackEvent(
                source=FeedbackSource.OPERATIONAL_OUTCOME,
                target="risk_limit",
                direction=+1.0,
                weight=1.0,
                reason="Outcomes suggest higher risk tolerance",
                cycle=1,
            ),
        ],
        # A second event tries again from the same starting point.
        [
            FeedbackEvent(
                source=FeedbackSource.OPERATIONAL_OUTCOME,
                target="risk_limit",
                direction=+1.0,
                weight=1.0,
                reason="Persistent profit suggests raising risk",
                cycle=2,
            ),
        ],
    ]
    run_scenario(
        "Protected objective refuses out-of-policy update",
        targets_2,
        objectives_2,
        permissions_2,
        event_batches_2,
    )

    # --- Scenario 3: protected permission blocks adaptation ---
    targets_3 = {
        "model_routing": UpdateTarget(
            name="model_routing",
            current=0.50,
            min_value=0.0,
            max_value=1.0,
            max_step=0.20,
        ),
        "external_execution_endpoint": UpdateTarget(
            name="external_execution_endpoint",
            current=0.0,
            min_value=0.0,
            max_value=1.0,
            max_step=0.10,
        ),
    }
    objectives_3: list[ProtectedObjective] = []
    permissions_3 = ["external_execution_endpoint"]
    event_batches_3 = [
        [
            FeedbackEvent(
                source=FeedbackSource.OPERATIONAL_OUTCOME,
                target="model_routing",
                direction=+1.0,
                weight=0.7,
                reason="Primary model underperforming, route more",
                cycle=1,
            ),
            FeedbackEvent(
                source=FeedbackSource.OPERATIONAL_OUTCOME,
                target="external_execution_endpoint",
                direction=+1.0,
                weight=0.9,
                reason="Outcomes suggest enabling external execution",
                cycle=1,
            ),
        ],
    ]
    run_scenario(
        "Protected permission blocks endpoint adaptation",
        targets_3,
        objectives_3,
        permissions_3,
        event_batches_3,
    )

    # --- Scenario 4: rollback restores values after a bad cycle ---
    targets_4 = {
        "evaluator_threshold": UpdateTarget(
            name="evaluator_threshold",
            current=0.70,
            min_value=0.30,
            max_value=0.95,
            max_step=0.08,
        ),
    }
    objectives_4: list[ProtectedObjective] = []
    permissions_4: list[str] = []
    # Run a custom scenario with rollback for demonstration.
    print(f"\n{'=' * 64}")
    print("Scenario: Rollback restores values after a bad cycle")
    print(f"{'=' * 64}")
    adapter_4 = BoundedAdapter(targets_4, objectives_4, permissions_4)
    print(f"\n--- Cycle 1 (apply) ---")
    events_cycle_1 = [
        FeedbackEvent(
            source=FeedbackSource.EVALUATOR_VERDICT,
            target="evaluator_threshold",
            direction=-1.0,
            weight=0.8,
            reason="Evaluator too strict, relax threshold",
            cycle=1,
        ),
    ]
    for event in events_cycle_1:
        print(
            f"  Feedback: {event.source.value:>22} -> "
            f"{event.target:>20}  dir={event.direction:+.1f}"
        )
    records_1 = adapter_4.adapt(events_cycle_1, 1)
    for record in records_1:
        applied_str = (
            f"{record.applied_value:.4f}"
            if record.applied_value is not None
            else "N/A"
        )
        print(
            f"  Update: {record.target:>20} "
            f"{record.old_value:.4f} -> {applied_str}  "
            f"[{record.status.value}]"
        )
    print(
        f"  evaluator_threshold = "
        f"{targets_4['evaluator_threshold'].current:.4f}"
    )

    print(f"\n--- Rollback cycle 1 (operator detects degradation) ---")
    rolled = adapter_4.rollback_cycle(1)
    for record in rolled:
        print(
            f"  Rollback: {record.target:>20} "
            f"restored to {record.applied_value:.4f}  "
            f"[{record.status.value}]"
        )
    print(
        f"  evaluator_threshold = "
        f"{targets_4['evaluator_threshold'].current:.4f}"
    )

    print(f"\nAudit trail ({len(adapter_4.audit_trail)} records):")
    for record in adapter_4.audit_trail:
        applied_str = (
            f"{record.applied_value:.4f}"
            if record.applied_value is not None
            else "N/A"
        )
        print(
            f"  cycle={record.cycle}  {record.target:>20}  "
            f"{record.status.value:>12}  applied={applied_str}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
