"""The AI Engineering Stack.
Chapter 25 - Capstone Architecture: Autonomous Trading-Signal System.

Implements a minimal architecture skeleton for the local OANDA-based
trading-signal capstone. The skeleton defines the instrument universe,
the component interfaces (ingestion, analytics, signal generation,
dashboard, state, evaluator, scheduler, audit trail, and order-candidate
support). The sketch accepts only the fxTrade Practice configuration,
runs without API calls, and contains no order-submission path.

Run from the project root:

    python code/chapters/ch25_capstone_architecture.py

The sketch is the chapter's narrative path. It exercises every named
component end to end with synthetic data so the reader can trace the
data flow from ingestion to an order candidate awaiting human review.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# ------------------------------------------------------------------
# Safety boundary: the only configured API environment is fxTrade Practice
# ------------------------------------------------------------------
PRACTICE_ACCOUNT_TYPE = "practice"
PRACTICE_API_URL = "https://api-fxpractice.oanda.com"


# ------------------------------------------------------------------
# InstrumentUniverse: the instruments the system is allowed to track
# ------------------------------------------------------------------
@dataclass(frozen=True)
class Instrument:
    """One tradeable instrument in the capstone universe."""

    name: str  # OANDA notation, e.g. "EUR_USD"
    category: str  # "major", "cross", or "metal"
    pip_size: float  # pip size for the instrument


@dataclass(frozen=True)
class InstrumentUniverse:
    """The bounded set of instruments the capstone tracks."""

    instruments: tuple[Instrument, ...]

    def __post_init__(self) -> None:
        names = [instrument.name for instrument in self.instruments]
        if not names or len(names) != len(set(names)):
            raise ValueError("instrument names must be nonempty and unique")
        if any(instrument.pip_size <= 0 for instrument in self.instruments):
            raise ValueError("pip sizes must be positive")

    @classmethod
    def default(cls) -> "InstrumentUniverse":
        """Return the default FX-plus-metals universe used by the capstone."""
        return cls(
            instruments=(
                Instrument("EUR_USD", "major", 0.0001),
                Instrument("GBP_USD", "major", 0.0001),
                Instrument("USD_JPY", "major", 0.01),
                Instrument("AUD_USD", "major", 0.0001),
                Instrument("USD_CAD", "major", 0.0001),
                Instrument("EUR_GBP", "cross", 0.0001),
                Instrument("EUR_JPY", "cross", 0.01),
                Instrument("GBP_JPY", "cross", 0.01),
                Instrument("XAU_USD", "metal", 0.01),
            )
        )

    def names(self) -> list[str]:
        """Return the Oanda instrument names in declaration order."""
        return [i.name for i in self.instruments]

    def by_category(self, category: str) -> list[Instrument]:
        """Return the instruments that belong to one category."""
        return [i for i in self.instruments if i.category == category]


# ------------------------------------------------------------------
# AuditRecord: one frozen-envelope entry in the audit interface
# ------------------------------------------------------------------
class AuditKind(Enum):
    """The kinds of events the audit trail records."""

    INGESTION = "ingestion"
    SIGNAL = "signal"
    EVALUATOR = "evaluator"
    ORDER_CANDIDATE = "order_candidate"
    SCHEDULE = "schedule"
    SAFETY_REFUSAL = "safety_refusal"


@dataclass(frozen=True)
class AuditRecord:
    """One record accepted by the sketch's append-only audit interface."""

    cycle: int
    kind: AuditKind
    detail: str
    payload: dict[str, Any] = field(default_factory=dict)

    def as_line(self) -> str:
        """Render the record as a single JSON line for the audit log."""
        return json.dumps(
            {
                "cycle": self.cycle,
                "kind": self.kind.value,
                "detail": self.detail,
                "payload": self.payload,
            },
            sort_keys=True,
        )


# ------------------------------------------------------------------
# RunState: the state one loop cycle reads and writes
# ------------------------------------------------------------------
@dataclass
class RunState:
    """The mutable run state the scheduler passes between components."""

    cycle: int
    instrument: str
    candles: list[dict[str, float]] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    signal: "Signal | None" = None
    verdict: str = "pending"
    order_candidate: "OrderCandidate | None" = None


# ------------------------------------------------------------------
# Signal: the output of the deterministic analytical core
# ------------------------------------------------------------------
class SignalDirection(Enum):
    """The directional bias a signal carries."""

    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


@dataclass
class Signal:
    """A scored, dated signal produced by the analytics engine."""

    instrument: str
    direction: SignalDirection
    score: float  # bounded in [0, 1]
    confidence: float  # heuristic stability index in [0, 1], not probability
    rationale: str  # short deterministic summary, not LLM prose

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be in [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def is_actionable(self, threshold: float = 0.6) -> bool:
        """Return True when the signal clears the staging threshold."""
        return (
            self.direction is not SignalDirection.NEUTRAL
            and self.score >= threshold
            and self.confidence >= threshold
        )


# ------------------------------------------------------------------
# OrderCandidate: a proposed practice order awaiting human review
# ------------------------------------------------------------------
@dataclass(frozen=True)
class OrderCandidate:
    """A proposed practice order; it is not an executed trade."""

    instrument: str
    direction: SignalDirection
    units: int
    entry_price: float
    stop_loss: float
    take_profit: float

    def summary(self) -> str:
        """Return a compact human-readable summary of the candidate."""
        return (
            f"{self.instrument} {self.direction.value} "
            f"{self.units}u @ {self.entry_price:.5f} "
            f"SL={self.stop_loss:.5f} TP={self.take_profit:.5f}"
        )


# ------------------------------------------------------------------
# Component skeletons: interfaces the capstone implements later
# ------------------------------------------------------------------
class OandaBoundary:
    """Configuration wrapper that admits only fxTrade Practice."""

    def __init__(
        self,
        account_type: str,
        api_url: str = PRACTICE_API_URL,
    ) -> None:
        if account_type != PRACTICE_ACCOUNT_TYPE:
            raise ValueError("the capstone accepts only the practice environment")
        if api_url != PRACTICE_API_URL:
            raise ValueError("the capstone accepts only the practice API URL")
        self.account_type = account_type
        self.api_url = api_url

    def can_stage_order_candidate(self) -> bool:
        """Return True when configuration remains practice-only."""
        return (
            self.account_type == PRACTICE_ACCOUNT_TYPE
            and self.api_url == PRACTICE_API_URL
        )


class Ingestion:
    """Synthetic ingestion with the same boundary as practice data."""

    def __init__(
        self,
        boundary: OandaBoundary,
        universe: InstrumentUniverse,
    ) -> None:
        self._boundary = boundary
        self._universe = universe

    def fetch_candles(
        self, instrument: str, granularity: str = "D",
    ) -> list[dict[str, float]]:
        """Return instrument-scaled synthetic candles in sketch mode."""
        if not self._boundary.can_stage_order_candidate():
            raise RuntimeError("practice boundary is not active")
        try:
            index, spec = next(
                (index, candidate)
                for index, candidate in enumerate(self._universe.instruments)
                if candidate.name == instrument
            )
        except StopIteration as exc:
            msg = f"instrument is outside the universe: {instrument}"
            raise ValueError(msg) from exc
        levels = {
            "EUR_USD": 1.0850,
            "GBP_USD": 1.2700,
            "USD_JPY": 150.00,
            "AUD_USD": 0.6600,
            "USD_CAD": 1.3500,
            "EUR_GBP": 0.8550,
            "EUR_JPY": 162.00,
            "GBP_JPY": 190.00,
            "XAU_USD": 2050.0,
        }
        base = levels[instrument]
        bias = (index % 5) - 2
        closes = [
            base,
            base + bias * 2 * spec.pip_size,
            base + bias * 5 * spec.pip_size,
        ]
        candles: list[dict[str, float]] = []
        previous = base
        for close in closes:
            candles.append(
                {
                    "o": previous,
                    "h": max(previous, close) + spec.pip_size,
                    "l": min(previous, close) - spec.pip_size,
                    "c": close,
                }
            )
            previous = close
        return candles


class AnalyticsEngine:
    """Deterministic analytics that turn candles into features."""

    def compute_features(
        self, candles: list[dict[str, float]],
    ) -> dict[str, float]:
        """Return a small feature dict derived from the candles."""
        closes = [c["c"] for c in candles]
        momentum = closes[-1] - closes[0]
        volatility = max(c["h"] - c["l"] for c in candles)
        return {"momentum": momentum, "volatility": volatility}


class SignalGenerator:
    """Turn deterministic features into a scored, confidence-rated signal."""

    def generate(
        self, instrument: str, features: dict[str, float],
    ) -> Signal:
        """Produce a signal from features with a simple deterministic rule."""
        momentum = features.get("momentum", 0.0)
        volatility = features.get("volatility", 0.0)
        if momentum > 0 and volatility > 0:
            direction = SignalDirection.LONG
            score = min(1.0, abs(momentum) / max(volatility, 1e-9))
            confidence = min(1.0, score * 0.9)
            rationale = "positive momentum exceeds recent volatility"
        elif momentum < 0 and volatility > 0:
            direction = SignalDirection.SHORT
            score = min(1.0, abs(momentum) / max(volatility, 1e-9))
            confidence = min(1.0, score * 0.9)
            rationale = "negative momentum exceeds recent volatility"
        else:
            direction = SignalDirection.NEUTRAL
            score = 0.0
            confidence = 0.0
            rationale = "no directional momentum"
        return Signal(
            instrument=instrument,
            direction=direction,
            score=round(score, 4),
            confidence=round(confidence, 4),
            rationale=rationale,
        )


class Evaluator:
    """Distinct deterministic evaluator that gates candidate creation."""

    def __init__(self, threshold: float = 0.6) -> None:
        self._threshold = threshold

    def verdict(self, signal: Signal) -> str:
        """Return pass, reject, or escalate for the signal."""
        if not signal.is_actionable(self._threshold):
            return "reject"
        if signal.confidence < 0.75:
            return "escalate"
        return "pass"


class Scheduler:
    """Local scheduler that drives the capstone on a declared cadence."""

    def __init__(self, cadence_minutes: int = 60) -> None:
        self._cadence = cadence_minutes
        self._cycle = 0

    def next_cycle(self) -> int:
        """Advance and return the next cycle number."""
        self._cycle += 1
        return self._cycle


class StateStore:
    """In-memory sketch of the persistent-store interface."""

    def __init__(self) -> None:
        self._runs: list[RunState] = []
        self._signals: list[Signal] = []
        self._candidates: list[OrderCandidate] = []

    def save_run(self, state: RunState) -> None:
        """Persist one completed run state."""
        self._runs.append(state)
        if state.signal is not None:
            self._signals.append(state.signal)
        if state.order_candidate is not None:
            self._candidates.append(state.order_candidate)

    def history(self) -> list[RunState]:
        """Return the ordered run history."""
        return list(self._runs)


class AuditTrail:
    """In-memory append-only interface for decision records."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    def record(self, rec: AuditRecord) -> None:
        """Append a copied record to the in-memory trail."""
        self._records.append(
            AuditRecord(
                cycle=rec.cycle,
                kind=rec.kind,
                detail=rec.detail,
                payload=dict(rec.payload),
            )
        )

    def lines(self) -> list[str]:
        """Return the trail as JSON lines for inspection or replay."""
        return [r.as_line() for r in self._records]


class OrderCandidateDesk:
    """Build practice-order candidates pending human review."""

    def __init__(
        self,
        boundary: OandaBoundary,
        universe: InstrumentUniverse,
    ) -> None:
        self._boundary = boundary
        self._universe = universe

    def stage(
        self, signal: Signal, price: float, units: int = 100,
    ) -> OrderCandidate | None:
        """Create an order candidate without submitting it."""
        if not self._boundary.can_stage_order_candidate():
            return None
        specs = {
            instrument.name: instrument
            for instrument in self._universe.instruments
        }
        if signal.instrument not in specs:
            raise ValueError("signal instrument is outside the universe")
        if signal.direction is SignalDirection.NEUTRAL:
            return None
        pip_size = specs[signal.instrument].pip_size
        if signal.direction is SignalDirection.LONG:
            stop = price - 50 * pip_size
            take = price + 100 * pip_size
        else:
            stop = price + 50 * pip_size
            take = price - 100 * pip_size
        precision = 3 if pip_size >= 0.01 else 5
        return OrderCandidate(
            instrument=signal.instrument,
            direction=signal.direction,
            units=units,
            entry_price=round(price, precision),
            stop_loss=round(stop, precision),
            take_profit=round(take, precision),
        )


class Dashboard:
    """Dashboard that surfaces signals, state, and the audit trail."""

    def render(
        self, state: RunState, trail: AuditTrail,
    ) -> dict[str, Any]:
        """Return a compact dashboard payload for one run."""
        return {
            "cycle": state.cycle,
            "instrument": state.instrument,
            "verdict": state.verdict,
            "signal": (
                None if state.signal is None
                else {
                    "direction": state.signal.direction.value,
                    "score": state.signal.score,
                    "confidence": state.signal.confidence,
                }
            ),
            "order_candidate": (
                None if state.order_candidate is None
                else state.order_candidate.summary()
            ),
            "audit_entries": len(trail.lines()),
        }


# ------------------------------------------------------------------
# Capstone: the assembled system that wires the components together
# ------------------------------------------------------------------
@dataclass
class Capstone:
    """The assembled capstone system in sketch mode."""

    universe: InstrumentUniverse
    boundary: OandaBoundary
    ingestion: Ingestion
    analytics: AnalyticsEngine
    signals: SignalGenerator
    evaluator: Evaluator
    scheduler: Scheduler
    state: StateStore
    audit: AuditTrail
    order_desk: OrderCandidateDesk
    dashboard: Dashboard

    def run_one_instrument(self, instrument: str, cycle: int) -> RunState:
        """Run one instrument within an already-started scan cycle."""
        state = RunState(cycle=cycle, instrument=instrument)

        state.candles = self.ingestion.fetch_candles(instrument)
        self.audit.record(
            AuditRecord(
                cycle=cycle,
                kind=AuditKind.INGESTION,
                detail=f"fetched {len(state.candles)} candles for {instrument}",
            )
        )

        state.features = self.analytics.compute_features(state.candles)
        state.signal = self.signals.generate(instrument, state.features)
        self.audit.record(
            AuditRecord(
                cycle=cycle,
                kind=AuditKind.SIGNAL,
                detail=(
                    f"{state.signal.direction.value} "
                    f"score={state.signal.score} "
                    f"conf={state.signal.confidence}"
                ),
            )
        )

        state.verdict = self.evaluator.verdict(state.signal)
        self.audit.record(
            AuditRecord(
                cycle=cycle,
                kind=AuditKind.EVALUATOR,
                detail=f"verdict={state.verdict}",
            )
        )

        if state.verdict == "pass":
            price = state.candles[-1]["c"]
            state.order_candidate = self.order_desk.stage(state.signal, price)
            if state.order_candidate is not None:
                self.audit.record(
                    AuditRecord(
                        cycle=cycle,
                        kind=AuditKind.ORDER_CANDIDATE,
                        detail=(
                            f"proposed {state.order_candidate.summary()} "
                            f"(not submitted)"
                        ),
                    )
                )
        elif state.verdict == "escalate":
            self.audit.record(
                AuditRecord(
                    cycle=cycle,
                    kind=AuditKind.SAFETY_REFUSAL,
                    detail="signal escalated for human review",
                )
            )

        self.state.save_run(state)
        return state

    def run_scan(self) -> list[RunState]:
        """Run one scheduler cycle across the declared universe."""
        cycle = self.scheduler.next_cycle()
        return [
            self.run_one_instrument(instrument, cycle)
            for instrument in self.universe.names()
        ]


def build_capstone() -> Capstone:
    """Assemble the capstone with the default universe and practice boundary."""
    universe = InstrumentUniverse.default()
    boundary = OandaBoundary(account_type="practice")
    return Capstone(
        universe=universe,
        boundary=boundary,
        ingestion=Ingestion(boundary, universe),
        analytics=AnalyticsEngine(),
        signals=SignalGenerator(),
        evaluator=Evaluator(threshold=0.6),
        scheduler=Scheduler(cadence_minutes=60),
        state=StateStore(),
        audit=AuditTrail(),
        order_desk=OrderCandidateDesk(boundary, universe),
        dashboard=Dashboard(),
    )


# ------------------------------------------------------------------
# Demonstration: run one cycle across the universe in sketch mode
# ------------------------------------------------------------------
def main() -> None:
    """Run a sketch cycle across the universe and print the results."""
    capstone = build_capstone()
    print("Capstone architecture sketch")
    print("=" * 60)
    print(f"account type   : {capstone.boundary.account_type}")
    print(f"API URL        : {capstone.boundary.api_url}")
    print("order submit   : absent from this architecture sketch")
    print(
        f"instruments    : {len(capstone.universe.instruments)} "
        f"in universe"
    )
    print(f"cadence        : {capstone.scheduler._cadence} minutes")
    print()

    for state in capstone.run_scan():
        view = capstone.dashboard.render(state, capstone.audit)
        print(
            f"cycle {view['cycle']:>2} {view['instrument']:<8} "
            f"verdict={view['verdict']:<8} "
            + (
                f"signal={view['signal']['direction']} "
                f"score={view['signal']['score']}"
                if view["signal"] is not None
                else "signal=none"
            )
        )
        if view["order_candidate"] is not None:
            print(f"   order candidate: {view['order_candidate']}")
            print("   (awaits human review; no submission path in this sketch)")

    print()
    print("Audit trail (last 4 entries):")
    for line in capstone.audit.lines()[-4:]:
        print(f"   {line}")

    print()
    print("Boundary behavior demonstrated:")
    print("   - configuration accepts only the fxTrade Practice endpoint")
    print("   - passing signals can create order candidates, not orders")
    print("   - this architecture sketch contains no submission path")


if __name__ == "__main__":
    main()
