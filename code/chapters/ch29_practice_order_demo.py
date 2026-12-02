"""The AI Engineering Stack.
Chapter 29 - Turning the Application into an Autonomous Loop.

Demonstrate the complete mock or OANDA fxTrade Practice lifecycle:
market data, candidate approval, order placement, confirmation lookup,
trade retrieval, optional closure, and a durable sanitized audit record.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from oanda_practice import (
    MockOandaPracticeClient,
    OandaConfig,
    OandaGateway,
    OandaPracticeClient,
    PracticeOrder,
)

AUDIT_FILE = "practice_order_audit.json"
CONFIRMATION_PHRASE = "PRACTICE"
REDACT_KEYS = frozenset(
    {
        "accountID",
        "account_id",
        "access_token",
        "Authorization",
        "createdByUserID",
        "requestID",
        "token",
        "userID",
    }
)


def hash_order_payload(order: PracticeOrder) -> str:
    """Return a stable digest of the complete v20 order request body."""
    serialized = json.dumps(
        order.payload(), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovalRecord:
    """Explicit operator approval bound to one immutable order payload."""

    candidate_id: str
    operator: str
    approved_at: str
    environment: str = "practice"
    order_payload_hash: str = ""

    @classmethod
    def for_order(
        cls,
        order: PracticeOrder,
        *,
        operator: str,
        approved_at: str,
        environment: str = "practice",
    ) -> "ApprovalRecord":
        """Approve exactly the order payload supplied by the caller."""
        return cls(
            candidate_id=order.candidate_id,
            operator=operator,
            approved_at=approved_at,
            environment=environment,
            order_payload_hash=hash_order_payload(order),
        )


def sanitize(value: Any) -> Any:
    """Recursively remove credential and account identifiers."""
    if isinstance(value, dict):
        clean = {
            key: "<REDACTED>" if key in REDACT_KEYS else sanitize(item)
            for key, item in value.items()
            if key != "_request_id"
        }
        account = clean.get("account")
        if isinstance(account, dict) and "id" in account:
            account["id"] = "<REDACTED>"
        return clean
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    return value


def extract_trade_id(receipt: dict[str, Any]) -> str:
    """Return the single trade opened, reduced, or closed by a fill."""
    fill = receipt.get("orderFillTransaction", {})
    opened = fill.get("tradeOpened") or {}
    trade_ids = []
    if opened.get("tradeID"):
        trade_ids.append(str(opened["tradeID"]))
    for outcome in ("tradesReduced", "tradesClosed"):
        for item in fill.get(outcome) or []:
            if item.get("tradeID"):
                trade_ids.append(str(item["tradeID"]))
    unique_ids = list(dict.fromkeys(trade_ids))
    if not unique_ids:
        raise RuntimeError("Practice order fill did not reference a trade")
    if len(unique_ids) != 1:
        raise RuntimeError("Practice order fill referenced multiple trades")
    return unique_ids[0]


def run_lifecycle(
    gateway: OandaGateway,
    order: PracticeOrder,
    approval: ApprovalRecord,
    *,
    close_trade: bool,
    audit_path: str | None = None,
) -> dict[str, Any]:
    """Execute and confirm one approved order through either gateway."""
    if approval.candidate_id != order.candidate_id:
        raise ValueError("approval does not match the order candidate")
    if approval.order_payload_hash != hash_order_payload(order):
        raise ValueError("approval does not match the complete order payload")
    account = gateway.account_summary()
    checkpoint = str(account.get("lastTransactionID", ""))
    if not checkpoint:
        raise RuntimeError(
            "account summary did not provide a transaction checkpoint"
        )
    market_data = gateway.candles(order.instrument, count=3, granularity="H1")
    payload = {
        "schema_version": 1,
        "approval": asdict(approval),
        "order": asdict(order),
        "account_summary": account,
        "transaction_checkpoint": checkpoint,
        "market_data": market_data,
    }
    receipt = gateway.create_market_order(order)
    payload["order_receipt"] = receipt
    if audit_path is not None:
        persist_audit(audit_path, payload)
    transactions_after_checkpoint = gateway.transactions_since(checkpoint)
    fill = receipt.get("orderFillTransaction", {})
    fill_id = str(fill.get("id", ""))
    if not fill_id:
        raise RuntimeError("Practice order was not filled")
    transaction = gateway.transaction(fill_id)
    trade_id = extract_trade_id(receipt)
    trade = gateway.trade(trade_id)
    open_trades = gateway.open_trades()
    is_open = trade.get("trade", {}).get("state") == "OPEN"
    closed = gateway.close_trade(trade_id) if close_trade and is_open else None
    final_trade = gateway.trade(trade_id) if closed is not None else trade
    payload.update(
        {
            "transactions_after_checkpoint": transactions_after_checkpoint,
            "fill_confirmation": transaction,
            "trade": trade,
            "open_trades_after_fill": open_trades,
            "close_receipt": closed,
            "final_trade": final_trade,
        }
    )
    if audit_path is not None:
        persist_audit(audit_path, payload)
    return payload


def persist_audit(path: str, payload: dict[str, Any]) -> None:
    """Atomically persist a sanitized lifecycle record."""
    clean = sanitize(payload)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def manual_candidate_id(instrument: str, units: int) -> str:
    """Return a deterministic candidate ID that preserves the order side."""
    return f"manual-2027-{instrument}-{units}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", choices=("mock", "practice"), default="mock")
    parser.add_argument("--config", default="oanda.cfg")
    parser.add_argument("--instrument", default="EUR_USD")
    parser.add_argument("--units", type=int, default=1)
    parser.add_argument("--operator", default="book-reader")
    parser.add_argument("--approve-candidate", action="store_true")
    parser.add_argument("--execute-practice-order", action="store_true")
    parser.add_argument("--close-practice-trade", action="store_true")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--audit-path", default=AUDIT_FILE)
    return parser.parse_args()


def main() -> None:
    """Run the mock path by default or an explicitly approved Practice path."""
    args = parse_args()
    if not args.approve_candidate:
        raise SystemExit("refusing: --approve-candidate is required")
    if args.gateway == "practice":
        if not args.execute_practice_order:
            raise SystemExit("refusing: --execute-practice-order is required")
        if args.confirm != CONFIRMATION_PHRASE:
            raise SystemExit("refusing: --confirm PRACTICE is required")
        gateway: OandaGateway = OandaPracticeClient(
            OandaConfig.from_file(args.config)
        )
    else:
        gateway = MockOandaPracticeClient()
    candidate_id = manual_candidate_id(args.instrument, args.units)
    order = PracticeOrder(
        candidate_id=candidate_id,
        instrument=args.instrument,
        units=args.units,
    )
    approval = ApprovalRecord.for_order(
        order,
        operator=args.operator,
        approved_at=datetime.now(UTC).isoformat(),
    )
    payload = run_lifecycle(
        gateway,
        order,
        approval,
        close_trade=args.close_practice_trade,
        audit_path=args.audit_path,
    )
    print(json.dumps(sanitize(payload), indent=2, sort_keys=True))
    print(f"Sanitized audit written to {args.audit_path}")


if __name__ == "__main__":
    main()
