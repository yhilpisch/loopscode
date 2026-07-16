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


@dataclass(frozen=True)
class ApprovalRecord:
    """Explicit operator approval attached to one immutable candidate."""

    candidate_id: str
    operator: str
    approved_at: str
    environment: str = "practice"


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
    """Return the trade opened by an immediately filled market order."""
    fill = receipt.get("orderFillTransaction", {})
    opened = fill.get("tradeOpened", {})
    trade_id = str(opened.get("tradeID", ""))
    if not trade_id:
        raise RuntimeError("Practice order did not open a trade")
    return trade_id


def run_lifecycle(
    gateway: OandaGateway,
    order: PracticeOrder,
    approval: ApprovalRecord,
    *,
    close_trade: bool,
) -> dict[str, Any]:
    """Execute and confirm one approved order through either gateway."""
    if approval.candidate_id != order.candidate_id:
        raise ValueError("approval does not match the order candidate")
    account = gateway.account_summary()
    checkpoint = str(account.get("lastTransactionID", ""))
    if not checkpoint:
        raise RuntimeError(
            "account summary did not provide a transaction checkpoint"
        )
    market_data = gateway.candles(order.instrument, count=3, granularity="H1")
    receipt = gateway.create_market_order(order)
    transactions_after_checkpoint = gateway.transactions_since(checkpoint)
    fill = receipt.get("orderFillTransaction", {})
    fill_id = str(fill.get("id", ""))
    if not fill_id:
        raise RuntimeError("Practice order was not filled")
    transaction = gateway.transaction(fill_id)
    trade_id = extract_trade_id(receipt)
    trade = gateway.trade(trade_id)
    open_trades = gateway.open_trades()
    closed = gateway.close_trade(trade_id) if close_trade else None
    final_trade = gateway.trade(trade_id) if close_trade else trade
    return {
        "schema_version": 1,
        "approval": asdict(approval),
        "order": asdict(order),
        "account_summary": account,
        "transaction_checkpoint": checkpoint,
        "market_data": market_data,
        "order_receipt": receipt,
        "transactions_after_checkpoint": transactions_after_checkpoint,
        "fill_confirmation": transaction,
        "trade": trade,
        "open_trades_after_fill": open_trades,
        "close_receipt": closed,
        "final_trade": final_trade,
    }


def persist_audit(path: str, payload: dict[str, Any]) -> None:
    """Atomically persist a sanitized lifecycle record."""
    clean = sanitize(payload)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(clean, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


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
    candidate_id = f"manual-2027-{args.instrument}-{abs(args.units)}"
    order = PracticeOrder(
        candidate_id=candidate_id,
        instrument=args.instrument,
        units=args.units,
    )
    approval = ApprovalRecord(
        candidate_id=candidate_id,
        operator=args.operator,
        approved_at=datetime.now(UTC).isoformat(),
    )
    payload = run_lifecycle(
        gateway,
        order,
        approval,
        close_trade=args.close_practice_trade,
    )
    persist_audit(args.audit_path, payload)
    print(json.dumps(sanitize(payload), indent=2, sort_keys=True))
    print(f"Sanitized audit written to {args.audit_path}")


if __name__ == "__main__":
    main()
