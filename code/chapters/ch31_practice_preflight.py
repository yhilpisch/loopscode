"""The AI Engineering Stack.
Chapter 31 - Deployment and Operations.

Run a read-only operational preflight through the deterministic mock
or OANDA fxTrade Practice gateway. The check retrieves an account
summary, recent candles, and open trades, then writes a sanitized
atomic audit record. It never creates, modifies, or closes an order.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from ch29_practice_order_demo import persist_audit, sanitize
from oanda_practice import (
    MockOandaPracticeClient,
    OandaConfig,
    OandaGateway,
    OandaPracticeClient,
)

AUDIT_FILE = "practice_preflight_audit.json"
CONFIRMATION_PHRASE = "PRACTICE-READ"


def run_preflight(
    gateway: OandaGateway,
    instrument: str = "EUR_USD",
    since_transaction: str = "",
) -> dict[str, Any]:
    """Return read-only evidence from one mock or Practice gateway."""
    payload = {
        "schema_version": 1,
        "check": "read_only_practice_preflight",
        "account_summary": gateway.account_summary(),
        "market_data": gateway.candles(
            instrument,
            count=3,
            granularity="H1",
        ),
        "open_trades": gateway.open_trades(),
    }
    if since_transaction:
        payload["transactions_since_checkpoint"] = (
            gateway.transactions_since(since_transaction)
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gateway",
        choices=("mock", "practice"),
        default="mock",
    )
    parser.add_argument("--config", default="oanda.cfg")
    parser.add_argument("--instrument", default="EUR_USD")
    parser.add_argument("--since-transaction", default="")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--audit-path", default=AUDIT_FILE)
    return parser.parse_args()


def main() -> None:
    """Run the mock check or an explicitly confirmed Practice read."""
    args = parse_args()
    if args.gateway == "practice":
        if args.confirm != CONFIRMATION_PHRASE:
            raise SystemExit("refusing: --confirm PRACTICE-READ is required")
        gateway: OandaGateway = OandaPracticeClient(
            OandaConfig.from_file(args.config)
        )
    else:
        gateway = MockOandaPracticeClient()
    payload = run_preflight(
        gateway,
        args.instrument,
        args.since_transaction,
    )
    persist_audit(args.audit_path, payload)
    print(json.dumps(sanitize(payload), indent=2, sort_keys=True))
    print(f"Sanitized preflight audit written to {args.audit_path}")


if __name__ == "__main__":
    main()
