"""Tests for the matching mock and fxTrade Practice gateways."""

from __future__ import annotations

import io
import json
import os
import sys
from dataclasses import replace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from oanda_practice import (  # noqa: E402
    MockOandaPracticeClient,
    OandaConfig,
    OandaPracticeClient,
    PRACTICE_API_URL,
    PracticeOrder,
    validate_order,
)
from ch29_practice_order_demo import (  # noqa: E402
    ApprovalRecord,
    extract_trade_id,
    manual_candidate_id,
    run_lifecycle,
    sanitize,
)


class FakeResponse:
    """Context-managed urllib response used by client tests."""

    def __init__(self, payload: dict) -> None:
        self._body = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.headers = {"RequestID": "request-7"}

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args) -> None:
        return None

    def read(self) -> bytes:
        return self._body.read()


def _order() -> PracticeOrder:
    return PracticeOrder(
        candidate_id="cycle-1-EUR_USD",
        instrument="EUR_USD",
        units=1,
        stop_loss="1.07000",
        take_profit="1.09000",
    )


def _approval(order: PracticeOrder) -> ApprovalRecord:
    return ApprovalRecord.for_order(
        order,
        operator="test-operator",
        approved_at="2027-01-15T08:05:00Z",
    )


def test_config_accepts_only_practice_or_demo(tmp_path) -> None:
    path = tmp_path / "oanda.cfg"
    path.write_text(
        "[oanda]\naccount_id = example\naccess_token = secret\n"
        "account_type = practice\n",
        encoding="utf-8",
    )
    config = OandaConfig.from_file(str(path))
    assert config.account_type == "practice"
    path.write_text(
        "[oanda]\naccount_id = example\naccess_token = secret\n"
        "account_type = live\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="practice or demo"):
        OandaConfig.from_file(str(path))


def test_order_validation_enforces_allowlist_and_units() -> None:
    validate_order(_order())
    with pytest.raises(ValueError, match="allowlisted"):
        validate_order(PracticeOrder("candidate", "BTC_USD", 1))
    with pytest.raises(ValueError, match="nonzero"):
        validate_order(PracticeOrder("candidate", "EUR_USD", 0))


def test_mock_runs_complete_order_lifecycle() -> None:
    gateway = MockOandaPracticeClient()
    summary = gateway.account_summary()
    assert summary["account"]["openTradeCount"] == 0
    checkpoint = summary["lastTransactionID"]
    candles = gateway.candles("EUR_USD", count=2)
    assert len(candles["candles"]) == 2
    assert all(item["complete"] for item in candles["candles"])

    receipt = gateway.create_market_order(_order())
    fill = receipt["orderFillTransaction"]
    transaction_id = fill["id"]
    trade_id = fill["tradeOpened"]["tradeID"]
    transactions = gateway.transactions_since(checkpoint)["transactions"]
    assert [item["type"] for item in transactions] == [
        "MARKET_ORDER",
        "ORDER_FILL",
    ]
    assert gateway.transaction(transaction_id)["transaction"]["type"] == (
        "ORDER_FILL"
    )
    assert gateway.trade(trade_id)["trade"]["state"] == "OPEN"
    assert len(gateway.open_trades()["trades"]) == 1

    closed = gateway.close_trade(trade_id)
    assert closed["orderFillTransaction"]["tradesClosed"][0][
        "tradeID"
    ] == trade_id
    assert gateway.trade(trade_id)["trade"]["state"] == "CLOSED"
    assert gateway.open_trades()["trades"] == []


def test_real_client_is_fixed_to_practice_host() -> None:
    requests = []

    def opener(request, timeout):
        requests.append((request, timeout))
        return FakeResponse({"account": {"id": "example"}})

    client = OandaPracticeClient(
        OandaConfig("example", "secret", "practice"), opener=opener
    )
    payload = client.account_summary()
    request, timeout = requests[0]
    assert request.full_url == (
        f"{PRACTICE_API_URL}/v3/accounts/example/summary"
    )
    assert request.get_header("Authorization") == "Bearer secret"
    assert timeout > 0
    assert payload["_request_id"] == "request-7"


def test_real_client_builds_expected_order_request() -> None:
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return FakeResponse({"orderCreateTransaction": {"id": "1"}})

    client = OandaPracticeClient(
        OandaConfig("example", "secret", "demo"), opener=opener
    )
    client.create_market_order(_order())
    request = requests[0]
    assert request.method == "POST"
    assert request.full_url.endswith("/v3/accounts/example/orders")
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["order"]["type"] == "MARKET"
    assert payload["order"]["units"] == "1"
    assert payload["order"]["clientExtensions"]["id"] == (
        "cycle-1-EUR_USD"
    )


def test_sanitizer_removes_account_and_user_identifiers() -> None:
    clean = sanitize(
        {
            "account": {"id": "account-1", "currency": "EUR"},
            "transaction": {
                "accountID": "account-1",
                "requestID": "request-1",
                "userID": 7,
            },
        }
    )
    assert clean["account"]["id"] == "<REDACTED>"
    assert clean["transaction"] == {
        "accountID": "<REDACTED>",
        "requestID": "<REDACTED>",
        "userID": "<REDACTED>",
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"instrument": "GBP_USD"},
        {"units": -1},
        {"stop_loss": "1.06000"},
        {"take_profit": "1.10000"},
    ],
)
def test_approval_rejects_order_payload_tampering(
    changes, monkeypatch
) -> None:
    order = _order()
    approval = _approval(order)
    gateway = MockOandaPracticeClient()

    def fail_submit(_order):
        raise AssertionError("tampered order reached submission")

    monkeypatch.setattr(gateway, "create_market_order", fail_submit)
    with pytest.raises(ValueError, match="complete order payload"):
        run_lifecycle(
            gateway,
            replace(order, **changes),
            approval,
            close_trade=False,
        )


def test_approval_requires_a_payload_binding(monkeypatch) -> None:
    order = _order()
    approval = ApprovalRecord(
        candidate_id=order.candidate_id,
        operator="test-operator",
        approved_at="2027-01-15T08:05:00Z",
    )
    gateway = MockOandaPracticeClient()

    def fail_submit(_order):
        raise AssertionError("unbound order reached submission")

    monkeypatch.setattr(gateway, "create_market_order", fail_submit)
    with pytest.raises(ValueError, match="complete order payload"):
        run_lifecycle(gateway, order, approval, close_trade=False)


def test_manual_candidate_ids_are_side_sensitive_and_deterministic() -> None:
    long_id = manual_candidate_id("EUR_USD", 100)
    short_id = manual_candidate_id("EUR_USD", -100)
    assert long_id != short_id
    assert long_id == manual_candidate_id("EUR_USD", 100)
    assert short_id == manual_candidate_id("EUR_USD", -100)


@pytest.mark.parametrize("outcome", ["tradesReduced", "tradesClosed"])
def test_extract_trade_id_handles_reduction_and_closure(outcome) -> None:
    receipt = {
        "orderFillTransaction": {
            outcome: [{"tradeID": "trade-7", "units": "1"}]
        }
    }
    assert extract_trade_id(receipt) == "trade-7"


def test_submission_receipt_survives_post_submit_failure(tmp_path) -> None:
    class FailingLookupGateway(MockOandaPracticeClient):
        def transactions_since(self, transaction_id: str) -> dict:
            raise RuntimeError("simulated post-submit lookup failure")

    order = _order()
    path = tmp_path / "practice-audit.json"
    with pytest.raises(RuntimeError, match="post-submit lookup failure"):
        run_lifecycle(
            FailingLookupGateway(),
            order,
            _approval(order),
            close_trade=False,
            audit_path=str(path),
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    fill = payload["order_receipt"]["orderFillTransaction"]
    assert fill["tradeOpened"]["units"] == "1"
    assert payload["order"]["units"] == 1
    assert payload["approval"]["order_payload_hash"]
    assert "fill_confirmation" not in payload
