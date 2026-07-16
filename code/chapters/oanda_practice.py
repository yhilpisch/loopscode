"""The AI Engineering Stack.
Chapter 29 - Turning the Application into an Autonomous Loop.

Provide matching mock and OANDA fxTrade Practice implementations for
market data, account inspection, order placement, confirmation lookup,
trade inspection, and trade closure.

(c) Dr. Yves J. Hilpisch
AI-supported by various LLMs
The Python Quants GmbH | https://tpq.io
https://hilpisch.com | https://linktr.ee/dyjh
"""

from __future__ import annotations

import configparser
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

PRACTICE_API_URL = "https://api-fxpractice.oanda.com"
DEFAULT_TIMEOUT = 15.0
DEFAULT_MAX_UNITS = 1000
DEFAULT_INSTRUMENTS = frozenset(
    {
        "AUD_USD",
        "EUR_GBP",
        "EUR_JPY",
        "EUR_USD",
        "GBP_JPY",
        "GBP_USD",
        "USD_CAD",
        "USD_JPY",
        "XAU_USD",
    }
)


@dataclass(frozen=True)
class OandaConfig:
    """Credentials for one fxTrade Practice account."""

    account_id: str
    access_token: str
    account_type: str

    @classmethod
    def from_file(cls, path: str = "oanda.cfg") -> "OandaConfig":
        """Load and validate the ignored local configuration file."""
        parser = configparser.ConfigParser()
        loaded = parser.read(path)
        if not loaded or "oanda" not in parser:
            raise ValueError(f"missing [oanda] configuration in {path}")
        section = parser["oanda"]
        config = cls(
            account_id=section.get("account_id", "").strip(),
            access_token=section.get("access_token", "").strip(),
            account_type=section.get("account_type", "").strip().lower(),
        )
        if not config.account_id or not config.access_token:
            raise ValueError("OANDA account_id and access_token are required")
        if config.account_type not in {"practice", "demo"}:
            raise ValueError("account_type must be practice or demo")
        return config


@dataclass(frozen=True)
class PracticeOrder:
    """A human-approved market order for an fxTrade Practice account."""

    candidate_id: str
    instrument: str
    units: int
    stop_loss: str | None = None
    take_profit: str | None = None

    def payload(self) -> dict[str, Any]:
        """Return the v20 market-order request body."""
        order: dict[str, Any] = {
            "type": "MARKET",
            "instrument": self.instrument,
            "units": str(self.units),
            "timeInForce": "FOK",
            "positionFill": "DEFAULT",
            "clientExtensions": {
                "id": self.candidate_id[:128],
                "tag": "book-capstone",
            },
        }
        if self.stop_loss is not None:
            order["stopLossOnFill"] = {
                "price": self.stop_loss,
                "timeInForce": "GTC",
            }
        if self.take_profit is not None:
            order["takeProfitOnFill"] = {
                "price": self.take_profit,
                "timeInForce": "GTC",
            }
        return {"order": order}


class OandaGateway(Protocol):
    """Shared surface implemented by the mock and Practice gateways."""

    def account_summary(self) -> dict[str, Any]: ...

    def candles(
        self,
        instrument: str,
        *,
        count: int = 100,
        granularity: str = "H1",
    ) -> dict[str, Any]: ...

    def create_market_order(self, order: PracticeOrder) -> dict[str, Any]: ...

    def transaction(self, transaction_id: str) -> dict[str, Any]: ...

    def transactions_since(self, transaction_id: str) -> dict[str, Any]: ...

    def trade(self, trade_id: str) -> dict[str, Any]: ...

    def open_trades(self) -> dict[str, Any]: ...

    def close_trade(self, trade_id: str) -> dict[str, Any]: ...


def validate_order(
    order: PracticeOrder,
    *,
    instruments: frozenset[str] = DEFAULT_INSTRUMENTS,
    max_units: int = DEFAULT_MAX_UNITS,
) -> None:
    """Reject an order that exceeds the fixed Practice boundary."""
    if order.instrument not in instruments:
        raise ValueError(f"instrument is not allowlisted: {order.instrument}")
    if order.units == 0 or abs(order.units) > max_units:
        raise ValueError(f"units must be nonzero and at most {max_units}")
    if not order.candidate_id:
        raise ValueError("candidate_id is required")


class OandaPracticeClient:
    """Small stdlib client fixed to the fxTrade Practice REST host."""

    def __init__(
        self,
        config: OandaConfig,
        *,
        opener: Any | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_units: int = DEFAULT_MAX_UNITS,
    ) -> None:
        if config.account_type not in {"practice", "demo"}:
            raise ValueError("only an fxTrade Practice account is accepted")
        self._config = config
        self._opener = opener or urllib.request.urlopen
        self._timeout = timeout
        self._max_units = max_units

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        encoded_query = ""
        if query:
            encoded_query = "?" + urllib.parse.urlencode(query)
        url = PRACTICE_API_URL + path + encoded_query
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept-Datetime-Format": "RFC3339",
                "Authorization": f"Bearer {self._config.access_token}",
                "Content-Type": "application/json",
                "User-Agent": "building-effective-ai-workflows/1.0",
            },
            method=method,
        )
        try:
            with self._opener(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
                request_id = response.headers.get("RequestID")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OANDA Practice request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"OANDA Practice request failed: {exc}") from exc
        if request_id:
            payload["_request_id"] = request_id
        return payload

    @property
    def account_id(self) -> str:
        """Return the configured account identifier without logging it."""
        return self._config.account_id

    def account_summary(self) -> dict[str, Any]:
        return self._request(
            "GET", f"/v3/accounts/{self.account_id}/summary"
        )

    def candles(
        self,
        instrument: str,
        *,
        count: int = 100,
        granularity: str = "H1",
    ) -> dict[str, Any]:
        if instrument not in DEFAULT_INSTRUMENTS:
            raise ValueError(f"instrument is not allowlisted: {instrument}")
        if count < 1 or count > 5000:
            raise ValueError("count must be between 1 and 5000")
        return self._request(
            "GET",
            f"/v3/instruments/{instrument}/candles",
            query={
                "count": count,
                "granularity": granularity,
                "price": "M",
            },
        )

    def create_market_order(self, order: PracticeOrder) -> dict[str, Any]:
        validate_order(order, max_units=self._max_units)
        return self._request(
            "POST",
            f"/v3/accounts/{self.account_id}/orders",
            body=order.payload(),
        )

    def transaction(self, transaction_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v3/accounts/{self.account_id}/transactions/{transaction_id}",
        )

    def transactions_since(self, transaction_id: str) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/v3/accounts/{self.account_id}/transactions/sinceid",
            query={"id": transaction_id},
        )

    def trade(self, trade_id: str) -> dict[str, Any]:
        return self._request(
            "GET", f"/v3/accounts/{self.account_id}/trades/{trade_id}"
        )

    def open_trades(self) -> dict[str, Any]:
        return self._request(
            "GET", f"/v3/accounts/{self.account_id}/openTrades"
        )

    def close_trade(self, trade_id: str) -> dict[str, Any]:
        return self._request(
            "PUT",
            f"/v3/accounts/{self.account_id}/trades/{trade_id}/close",
            body={"units": "ALL"},
        )


class MockOandaPracticeClient:
    """Stateful deterministic implementation of the complete gateway."""

    def __init__(self) -> None:
        self._next_id = 1000
        self._transactions: dict[str, dict[str, Any]] = {}
        self._trades: dict[str, dict[str, Any]] = {}

    def _id(self) -> str:
        self._next_id += 1
        return str(self._next_id)

    def account_summary(self) -> dict[str, Any]:
        return {
            "account": {
                "id": "<PRACTICE_ACCOUNT>",
                "alias": "Book Capstone Practice",
                "currency": "EUR",
                "balance": "100000.0000",
                "NAV": "100000.0000",
                "openTradeCount": len(self._trades),
                "pendingOrderCount": 0,
            },
            "lastTransactionID": str(self._next_id),
        }

    def candles(
        self,
        instrument: str,
        *,
        count: int = 100,
        granularity: str = "H1",
    ) -> dict[str, Any]:
        if instrument not in DEFAULT_INSTRUMENTS:
            raise ValueError(f"instrument is not allowlisted: {instrument}")
        template = [
            ("2027-01-04T09:00:00Z", "1.08000", "1.08120"),
            ("2027-01-04T10:00:00Z", "1.08120", "1.08210"),
            ("2027-01-04T11:00:00Z", "1.08210", "1.08300"),
        ]
        candles = [
            {
                "complete": True,
                "time": time,
                "volume": 100 + index,
                "mid": {
                    "o": opening,
                    "h": closing,
                    "l": opening,
                    "c": closing,
                },
            }
            for index, (time, opening, closing) in enumerate(template)
        ]
        return {
            "instrument": instrument,
            "granularity": granularity,
            "candles": candles[-min(count, len(candles)) :],
        }

    def create_market_order(self, order: PracticeOrder) -> dict[str, Any]:
        validate_order(order)
        create_id = self._id()
        fill_id = self._id()
        trade_id = fill_id
        create = {
            "id": create_id,
            "type": "MARKET_ORDER",
            "instrument": order.instrument,
            "units": str(order.units),
            "clientExtensions": {
                "id": order.candidate_id,
                "tag": "book-capstone",
            },
        }
        fill = {
            "id": fill_id,
            "type": "ORDER_FILL",
            "orderID": create_id,
            "instrument": order.instrument,
            "units": str(order.units),
            "price": "1.08310",
            "tradeOpened": {
                "tradeID": trade_id,
                "units": str(order.units),
            },
        }
        trade = {
            "id": trade_id,
            "instrument": order.instrument,
            "initialUnits": str(order.units),
            "currentUnits": str(order.units),
            "price": "1.08310",
            "openTime": "2027-01-04T12:00:00Z",
            "state": "OPEN",
            "unrealizedPL": "0.0000",
            "realizedPL": "0.0000",
        }
        self._transactions[create_id] = create
        self._transactions[fill_id] = fill
        self._trades[trade_id] = trade
        return {
            "orderCreateTransaction": create,
            "orderFillTransaction": fill,
            "lastTransactionID": fill_id,
        }

    def transaction(self, transaction_id: str) -> dict[str, Any]:
        transaction = self._transactions.get(transaction_id)
        if transaction is None:
            raise KeyError(f"unknown transaction: {transaction_id}")
        return {
            "transaction": dict(transaction),
            "lastTransactionID": str(self._next_id),
        }

    def transactions_since(self, transaction_id: str) -> dict[str, Any]:
        try:
            checkpoint = int(transaction_id)
        except ValueError as exc:
            raise ValueError("transaction ID must be numeric") from exc
        transactions = [
            dict(transaction)
            for key, transaction in sorted(
                self._transactions.items(),
                key=lambda item: int(item[0]),
            )
            if int(key) > checkpoint
        ]
        return {
            "transactions": transactions,
            "lastTransactionID": str(self._next_id),
        }

    def trade(self, trade_id: str) -> dict[str, Any]:
        trade = self._trades.get(trade_id)
        if trade is None:
            raise KeyError(f"unknown trade: {trade_id}")
        return {
            "trade": dict(trade),
            "lastTransactionID": str(self._next_id),
        }

    def open_trades(self) -> dict[str, Any]:
        return {
            "trades": [
                dict(trade)
                for trade in self._trades.values()
                if trade["state"] == "OPEN"
            ],
            "lastTransactionID": str(self._next_id),
        }

    def close_trade(self, trade_id: str) -> dict[str, Any]:
        trade = self._trades.get(trade_id)
        if trade is None:
            raise KeyError(f"unknown trade: {trade_id}")
        if trade["state"] != "OPEN":
            raise ValueError(f"trade is not open: {trade_id}")
        transaction_id = self._id()
        close = {
            "id": transaction_id,
            "type": "ORDER_FILL",
            "instrument": trade["instrument"],
            "price": "1.08380",
            "pl": "0.0007",
            "tradesClosed": [
                {
                    "tradeID": trade_id,
                    "units": trade["currentUnits"],
                    "realizedPL": "0.0007",
                }
            ],
        }
        trade["state"] = "CLOSED"
        trade["currentUnits"] = "0"
        trade["realizedPL"] = "0.0007"
        self._transactions[transaction_id] = close
        return {
            "orderCreateTransaction": {
                "id": transaction_id,
                "type": "MARKET_ORDER",
                "reason": "TRADE_CLOSE",
            },
            "orderFillTransaction": close,
            "lastTransactionID": transaction_id,
        }
