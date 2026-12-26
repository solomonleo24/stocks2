"""Robinhood-facing types + BrokerClient protocol.

Python cannot call the RH MCP tools directly; the orchestrator takes a
``BrokerClient`` (implemented by a thin MCP adapter in the Pi session /
tests via fakes). All methods return plain dicts shaped like the MCP
``structuredContent.data`` payloads, so parsing lives here, not in the
adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class RHLeg:
    """One RH order leg."""

    option_id: str
    side: str  # 'buy' | 'sell'
    position_effect: str  # 'open' | 'close'
    ratio_quantity: int = 1


@dataclass(frozen=True)
class RHOrder:
    """A ready-to-review RH order (options or equity)."""

    legs: tuple[RHLeg, ...] = ()
    symbol: str = ""  # equity only
    side: str = ""  # equity only: 'buy' | 'sell'
    quantity: str = "1"
    price: str | None = None  # limit price (per contract / per share)
    direction: str | None = None  # options multi-leg: 'debit' | 'credit'
    type: str = "limit"
    time_in_force: str = "gfd"
    ref_id: str = ""
    tag: str = ""

    @property
    def is_equity(self) -> bool:
        """True for an equity (non-option) order."""
        return bool(self.symbol) and not self.legs


class BrokerClient(Protocol):
    """Duck-typed RH MCP client. Every method returns structuredContent.data."""

    def get_accounts(self) -> dict: ...
    def get_trade_approval_setting(self, account_number: str) -> dict: ...
    def get_option_instruments(self, **kwargs: Any) -> dict: ...
    def get_option_quotes(self, instrument_ids: list[str]) -> dict: ...
    def get_equity_quotes(self, symbols: list[str]) -> dict: ...
    def get_option_positions(self, account_number: str, **kwargs: Any) -> dict: ...
    def get_equity_positions(self, account_number: str, **kwargs: Any) -> dict: ...
    def review_option_order(self, **kwargs: Any) -> dict: ...
    def review_equity_order(self, **kwargs: Any) -> dict: ...
    def place_option_order(self, **kwargs: Any) -> dict: ...
    def place_equity_order(self, **kwargs: Any) -> dict: ...
    def get_trade_approvals(self, **kwargs: Any) -> dict: ...
    def get_option_orders(self, **kwargs: Any) -> dict: ...
    def get_equity_orders(self, **kwargs: Any) -> dict: ...


@dataclass
class LivePosition:
    """One open RH position, normalized across options/equity."""

    instrument_key: str  # 'SYMBOL' or 'SYMBOL|expiry|strike|call/put'
    option_id: str = ""
    symbol: str = ""
    qty: int = 0  # signed: long +, short -
    average_price: float = 0.0


def parse_option_positions(data: dict) -> list[LivePosition]:
    """Parse get_option_positions payload (needs instrument lookup for keys).

    Returns positions keyed by option_id; callers resolve strike/expiry
    via :func:`src.sandbox.promotion.sources.LiveQuoteSource.instrument_map`.
    """
    out = []
    for p in data.get("positions") or []:
        try:
            qty = int(float(p.get("quantity", 0)))
        except (TypeError, ValueError):
            qty = 0
        if qty == 0:
            continue
        out.append(LivePosition(
            instrument_key=p.get("option_id", ""),
            option_id=p.get("option_id", ""),
            symbol=p.get("chain_symbol", ""),
            qty=-qty if p.get("type") == "short" else qty,
            average_price=float(p.get("average_price") or 0),
        ))
    return out


def parse_equity_positions(data: dict) -> list[LivePosition]:
    """Parse get_equity_positions payload into signed positions."""
    out = []
    for p in data.get("positions") or []:
        try:
            qty = int(float(p.get("quantity", 0)))
        except (TypeError, ValueError):
            qty = 0
        if qty == 0:
            continue
        out.append(LivePosition(
            instrument_key=p.get("symbol", ""),
            symbol=p.get("symbol", ""),
            qty=qty,
            average_price=float(p.get("average_buy_price") or 0),
        ))
    return out
