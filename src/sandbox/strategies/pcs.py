"""Put credit spread strategy (reference implementation).

Sells a put credit spread at a target delta within a DTE window, takes
profit at a fraction of the entry credit, and rolls when DTE falls to
the roll threshold or the short delta blows through the roll delta.
Roll and exit rules live here; strike selection is in the builders.
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Any

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Leg, Order, Option, Right
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.builders import put_credit_spread


class PutCreditSpreadStrategy(Strategy):
    """Sell put credit spreads, take profit / roll by rules.

    Params:
        short_delta: Target short put delta (default 0.30).
        min_dte / max_dte: DTE window for new entries.
        roll_dte: Roll when DTE <= this (default 7).
        roll_delta: Roll when short |delta| >= this (default 0.50).
        tp_credit: Close when buyback cost <= this fraction of credit.
        width: Spread width (default one grid step).
        contracts: Contracts per spread (default 1).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.short_delta: float = self.params.get("short_delta", 0.30)
        self.min_dte: int = self.params.get("min_dte", 25)
        self.max_dte: int = self.params.get("max_dte", 45)
        self.roll_dte: int = self.params.get("roll_dte", 7)
        self.roll_delta: float = self.params.get("roll_delta", 0.50)
        self.tp_credit: float = self.params.get("tp_credit", 0.50)
        self.width: float | None = self.params.get("width")
        self.contracts: int = self.params.get("contracts", 1)
        # tag -> {"short": Option, "long": Option, "credit": float,
        #         "contracts": int, "opened": date}
        self._open: dict[str, dict] = {}

    # ------------------------------------------------------------------
    def on_bar(self, ctx: Any) -> list[Order]:
        """Manage the open spread, then consider a new entry."""
        orders: list[Order] = []
        self._sync(ctx)
        for tag in list(self._open):
            close = self._exit_order(ctx, tag)
            if close is not None:
                orders.append(close)
        if not self._open and not orders:
            entry = self._entry_order(ctx)
            if entry is not None:
                orders.append(entry)
        return orders

    # ------------------------------------------------------------------
    def _sync(self, ctx: Any) -> None:
        """Drop tracked spreads whose short put is no longer open."""
        for tag in list(self._open):
            short: Option = self._open[tag]["short"]
            if ctx.portfolio.position(short) >= 0:
                del self._open[tag]

    def _entry_order(self, ctx: Any) -> Order | None:
        """Emit a new spread when flat."""
        order = put_credit_spread(
            ctx.chain_builder,
            ctx.date,
            short_delta=self.short_delta,
            width=self.width,
            contracts=self.contracts,
            min_dte=self.min_dte,
            max_dte=self.max_dte,
            tag=f"pcs-{ctx.date.isoformat()}",
        )
        if order is None:
            return None
        short_leg = order.legs[0]
        long_leg = order.legs[1]
        est_credit = (
            ctx.quote(short_leg.instrument).mid * 100 * self.contracts
            - ctx.quote(long_leg.instrument).mid * 100 * self.contracts
        )
        self._open[order.tag] = {
            "short": short_leg.instrument,
            "long": long_leg.instrument,
            "credit": est_credit,
            "contracts": self.contracts,
            "opened": ctx.date,
        }
        return order

    def _exit_order(self, ctx: Any, tag: str) -> Order | None:
        """Close the tracked spread on take-profit or roll rules."""
        info = self._open[tag]
        short: Option = info["short"]
        long: Option = info["long"]
        remaining_dte = dte(ctx.date, short.expiry)
        short_quote = ctx.quote(short)

        roll = remaining_dte <= self.roll_dte or abs(short_quote.delta) >= self.roll_delta
        buyback = (short_quote.ask - ctx.quote(long).bid) * 100 * info["contracts"]
        take_profit = info["credit"] > 0 and buyback <= self.tp_credit * info["credit"]

        if not (roll or take_profit):
            return None
        # Lifecycle orders reuse the entry tag so per-tag P&L is one
        # round trip (entry credit + exit debit grouped together).
        return Order(
            legs=(
                Leg(short, info["contracts"]),
                Leg(long, -info["contracts"]),
            ),
            tag=tag,
        )