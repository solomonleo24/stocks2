"""PMCC strategy (reference implementation).

Buys a deep-ITM long call (LEAPS) and sells an OTM short call against
it, rolling the short call when DTE or delta rules trigger, and closing
the whole position when the long call's DTE falls below the exit floor.
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Any

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Leg, Order, Option, Right
from src.sandbox.pricing.chain import find_strike_by_delta
from src.sandbox.strategies.base import Strategy
from src.sandbox.strategies.builders import pmcc_entry


class PmccStrategy(Strategy):
    """Poor man's covered call: long LEAPS + rolling short calls.

    Params:
        long_delta: LEAPS target delta (default 0.80).
        short_delta: Short call target delta (default 0.30).
        long_min_dte / long_max_dte: LEAPS DTE window.
        short_min_dte / short_max_dte: Short call DTE window.
        roll_dte: Roll the short call when DTE <= this (default 7).
        roll_delta: Roll when short |delta| >= this (default 0.40).
        close_long_dte: Close everything when long DTE <= this (default 60).
        contracts: Pairs per entry (default 1).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.long_delta: float = self.params.get("long_delta", 0.80)
        self.short_delta: float = self.params.get("short_delta", 0.30)
        self.long_min_dte: int = self.params.get("long_min_dte", 180)
        self.long_max_dte: int = self.params.get("long_max_dte", 500)
        self.short_min_dte: int = self.params.get("short_min_dte", 20)
        self.short_max_dte: int = self.params.get("short_max_dte", 45)
        self.roll_dte: int = self.params.get("roll_dte", 7)
        self.roll_delta: float = self.params.get("roll_delta", 0.40)
        self.close_long_dte: int = self.params.get("close_long_dte", 60)
        self.contracts: int = self.params.get("contracts", 1)
        self._short: Option | None = None
        self._long: Option | None = None
        # Lifecycle tag: entry, rolls, and the final close all share it
        # so per-tag P&L is one round trip across the position's life.
        self._entry_tag: str | None = None

    # ------------------------------------------------------------------
    def on_bar(self, ctx: Any) -> list[Order]:
        """Entry, short-call roll, and long-call exit management."""
        self._sync(ctx)
        orders: list[Order] = []

        if self._long is None and self._short is None:
            entry = self._entry_order(ctx)
            if entry is not None:
                orders.append(entry)
            return orders

        if self._long is not None:
            long_dte = dte(ctx.date, self._long.expiry)
            if long_dte <= self.close_long_dte:
                # Exit everything: close short first, then the long.
                if self._short is not None and ctx.portfolio.position(self._short) < 0:
                    orders.append(self._close_short(ctx))
                elif ctx.portfolio.position(self._long) > 0:
                    orders.append(
                        Order(
                            legs=(Leg(self._long, -self.contracts),),
                            tag=self._entry_tag or "pmcc-closelong",
                        )
                    )
                return orders
            if self._short is not None and ctx.portfolio.position(self._short) < 0:
                if self._should_roll(ctx):
                    orders.append(self._close_short(ctx))
            elif self._short is None and self._long is not None:
                # After a roll (or an assignment), sell the next short call
                # against the still-held long call.
                fresh = self._new_short_order(ctx)
                if fresh is not None:
                    orders.append(fresh)
        return orders

    # ------------------------------------------------------------------
    def _sync(self, ctx: Any) -> None:
        """Recover state from positions after fills/lifecycle events."""
        for instr, qty in ctx.portfolio.positions.items():
            if not isinstance(instr, Option) or instr.right is not Right.CALL:
                continue
            if qty > 0:
                # Track the longest-dated long call (the LEAPS).
                if self._long is None or instr.expiry > self._long.expiry:
                    self._long = instr
            elif qty < 0:
                self._short = instr
        # Drop stale shorts that got assigned/expired away.
        if self._short is not None and ctx.portfolio.position(self._short) >= 0:
            self._short = None
        if self._long is not None and ctx.portfolio.position(self._long) <= 0:
            self._long = None
        # Position fully closed → clear the lifecycle tag for the next entry.
        if self._long is None and self._short is None:
            self._entry_tag = None

    def _entry_order(self, ctx: Any) -> Order | None:
        """Emit the LEAPS + short call entry."""
        order = pmcc_entry(
            ctx.chain_builder,
            ctx.date,
            long_delta=self.long_delta,
            short_delta=self.short_delta,
            long_min_dte=self.long_min_dte,
            long_max_dte=self.long_max_dte,
            short_min_dte=self.short_min_dte,
            short_max_dte=self.short_max_dte,
            contracts=self.contracts,
            tag=f"pmcc-{ctx.date.isoformat()}",
        )
        if order is None:
            return None
        self._long = order.legs[0].instrument
        self._short = order.legs[1].instrument
        self._entry_tag = order.tag
        return order

    def _new_short_order(self, ctx: Any) -> Order | None:
        """Sell a fresh short call against the held long call (post-roll)."""
        assert self._long is not None
        found = find_strike_by_delta(
            ctx.chain_builder,
            ctx.date,
            Right.CALL,
            self.short_delta,
            self.short_min_dte,
            min(self.short_max_dte, max(dte(ctx.date, self._long.expiry), self.short_min_dte)),
        )
        if found is None:
            return None
        short_opt, _ = found
        if short_opt.expiry > self._long.expiry:
            return None
        self._short = short_opt
        return Order(
            legs=(Leg(short_opt, -self.contracts),),
            tag=self._entry_tag or "pmcc-rollsell",
        )

    def _should_roll(self, ctx: Any) -> bool:
        """True when the short call hits a roll rule."""
        assert self._short is not None
        remaining = dte(ctx.date, self._short.expiry)
        delta = abs(ctx.quote(self._short).delta)
        return remaining <= self.roll_dte or delta >= self.roll_delta

    def _close_short(self, ctx: Any) -> Order:
        """Buy back the short call (roll/exit leg)."""
        assert self._short is not None
        return Order(
            legs=(Leg(self._short, self.contracts),),
            tag=self._entry_tag or "pmcc-rollshort",
        )