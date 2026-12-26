"""Corporate actions and option lifecycle: dividends, assignment, expiry.

Accounting rules:

- Dividends are credited as cash on the ex-date to long stock holders
  (never folded into price — ``Close`` is already split-adjusted).
- In-the-money options at expiry are exercised or assigned.
- Short calls are assigned early before an ex-dividend date when the
  dividend exceeds the option's remaining time value.
- PMCC rule: a short call covered by a long call with an equal or later
  expiry is handled by buying shares at market to deliver, keeping the
  long call.
"""

from __future__ import annotations

from datetime import date as date_type
from typing import Callable

from src.sandbox.core.types import Option, Right, Stock
from src.sandbox.data.market import MarketData
from src.sandbox.engine.portfolio import Portfolio
from src.sandbox.pricing.black_scholes import intrinsic

# Callable pricing an option's mid on a date (used for time value).
MidFn = Callable[[Option, date_type], float]

TAG_DIVIDENDS = "dividends"
TAG_EXPIRY = "expiry"
TAG_ASSIGNMENT = "assignment"


class Lifecycle:
    """Applies dividends, early assignment and expiry to the portfolio.

    Attributes:
        portfolio: Mutable portfolio state.
        market: Point-in-time market data for the underlying.
        option_mid: Prices an option's mid (for time-value checks).
    """

    def __init__(self, portfolio: Portfolio, market: MarketData, option_mid: MidFn) -> None:
        self.portfolio = portfolio
        self.market = market
        self.option_mid = option_mid

    # ------------------------------------------------------------------
    # Dividends
    # ------------------------------------------------------------------
    def dividends(self, d: date_type) -> None:
        """Credit cash dividends to long stock holders on ex-date ``d``."""
        bar = self.market.bar(d)
        if bar is None or bar.dividend <= 0:
            return
        for instr, qty in list(self.portfolio.positions.items()):
            if isinstance(instr, Stock) and qty > 0:
                self.portfolio.credit_cash(qty * bar.dividend, TAG_DIVIDENDS)

    # ------------------------------------------------------------------
    # Expiry
    # ------------------------------------------------------------------
    def expirations(self, d: date_type) -> None:
        """Exercise or assign every option expiring on ``d``."""
        spot = self.market.spot(d)
        expiring = [
            instr for instr in self.portfolio.positions
            if isinstance(instr, Option) and instr.expiry == d
        ]
        for opt in expiring:
            qty = self.portfolio.positions[opt]
            intr = intrinsic(spot, opt.strike, opt.right.value)
            if intr <= 0:
                # OTM at expiry: expires worthless, position already gone
                # (flat) — nothing to do beyond dropping the key.
                self.portfolio.adjust_position(opt, -qty)
                continue
            if isinstance(opt.right, Right) and opt.right is Right.CALL:
                self._expire_call(opt, qty, spot)
            else:
                self._expire_put(opt, qty, spot)

    def _expire_call(self, opt: Option, qty: int, spot: float) -> None:
        """Handle a call at expiry: long exercises, short is assigned."""
        if qty > 0:
            # Long call ITM: exercise — pay strike, receive shares.
            cost = opt.strike * 100 * qty
            if self.portfolio.cash >= cost:
                self.portfolio.debit_cash(cost, TAG_EXPIRY)
                self.portfolio.adjust_position(Stock(opt.symbol), 100 * qty)
            else:
                # Cannot fund exercise: cash-settle at intrinsic.
                self.portfolio.credit_cash(intrinsic(spot, opt.strike, "call") * 100 * qty, TAG_EXPIRY)
            self.portfolio.adjust_position(opt, -qty)
        else:
            # Short call ITM: assigned — deliver shares (buy at market if
            # uncovered, keeping any long call per the PMCC rule).
            self._deliver_short_call(opt, -qty, spot)

    def _expire_put(self, opt: Option, qty: int, spot: float) -> None:
        """Handle a put at expiry: long exercises, short is assigned."""
        if qty > 0:
            # Long put ITM: sell shares at strike if held, else cash-settle.
            held = self.portfolio.positions.get(Stock(opt.symbol), 0)
            deliverable = min(held, 100 * qty) if held > 0 else 0
            if deliverable > 0:
                self.portfolio.credit_cash(opt.strike * 100 * deliverable, TAG_EXPIRY)
                self.portfolio.adjust_position(Stock(opt.symbol), -deliverable)
            remainder = 100 * qty - deliverable
            if remainder > 0:
                self.portfolio.credit_cash(intrinsic(spot, opt.strike, "put") * remainder, TAG_EXPIRY)
            self.portfolio.adjust_position(opt, -qty)
        else:
            # Short put ITM: assigned — buy shares at strike.
            abs_qty = -qty
            self.portfolio.debit_cash(opt.strike * 100 * abs_qty, TAG_EXPIRY)
            self.portfolio.adjust_position(Stock(opt.symbol), 100 * abs_qty)
            self.portfolio.adjust_position(opt, -qty)

    # ------------------------------------------------------------------
    # Early assignment
    # ------------------------------------------------------------------
    def early_assignment(self, d: date_type) -> None:
        """Assign short calls early when a dividend exceeds time value.

        A short call is assigned before an ex-dividend date when the
        dividend per share exceeds the option's remaining time value —
        the rational holder exercises early. Delivery follows the PMCC
        rule: covered stock is delivered; otherwise shares are bought at
        market to deliver, and any long call is kept.
        """
        bar = self.market.bar(d)
        if bar is None or bar.dividend <= 0:
            return
        spot = self.market.spot(d)
        for instr, qty in list(self.portfolio.positions.items()):
            if not isinstance(instr, Option) or qty >= 0 or instr.right is not Right.CALL:
                continue
            if instr.expiry <= d:
                continue  # handled by expirations()
            mid = self.option_mid(instr, d)
            time_value = max(0.0, mid - intrinsic(spot, instr.strike, "call"))
            if bar.dividend > time_value:
                self._deliver_short_call(instr, -qty, spot, tag=TAG_ASSIGNMENT)

    def _deliver_short_call(self, opt: Option, abs_qty: int, spot: float, tag: str = TAG_EXPIRY) -> None:
        """Deliver shares for an assigned short call; keep any long call.

        Covered stock is delivered first. Any shortfall is bought at
        market to deliver (the PMCC assignment rule). The short call
        position is removed; a covering long call is never touched.

        Args:
            opt: The assigned short call.
            abs_qty: Contracts assigned (positive).
            spot: Current underlying price.
            tag: Ledger tag.
        """
        shares_needed = 100 * abs_qty
        held = self.portfolio.positions.get(Stock(opt.symbol), 0)
        from_stock = min(max(held, 0), shares_needed)
        if from_stock > 0:
            self.portfolio.adjust_position(Stock(opt.symbol), -from_stock)
        shortfall = shares_needed - from_stock
        if shortfall > 0:
            # Buy shares at market to deliver, then deliver at strike.
            self.portfolio.debit_cash(spot * shortfall, tag)
            self.portfolio.adjust_position(Stock(opt.symbol), shortfall)
            self.portfolio.adjust_position(Stock(opt.symbol), -shortfall)
        # Receive strike for all delivered shares.
        self.portfolio.credit_cash(opt.strike * 100 * abs_qty, tag)
        # Close the short position: -abs_qty + abs_qty = 0.
        self.portfolio.adjust_position(opt, abs_qty)