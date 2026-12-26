"""Order execution: fills at bid/ask, atomic multi-leg, buying-power rejects.

Rules:

- Buys fill at the ask, sells at the bid, plus commission and slippage.
- All legs of an order fill or none do.
- Orders that exceed buying power are rejected with a logged reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as date_type

from src.sandbox.core.types import Fill, Instrument, Order, Option, Quote, RejectedOrder
from src.sandbox.engine.portfolio import Portfolio, QuoteFn


@dataclass
class BrokerConfig:
    """Execution cost parameters.

    Attributes:
        option_commission_per_contract: Commission per option contract.
        stock_commission_per_order: Flat commission per stock order.
        slippage: Adverse price adjustment (fraction; 0.0005 = 5 bps).
    """

    option_commission_per_contract: float = 0.65
    stock_commission_per_order: float = 0.0
    slippage: float = 0.0


class Broker:
    """Executes orders against the portfolio.

    Attributes:
        portfolio: Mutable portfolio state.
        config: Cost parameters.
    """

    def __init__(self, portfolio: Portfolio, config: BrokerConfig | None = None) -> None:
        self.portfolio = portfolio
        self.config = config or BrokerConfig()

    # ------------------------------------------------------------------
    # Per-leg pricing
    # ------------------------------------------------------------------
    def leg_price(self, instrument: Instrument, quote: Quote, is_buy: bool) -> float:
        """Fill price for one leg: ask for buys, bid for sells, + slippage.

        Args:
            instrument: Traded instrument.
            quote: Current quote.
            is_buy: True when the leg buys.

        Returns:
            Per-share fill price.
        """
        base = quote.ask if is_buy else quote.bid
        if self.config.slippage:
            factor = 1.0 + self.config.slippage if is_buy else 1.0 - self.config.slippage
            return base * factor
        return base

    def commission(self, instrument: Instrument, abs_qty: int) -> float:
        """Commission for one leg.

        Args:
            instrument: Traded instrument.
            abs_qty: Absolute quantity.

        Returns:
            Commission in dollars.
        """
        if isinstance(instrument, Option):
            return self.config.option_commission_per_contract * abs_qty
        return self.config.stock_commission_per_order

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def fill(
        self, orders: list[Order], d: date_type, quote_fn: QuoteFn
    ) -> tuple[list[Fill], list[RejectedOrder]]:
        """Execute pending orders at today's prices, all-or-none per order.

        Args:
            orders: Orders decided at the previous close.
            d: Today's date (fills use today's quotes).
            quote_fn: Point-in-time quote lookup.

        Returns:
            ``(fills, rejected)`` — fills applied to the portfolio, and
            rejected orders with reasons.
        """
        fills: list[Fill] = []
        rejected: list[RejectedOrder] = []
        for order in orders:
            ok, new_fills, reason = self._try_fill(order, d, quote_fn)
            if ok:
                fills.extend(new_fills)
            else:
                rejected.append(RejectedOrder(date=d, order=order, reason=reason))
        return fills, rejected

    def _try_fill(
        self, order: Order, d: date_type, quote_fn: QuoteFn
    ) -> tuple[bool, list[Fill], str]:
        """Price, check buying power, and apply one order atomically.

        Returns:
            ``(ok, fills, reason)``.
        """
        # Price every leg first (all-or-none: no partial state on reject).
        leg_prices: list[float] = []
        for leg in order.legs:
            quote = quote_fn(leg.instrument)
            leg_prices.append(self.leg_price(leg.instrument, quote, leg.qty > 0))

        # Cash delta: credits positive, debits negative, minus commission.
        # A buy (qty > 0) pays out: -qty × price × multiplier.
        cash_delta = 0.0
        for leg, px in zip(order.legs, leg_prices):
            cash_delta -= leg.qty * px * leg.instrument.multiplier
            cash_delta -= self.commission(leg.instrument, abs(leg.qty))

        # Prospective positions and collateral after the trade.
        prospective = dict(self.portfolio.positions)
        for leg in order.legs:
            prospective[leg.instrument] = prospective.get(leg.instrument, 0) + leg.qty
            if prospective[leg.instrument] == 0:
                del prospective[leg.instrument]
        new_collateral = self.portfolio.collateral(prospective)

        post_cash = self.portfolio.cash + cash_delta
        if post_cash - new_collateral < 0:
            need = new_collateral - post_cash
            reason = (
                f"insufficient buying power: short ${need:,.2f} "
                f"(post-trade cash ${post_cash:,.2f} vs collateral ${new_collateral:,.2f})"
            )
            return False, [], reason

        # Apply fills.
        fills = [
            Fill(
                date=d,
                instrument=leg.instrument,
                qty=leg.qty,
                price=px,
                commission=self.commission(leg.instrument, abs(leg.qty)),
                tag=order.tag,
            )
            for leg, px in zip(order.legs, leg_prices)
        ]
        for fill in fills:
            self.portfolio.apply_fill(fill)
        return True, fills, ""