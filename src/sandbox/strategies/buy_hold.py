"""Buy-and-hold reference strategy.

Buys the underlying with (almost) all cash on the first bar and holds.
Used for the buy-and-hold comparison in metrics and as the acceptance
test for the stock-only harness.
"""

from __future__ import annotations

from typing import Any

from src.sandbox.core.types import Leg, Order, Stock
from src.sandbox.strategies.base import Strategy


class BuyHoldStrategy(Strategy):
    """Buy the underlying once, hold to the end.

    Params:
        fraction: Fraction of buying power to deploy (default 0.99 —
            leaves room for the commission).
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.fraction: float = self.params.get("fraction", 0.99)
        self._bought = False

    def on_bar(self, ctx: Any) -> list[Order]:
        """Emit the single buy order on the first bar."""
        if self._bought:
            return []
        stock = Stock(ctx.symbol)
        price = ctx.quote(stock).mid
        if price <= 0:
            return []
        shares = int(ctx.portfolio.buying_power * self.fraction / price)
        if shares <= 0:
            return []
        self._bought = True
        return [Order(legs=(Leg(stock, shares),), tag="buyhold")]