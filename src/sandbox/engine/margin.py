"""Margin / buying-power surveillance.

The broker rejects over-buying-power orders at fill time; the margin
checker runs after every mark to track peak collateral and flag margin
stress (equity below collateral) for the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type

from src.sandbox.engine.portfolio import Portfolio, QuoteFn


@dataclass
class MarginEvent:
    """One margin observation.

    Attributes:
        date: Observation date.
        equity: Marked equity.
        collateral: Locked collateral.
        buying_power: Cash minus collateral.
        breached: True when equity < collateral (margin stress).
    """

    date: date_type
    equity: float
    collateral: float
    buying_power: float
    breached: bool


@dataclass
class MarginChecker:
    """Tracks collateral usage and breaches across the run.

    Attributes:
        portfolio: Portfolio to monitor.
        events: Per-date observations.
    """

    portfolio: Portfolio
    events: list[MarginEvent] = field(default_factory=list)

    def check(self, d: date_type, quote_fn: QuoteFn) -> None:
        """Record one margin observation.

        Args:
            d: Current date.
            quote_fn: Point-in-time quote lookup.
        """
        equity = self.portfolio.equity(quote_fn)
        collateral = self.portfolio.collateral()
        self.portfolio.peak_collateral = max(self.portfolio.peak_collateral, collateral)
        self.events.append(
            MarginEvent(
                date=d,
                equity=equity,
                collateral=collateral,
                buying_power=self.portfolio.buying_power(),
                breached=equity < collateral,
            )
        )

    @property
    def breaches(self) -> list[MarginEvent]:
        """All breach observations."""
        return [e for e in self.events if e.breached]