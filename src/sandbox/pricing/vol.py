"""Swappable volatility models for synthetic option pricing.

A :class:`VolModel` maps (spot, strike, expiry, as-of date, market) to a
sigma. Models compose: a base model (realized vol or VIX) optionally
wrapped in a skew function of moneyness.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date as date_type
from typing import TYPE_CHECKING

from src.sandbox.core.calendar import dte
from src.sandbox.core.types import Option

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.sandbox.data.market import MarketData


class VolModel(ABC):
    """Interface: one sigma per (instrument, date, market) query."""

    @abstractmethod
    def sigma(self, option: Option, as_of: date_type, market: "MarketData") -> float:
        """Return annualized sigma for pricing ``option`` on ``as_of``.

        Args:
            option: The option being priced.
            as_of: Pricing date.
            market: Point-in-time market data for the underlying.

        Returns:
            Annualized volatility as a decimal (> 0).
        """


class RealizedVolModel(VolModel):
    """Flat sigma = trailing realized vol × configurable premium.

    The default model: 30-day realized volatility scaled by ``premium``
    to approximate the variance risk premium. Term structure is flat.

    Attributes:
        window: Bars in the realized-vol window (default 30).
        premium: Multiplier on realized vol (default 1.15).
        floor: Minimum sigma returned (default 0.05).
    """

    def __init__(self, window: int = 30, premium: float = 1.15, floor: float = 0.05) -> None:
        self.window = window
        self.premium = premium
        self.floor = floor

    def sigma(self, option: Option, as_of: date_type, market: "MarketData") -> float:
        """Realized vol × premium, floored."""
        rv = market.realized_vol(as_of, window=self.window)
        return max(rv * self.premium, self.floor)


class VixModel(VolModel):
    """ATM vol proxy = ``^VIX / 100`` (better for SPY than realized vol).

    Attributes:
        premium: Multiplier on VIX/100 (default 1.0).
        floor: Minimum sigma (default 0.05).
        fallback: Model used when VIX is unavailable.
    """

    def __init__(self, premium: float = 1.0, floor: float = 0.05, fallback: VolModel | None = None) -> None:
        self.premium = premium
        self.floor = floor
        self.fallback = fallback or RealizedVolModel()

    def sigma(self, option: Option, as_of: date_type, market: "MarketData") -> float:
        """VIX/100 × premium, or the fallback model when VIX is missing."""
        vix = market.vix(as_of)
        if vix is None:
            return self.fallback.sigma(option, as_of, market)
        return max(vix / 100.0 * self.premium, self.floor)


class SkewModel(VolModel):
    """Wrap a base model with a linear skew in log-moneyness.

    ``sigma(K) = base_sigma + skew_slope * ln(K / S)`` — puts (K > S)
    price richer than calls, approximating the equity skew. A stub for
    the future real-skew work; default slope is zero (flat).

    Attributes:
        base: The underlying (unskewed) model.
        skew_slope: Slope per unit of log-moneyness (default 0.0).
    """

    def __init__(self, base: VolModel, skew_slope: float = 0.0) -> None:
        self.base = base
        self.skew_slope = skew_slope

    def sigma(self, option: Option, as_of: date_type, market: "MarketData") -> float:
        """Base sigma adjusted by the moneyness skew."""
        base_sigma = self.base.sigma(option, as_of, market)
        if self.skew_slope == 0.0:
            return base_sigma
        spot = market.spot(as_of)
        moneyness = (option.strike / spot) ** 0.5  # dampened log-moneyness
        return max(base_sigma * (1.0 + self.skew_slope * (moneyness - 1.0)), 0.01)


def default_vol_model(symbol: str) -> VolModel:
    """Pick the sensible default model for a symbol.

    Args:
        symbol: Underlying ticker.

    Returns:
        ``VixModel`` for SPY/QQQ, ``RealizedVolModel`` otherwise.
    """
    if symbol.upper() in ("SPY", "QQQ"):
        return VixModel()
    return RealizedVolModel()