"""Base abstractions for trading signal strategies.

Defines the shared action vocabulary (:class:`Action`) and the
:class:`BaseStrategy` interface that every signal strategy implements.
Strategies split into two parts:

- **fit** — compute indicator state from a :class:`Technical` snapshot
  (e.g. regression line + std channel for regression bands).
- **predict** — map a price to an :class:`Action` using fitted state.

Position sizing / execution rules live in the backtester or agent layer,
not in strategies — strategies are pure signal generators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum

from src.technical.dataclass import Technical


class Action(IntEnum):
    """Trading action vocabulary, encoded as signed integers.

    The signed encoding lets signals from multiple strategies be
    combined numerically (e.g. averaged, thresholded at zero) and
    serializes cleanly to JSON/SQLite.

    ``SELL_ALL`` (-2) is a hard exit: the execution layer closes the
    entire position at market, bypassing any partial take-profit ladder
    (used for stop-loss breaches, where holding even half is wrong).
    """

    BUY = 1
    HOLD = 0
    SELL = -1
    SELL_ALL = -2


@dataclass
class Signal:
    """A single strategy signal at one point in time.

    Attributes:
        ticker: Stock ticker symbol.
        date: Date of the signal (YYYY-MM-DD).
        price: Close price at signal time.
        action: The recommended action.
        bands: Snapshot of fitted band levels at signal time
            (strategy-specific keys, e.g. ``{"line": ..., "sigma": ...}``).
    """

    ticker: str
    date: str
    price: float
    action: Action
    bands: dict[str, float] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Abstract base class for trading signal strategies.

    Concrete strategies implement :meth:`fit` to compute indicator state
    from a :class:`Technical` snapshot (stored on ``self``) and
    :meth:`predict` to map a price to an :class:`Action`.
    """

    @property
    @abstractmethod
    def strategy_id(self) -> str:
        """Unique identifier for this strategy (e.g. ``"regression_bands"``).

        Returns:
            Strategy identifier string.
        """

    @property
    def required_lookback_years(self) -> float | None:
        """Minimum calendar years of history needed before the first fit.

        Validation harnesses use this to size the warmup that precedes a
        test window's day 0, so the strategy can fit from day 0 onward.
        Subclasses with a windowed indicator should override to return
        their window length; ``None`` (default) means "no declared
        requirement" and callers should fall back to their own default.

        Returns:
            Required lookback in calendar years, or None if undeclared.
        """
        return None

    @abstractmethod
    def fit(self, technical: Technical) -> None:
        """Compute indicator state from technical data.

        Stores fitted state on the instance (e.g. regression line,
        sigma, band levels) for use by :meth:`predict`.

        Args:
            technical: Technical snapshot whose raw data the strategy
                fits against.

        Raises:
            ValueError: If there is insufficient data to fit.
        """

    @abstractmethod
    def predict(self, price: float) -> Action:
        """Map a price to a trading action using fitted state.

        Args:
            price: Current price to evaluate against fitted levels.

        Returns:
            The recommended :class:`Action`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """

    def bands_snapshot(self) -> dict[str, float]:
        """Return fitted band levels as a flat dict for logging/signals.

        Subclasses should override to expose their fitted levels.

        Returns:
            Dict of band-level name to value (empty by default).
        """
        return {}

    def band_level(self, sigma_multiple: float) -> float | None:
        """Return the price level N·σ above the fitted line, if known.

        Used by the backtest execution layer to place partial take-profit
        ladders without knowing the strategy's internal space (log vs
        price). Subclasses with a fitted line + σ should override.

        Args:
            sigma_multiple: Multiple of σ above the line (e.g. 1.5).

        Returns:
            Price level as float, or ``None`` if the strategy has no
            fitted line/σ (or has not been fitted yet).
        """
        return None