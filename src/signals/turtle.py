"""Turtle breakout strategy — long-only variant (proposal L1).

Classic Turtle (Richard Dennis) Systems 1/2 with the short leg removed:

- **Entry:** close breaks above the ``entry_window``-day Donchian high
  (computed on closes strictly *before* the evaluated bar — no
  lookahead at either evaluation point).
- **Exit:** close breaks below the ``exit_window``-day Donchian low.
- **Optional trend filter:** when ``trend_sma`` is set, BUY also
  requires price above that simple moving average, and (with
  ``trend_exit=True``) a close below it force-exits the position.

Exploits time-series momentum: under-reaction to new information,
anchoring on prior prices, and herd acceleration of established trends.
Low win rate, fat right tail — the P&L comes from a few long runners.

Close-only: Donchian channels on closes (not highs/lows) so the signal
survives the permutation harness, which fabricates High/Low with noise.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, simple_ma
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class TurtleLongOnlyStrategy(BaseStrategy):
    """Long-only Donchian breakout with optional trend filter.

    Args:
        entry_window: Donchian high lookback for entries (bars).
        exit_window: Donchian low lookback for exits (bars).
        trend_sma: Optional SMA length for the trend filter (bars);
            None disables it (pure classic Turtle).
        trend_exit: With ``trend_sma`` set, force-exit (SELL) when the
            evaluated price closes below the SMA.
    """

    def __init__(
        self,
        entry_window: int = 20,
        exit_window: int = 10,
        trend_sma: int | None = None,
        trend_exit: bool = False,
    ) -> None:
        self.entry_window = int(entry_window)
        self.exit_window = int(exit_window)
        self.trend_sma = int(trend_sma) if trend_sma is not None else None
        self.trend_exit = bool(trend_exit)
        self._closes: np.ndarray | None = None

    @property
    def strategy_id(self) -> str:
        return "turtle_long_only"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.entry_window, self.exit_window, self.trend_sma or 0)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.entry_window, self.exit_window, self.trend_sma or 0) + 1
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for turtle fit, have {len(closes)}"
            )
        self._closes = closes

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("TurtleLongOnlyStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        entry_hi = float(np.max(seq[-self.entry_window:]))
        exit_lo = float(np.min(seq[-self.exit_window:]))

        if price > entry_hi:
            if self.trend_sma is not None:
                sma = simple_ma(self._closes, price, self.trend_sma)
                if price < sma:
                    return Action.HOLD
            return Action.BUY

        if price < exit_lo:
            return Action.SELL

        if (
            self.trend_exit
            and self.trend_sma is not None
            and price < simple_ma(self._closes, price, self.trend_sma)
        ):
            return Action.SELL

        return Action.HOLD