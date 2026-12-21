"""Combination: Turtle breakout gated by log-regression trend slope.

The thesis merger of proposal L1 with the house sensor's trend gate
(``log_regression_bands``): take Donchian breakouts **only when the
long-run log-price regression is rising**. The slope gate is the same
"no falling knives" discipline that made v2 of the bands strategy work,
applied to breakout entries — breakouts in structurally declining
names are usually bear-market rallies.

- **Entry:** price > ``entry_window``-day closing high AND the OLS
  slope of log(closes) over ``slope_lookback`` bars ≥ ``min_slope``.
- **Exit:** price < ``exit_window``-day closing low, or the fitted
  slope turns negative below ``min_slope`` (regime change).
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class TurtleTrendGateStrategy(BaseStrategy):
    """Donchian breakout with a long-run log-regression slope gate.

    Args:
        entry_window: Donchian high lookback for entries (bars).
        exit_window: Donchian low lookback for exits (bars).
        slope_lookback: Bars of log-price history for the OLS slope.
        min_slope: Minimum daily log growth required for entries.
        slope_exit: Also SELL while holding when the slope drops below
            ``min_slope`` (regime-change exit).
    """

    def __init__(
        self,
        entry_window: int = 20,
        exit_window: int = 10,
        slope_lookback: int = 252,
        min_slope: float = 0.0,
        slope_exit: bool = True,
    ) -> None:
        self.entry_window = int(entry_window)
        self.exit_window = int(exit_window)
        self.slope_lookback = int(slope_lookback)
        self.min_slope = float(min_slope)
        self.slope_exit = bool(slope_exit)
        self._closes: np.ndarray | None = None
        self._slope: float = 0.0

    @property
    def strategy_id(self) -> str:
        return "turtle_trend_gate"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.entry_window, self.exit_window, self.slope_lookback)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.entry_window, self.exit_window, self.slope_lookback) + 1
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for turtle-trend-gate fit, "
                f"have {len(closes)}"
            )
        self._closes = closes

        # OLS slope of log(closes) over the lookback window (daily log
        # growth). Computed on the full fitted window; predict() uses it
        # as the fitted trend state.
        seq = closes[-self.slope_lookback:]
        x = np.arange(len(seq), dtype=float)
        y = np.log(seq)
        x_mean = x.mean()
        y_mean = y.mean()
        denom = float(np.sum((x - x_mean) ** 2))
        self._slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("TurtleTrendGateStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        entry_hi = float(np.max(seq[-self.entry_window:]))
        exit_lo = float(np.min(seq[-self.exit_window:]))

        if price > entry_hi and self._slope >= self.min_slope:
            return Action.BUY

        if price < exit_lo:
            return Action.SELL

        if self.slope_exit and self._slope < self.min_slope:
            return Action.SELL

        return Action.HOLD