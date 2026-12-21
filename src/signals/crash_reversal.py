"""Close-based capitulation reversal strategy (proposal S2, adapted).

The volume/range capitulation trigger from the proposal is not
backtestable (the engine populates only closes, and permutation paths
fabricate High/Low with noise). The close-only adaptation keeps the
thesis: **maximum-pessimism flushes in quality names mark short-term
bottoms, and the buyer of last resort gets paid on the relief bounce.**

- **Trigger:** one-day return ≤ ``-crash_sigma`` × rolling daily sigma
  (default 3σ over 60 days) — a statistical capitulation event.
- **Regime filter:** price above ``trend_sma`` (default 200-day SMA) —
  only flush *inside* long-term uptrends (falling knives excluded;
  the live desk adds the DISTRESS fundamental gate on top).
- **Exit:** price reclaims ``reclaim_sma`` (default 20-day SMA — the
  relief-bounce target), or trend break with ``trend_exit``.

Complements RSI(2): that catches mild oversold, this catches blowoffs.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, rolling_daily_sigma, simple_ma
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class CrashReversalStrategy(BaseStrategy):
    """Multi-sigma down-day reversal inside an uptrend.

    Args:
        crash_sigma: Entry when the day's return ≤ -crash_sigma × daily
            sigma.
        vol_window: Bars of daily returns used for the sigma estimate.
        trend_sma: Trend-filter SMA length (bars); None disables the
            regime filter (not recommended).
        reclaim_sma: Exit SMA — SELL when price reclaims this level
            after the flush (the relief bounce).
        trend_exit: Force-exit (SELL) when price closes below the trend
            SMA.
    """

    def __init__(
        self,
        crash_sigma: float = 3.0,
        vol_window: int = 60,
        trend_sma: int | None = 200,
        reclaim_sma: int = 20,
        trend_exit: bool = True,
    ) -> None:
        self.crash_sigma = float(crash_sigma)
        self.vol_window = int(vol_window)
        self.trend_sma = int(trend_sma) if trend_sma is not None else None
        self.reclaim_sma = int(reclaim_sma)
        self.trend_exit = bool(trend_exit)
        self._closes: np.ndarray | None = None

    @property
    def strategy_id(self) -> str:
        return "crash_reversal"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.vol_window, self.trend_sma or 0, self.reclaim_sma)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.vol_window, self.trend_sma or 0, self.reclaim_sma) + 2
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for crash-reversal fit, "
                f"have {len(closes)}"
            )
        self._closes = closes

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("CrashReversalStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        if len(seq) < 2:
            return Action.HOLD

        if self.trend_exit and self.trend_sma is not None:
            if price < simple_ma(self._closes, price, self.trend_sma):
                return Action.SELL

        trend_ok = True
        if self.trend_sma is not None:
            trend_ok = price >= simple_ma(self._closes, price, self.trend_sma)

        sigma = rolling_daily_sigma(seq, self.vol_window)
        day_ret = price / seq[-1] - 1.0

        if trend_ok and sigma > 0 and day_ret <= -self.crash_sigma * sigma:
            return Action.BUY

        if price >= simple_ma(self._closes, price, self.reclaim_sma):
            return Action.SELL

        return Action.HOLD