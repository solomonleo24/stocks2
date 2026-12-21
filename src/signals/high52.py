"""52-week-high proximity strategy — George & Hwang (proposal L2).

- **Entry:** price within ``buy_ratio`` of its 52-week closing high
  (default ≥ 0.95) — above/near the high, anchors are gone and the
  name is in price discovery.
- **Exit:** price falls ``exit_ratio`` below the high (default < 0.80)
  — the discovery phase failed.
- **Optional trend gate:** when ``trend_sma`` is set, BUY additionally
  requires price above that SMA — filters bear-market-rally re-entries
  (the 2008 AMD momentum-crash loop: near-high entry → -25% exit →
  re-entry on every bounce).

Exploits anchoring/mental accounting: the 52-week high is a reference
point, and crossing it flips investor psychology from "how far below
my anchor" to open-ended discovery. One of the most robust equity
anomalies; corroborates (rather than contradicts) the Turtle sensor.

Pairs uniquely with the ``drawdown_3m`` screener: the screen finds
quality names 25–50% off highs, and this signal fires when they
*reclaim* the high path — buying recoveries where regression bands buy
dislocations.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, simple_ma
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class High52ProximityStrategy(BaseStrategy):
    """52-week-high proximity momentum.

    Args:
        window: High lookback in bars (default 252 ≈ one year).
        buy_ratio: BUY when price ≥ buy_ratio × window high.
        exit_ratio: SELL when price < exit_ratio × window high.
    """

    def __init__(
        self,
        window: int = 252,
        buy_ratio: float = 0.95,
        exit_ratio: float = 0.80,
        trend_sma: int | None = None,
    ) -> None:
        self.window = int(window)
        self.buy_ratio = float(buy_ratio)
        self.exit_ratio = float(exit_ratio)
        self.trend_sma = int(trend_sma) if trend_sma is not None else None
        self._closes: np.ndarray | None = None

    @property
    def strategy_id(self) -> str:
        return "high52_proximity"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.window, self.trend_sma or 0)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.window, self.trend_sma or 0) + 2
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for 52w-high fit, have {len(closes)}"
            )
        self._closes = closes

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("High52ProximityStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        high = float(np.max(seq[-self.window:]))
        ratio = price / high

        if ratio < self.exit_ratio:
            return Action.SELL
        if ratio >= self.buy_ratio:
            if self.trend_sma is not None:
                sma = simple_ma(self._closes, price, self.trend_sma)
                if price < sma:
                    return Action.HOLD
            return Action.BUY
        return Action.HOLD