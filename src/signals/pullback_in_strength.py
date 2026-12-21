"""Combination: RSI(2) pullback gated by 52-week-high proximity.

The thesis merger of proposals S1 and L2: buy two-day panics
**only in names near their highs** — "buy panic in winners". The
52-week-high gate filters out the RSI(2) strategy's worst regime
(oversold names in structural decline that keep falling), at the cost
of firing less often. If the combination beats both parents on
profit factor across the universe, the gate is earning its keep.

- **Entry:** RSI(2) ≤ ``buy_rsi`` AND price ≥ ``min_ratio`` × 52-week
  closing high (default 0.85 — near, not necessarily at, the high).
- **Exit:** RSI(2) ≥ ``exit_rsi`` (snapback complete) or price falls
  below ``exit_ratio`` × high (the winner has broken down).
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, wilder_rsi
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class PullbackInStrengthStrategy(BaseStrategy):
    """RSI(2) oversold entry restricted to near-52w-high names.

    Args:
        rsi_period: RSI lookback (default 2).
        buy_rsi: Entry RSI threshold.
        exit_rsi: Snapback-exit RSI threshold.
        high_window: 52-week-high lookback in bars.
        min_ratio: Entry gate — price ≥ min_ratio × window high.
        exit_ratio: Breakdown exit — price < exit_ratio × window high.
    """

    def __init__(
        self,
        rsi_period: int = 2,
        buy_rsi: float = 10.0,
        exit_rsi: float = 65.0,
        high_window: int = 252,
        min_ratio: float = 0.85,
        exit_ratio: float = 0.70,
    ) -> None:
        self.rsi_period = int(rsi_period)
        self.buy_rsi = float(buy_rsi)
        self.exit_rsi = float(exit_rsi)
        self.high_window = int(high_window)
        self.min_ratio = float(min_ratio)
        self.exit_ratio = float(exit_ratio)
        self._closes: np.ndarray | None = None

    @property
    def strategy_id(self) -> str:
        return "pullback_in_strength"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.rsi_period + 3, self.high_window)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.rsi_period + 3, self.high_window) + 2
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for pullback-in-strength fit, "
                f"have {len(closes)}"
            )
        self._closes = closes

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("PullbackInStrengthStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        high = float(np.max(seq[-self.high_window:]))
        ratio = price / high

        if ratio < self.exit_ratio:
            return Action.SELL

        rsi = wilder_rsi(np.append(seq, price), self.rsi_period)

        if rsi <= self.buy_rsi and ratio >= self.min_ratio:
            return Action.BUY

        if rsi >= self.exit_rsi:
            return Action.SELL

        return Action.HOLD