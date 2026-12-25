"""Turtle breakout gated by the EMA50 > EMA200 bull-trend gate.

Backtest-lane companion to the advisory regime machine
(:mod:`src.strategy.turtle.planner`): the EMA gate is close-based and
therefore permutation-harness-safe, so this strategy runs through the
standard engine and the step1–step4 validation flow. The ADX chop /
trend regime is **not** backtestable here — the engine populates only
``raw.close`` and the permutation harness fabricates High/Low with
noise — so it lives in the advisory CLI only (documented gap in
``.agents/skills/osc-breakout/SKILL.md``).

- **Entry:** close breaks above the ``entry_window``-day closing high
  AND ``ema_fast`` > ``ema_slow`` (bull-trend gate).
- **Exit:** close breaks below the ``exit_window``-day closing low.

Long-only, whole shares, close-based channels (no lookahead — the
channel uses closes strictly before the evaluated bar).
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, ema_series
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252
_EXTRA_WARMUP_BARS = 80  # EMA convergence buffer beyond the slow span


class TurtleEmaGateStrategy(BaseStrategy):
    """Donchian breakout gated by EMA(fast) > EMA(slow).

    Args:
        entry_window: Donchian high lookback for entries (bars).
        exit_window: Donchian low lookback for exits (bars).
        ema_fast: Fast EMA span for the bull-trend gate (default 50).
        ema_slow: Slow EMA span for the bull-trend gate (default 200).
    """

    def __init__(
        self,
        entry_window: int = 20,
        exit_window: int = 10,
        ema_fast: int = 50,
        ema_slow: int = 200,
    ) -> None:
        self.entry_window = int(entry_window)
        self.exit_window = int(exit_window)
        self.ema_fast = int(ema_fast)
        self.ema_slow = int(ema_slow)
        self._closes: np.ndarray | None = None
        self._ema_fast_value: float = float("nan")
        self._ema_slow_value: float = float("nan")

    @property
    def strategy_id(self) -> str:
        return "turtle_ema_gate"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.entry_window, self.exit_window, self.ema_slow)
        return (need + _EXTRA_WARMUP_BARS) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.entry_window, self.exit_window, self.ema_slow) + 1
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for turtle-ema-gate fit, "
                f"have {len(closes)}"
            )
        self._closes = closes
        # EMA state as of the fitted window's last bar (house pattern:
        # fit computes state on the full fitted window; the engine
        # refits only at bar closes).
        self._ema_fast_value = float(ema_series(closes, self.ema_fast)[-1])
        self._ema_slow_value = float(ema_series(closes, self.ema_slow)[-1])

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("TurtleEmaGateStrategy.fit() not called")

        seq = closes_before(self._closes, price)
        entry_hi = float(np.max(seq[-self.entry_window:]))
        exit_lo = float(np.min(seq[-self.exit_window:]))

        if price > entry_hi and self._ema_fast_value > self._ema_slow_value:
            return Action.BUY
        if price < exit_lo:
            return Action.SELL
        return Action.HOLD