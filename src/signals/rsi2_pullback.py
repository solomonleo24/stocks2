"""RSI(2) pullback-in-uptrend strategy — Connors-style (proposal S1).

Short-horizon mean reversion inside a healthy trend:

- **Regime filter:** price above ``trend_sma`` (default 200-day SMA).
- **Entry:** RSI(2) ≤ ``buy_rsi`` (default 10) — extreme two-day
  oversold, typically forced/liquidity selling in an otherwise healthy
  uptrend.
- **Exit:** RSI(2) ≥ ``exit_rsi`` (default 65, the snapback complete),
  or (optionally) price reclaiming a short SMA, or trend break.

Exploits the 1–3 day dislocation caused by forced sellers (margin,
risk-parity de-grossing, rebalancing) in liquid large caps — the
strongest-documented short-horizon anomaly. The fast cousin of the
regression-bands sensor: same "buy dislocations in quality names"
thesis at a two-day horizon.

Close-only (RSI on closes) per the permutation-harness contract.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.signals.utils import closes_before, simple_ma, wilder_rsi
from src.technical.dataclass import Technical

_TRADING_DAYS_PER_YEAR = 252


class Rsi2PullbackStrategy(BaseStrategy):
    """RSI(2) oversold entry with trend filter and snapback exit.

    Args:
        rsi_period: RSI lookback (default 2, Connors-style).
        buy_rsi: Entry threshold — RSI at or below this fires BUY.
        exit_rsi: Exit threshold — RSI at or above this fires SELL.
        trend_sma: Trend-filter SMA length (bars); None disables.
        trend_exit: Force-exit (SELL) when price closes below the
            trend SMA (requires ``trend_sma``).
    """

    def __init__(
        self,
        rsi_period: int = 2,
        buy_rsi: float = 10.0,
        exit_rsi: float = 65.0,
        trend_sma: int | None = 200,
        trend_exit: bool = True,
    ) -> None:
        self.rsi_period = int(rsi_period)
        self.buy_rsi = float(buy_rsi)
        self.exit_rsi = float(exit_rsi)
        self.trend_sma = int(trend_sma) if trend_sma is not None else None
        self.trend_exit = bool(trend_exit)
        self._closes: np.ndarray | None = None

    @property
    def strategy_id(self) -> str:
        return "rsi2_pullback"

    @property
    def required_lookback_years(self) -> float | None:
        need = max(self.rsi_period + 3, self.trend_sma or 0)
        return (need + 5) / _TRADING_DAYS_PER_YEAR

    def fit(self, technical: Technical) -> None:
        raw = technical.raw
        closes = np.asarray(raw.close, dtype=float)
        need = max(self.rsi_period + 3, self.trend_sma or 0) + 1
        if len(closes) < need:
            raise ValueError(
                f"need {need} closes for RSI({self.rsi_period}) fit, "
                f"have {len(closes)}"
            )
        self._closes = closes

    def predict(self, price: float) -> Action:
        if self._closes is None:
            raise RuntimeError("Rsi2PullbackStrategy.fit() not called")

        seq = np.append(closes_before(self._closes, price), price)
        rsi = wilder_rsi(seq, self.rsi_period)

        if self.trend_exit and self.trend_sma is not None:
            if price < simple_ma(self._closes, price, self.trend_sma):
                return Action.SELL

        trend_ok = True
        if self.trend_sma is not None:
            trend_ok = price >= simple_ma(self._closes, price, self.trend_sma)

        if rsi <= self.buy_rsi and trend_ok:
            return Action.BUY

        if rsi >= self.exit_rsi:
            return Action.SELL

        return Action.HOLD