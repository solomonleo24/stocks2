"""Daily market context for the drift strategy.

A :class:`DayContext` is an immutable snapshot of one trading bar plus
every derived indicator the tree evaluates: EMA30/EMA200, IBS, the
regime z-score (production :class:`~src.strategy.etf_regime.regime.RegimeEngine`,
refit daily — no look-ahead), the 20d realized-vol IV proxy, and the
-2.0σ regression band used for CSP strike anchoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as date_type

import numpy as np

from src.strategy.etf_regime.regime import RegimeEngine

TRADING_DAYS_PER_YEAR = 252
RV_WINDOW = 20


@dataclass(frozen=True)
class Bar:
    """One daily OHLCV row (from ``technical_data``).

    Attributes:
        date: Bar date.
        open: Opening price.
        high: High price.
        low: Low price.
        close: Closing price.
        volume: Share volume.
    """

    date: date_type
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass(frozen=True)
class DayContext:
    """Immutable indicator snapshot for one evaluation day.

    Attributes:
        ticker: Underlying ticker.
        date: Signal date (the bar's date).
        bar: The signal bar itself.
        ema30: EMA(30) of close through ``date``.
        ema200: EMA(200) of close through ``date``.
        ibs: Intraday Strength, ``(close - low) / (high - low)``.
        iv: 20d rolling realized vol, annualized (BS IV proxy).
        z: Regime z-score in residual-sigma units at ``date``.
        band_m2: Price-space -2.0σ regression band at ``date``
            (CSP strike anchor).
    """

    ticker: str
    date: date_type
    bar: Bar
    ema30: float
    ema200: float
    ibs: float
    iv: float
    z: float
    band_m2: float

    @property
    def is_bear(self) -> bool:
        """Bear gate (Decision #1): ``EMA30 < EMA200`` OR ``z <= -1.5``."""
        return self.ema30 < self.ema200 or self.z <= -1.5

    @property
    def is_dip(self) -> bool:
        """Dip day: close below EMA200."""
        return self.bar.close < self.ema200


def _ema_last(values: np.ndarray, span: int) -> float:
    """EMA value at the final observation (recursive, seeded with first value).

    Args:
        values: Close series (ascending).
        span: EMA span.

    Returns:
        The EMA at the last element.
    """
    alpha = 2.0 / (span + 1.0)
    out = float(values[0])
    for v in values[1:]:
        out = alpha * float(v) + (1.0 - alpha) * out
    return out


def _ibs(bar: Bar) -> float:
    """Intraday strength ``(C-L)/(H-L)``, 0.5 on a zero-range bar."""
    rng = bar.high - bar.low
    if rng <= 0:
        return 0.5
    return (bar.close - bar.low) / rng


def _rv20(bars: list[Bar]) -> float:
    """20d rolling realized volatility, annualized.

    Falls back to 0.30 when fewer than RV_WINDOW+1 closes are available.
    """
    closes = np.array([b.close for b in bars], dtype=float)
    if len(closes) < RV_WINDOW + 1:
        return 0.30
    log_ret = np.diff(np.log(closes[-(RV_WINDOW + 1) :]))
    return float(np.std(log_ret, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def build_context(
    ticker: str, bars: list[Bar], idx: int
) -> DayContext:
    """Build the context for ``bars[idx]`` from history ``bars[:idx+1]``.

    The regime engine is refit on the window ending at ``idx`` — the same
    no-look-ahead discipline as the production planner.

    Args:
        ticker: Underlying ticker.
        bars: Full ascending bar list.
        idx: Index of the signal bar within ``bars``.

    Returns:
        A frozen :class:`DayContext`.

    Raises:
        ValueError: If fewer than ``RegimeEngine.MIN_OBSERVATIONS`` bars
            are available through ``idx``.
    """
    window = bars[: idx + 1]
    closes = np.array([b.close for b in window], dtype=float)
    dates = [b.date.isoformat() for b in window]

    engine = RegimeEngine()
    engine.fit(np.array(dates), closes)

    return DayContext(
        ticker=ticker,
        date=window[-1].date,
        bar=window[-1],
        ema30=_ema_last(closes, 30),
        ema200=_ema_last(closes, 200),
        ibs=_ibs(window[-1]),
        iv=_rv20(window),
        z=float(engine.z(closes[-1])),
        band_m2=float(engine.band_level(-2.0)),
    )