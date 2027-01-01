"""Feature calculation for the regime classifier.

Pure functions over a daily-bar frame — no I/O, fully pytest-able on
synthetic series (mirrors ``src/technical/calculations.py`` conventions).

Vectorised internally (``rolling``/``shift`` are strictly backward-looking,
so every row is point-in-time exact): :meth:`FeatureCalculator.compute_series`
labels whole frames in one pass; :meth:`~FeatureCalculator.compute` is the
single-bar convenience view used by the CLI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel


class RegimeFeatures(BaseModel):
    """Computed inputs consumed by :class:`RegimeClassifier`.

    Attributes:
        close: Closing price of the bar.
        sma_200: Simple moving average of closes over ``sma_period`` bars.
        trend_3m: Fractional gain over the last ``trend_window`` bars
            ``(close_t / close_{t-window} - 1)``; negative when falling.
        off_high_1m: Deviation below the ~1-month high as a negative
            fraction ``(close / high_1m - 1)``; 0 at or near the high.
        drawdown: Deviation below the peak of the SMA window (negative
            fraction); drives the bear rule's deep-drawdown clause.
        as_of: Date of this bar.
        bars_used: Number of trailing bars available to this row
            (the full frame length for series rows).
    """

    close: float
    sma_200: float
    trend_3m: float
    off_high_1m: float
    drawdown: float
    as_of: object
    bars_used: int


def _closes(bars: pd.DataFrame) -> pd.Series:
    """Extract closes as a Series indexed by date."""
    cols = {str(c).lower(): c for c in bars.columns}
    if "close" not in cols:
        raise ValueError(f"bars frame has no Close column (got {list(bars.columns)})")
    series = bars[cols["close"]].astype(float).copy()
    series.index = pd.to_datetime(series.index)
    return series.sort_index()


class FeatureCalculator:
    """Compute regime features from a daily-bar frame.

    The frame must have a DatetimeIndex and a ``Close`` column
    (case-insensitive), matching ``src.sandbox.data.cache.load_or_download``
    output. All windows come from a :class:`RegimeConfig`.
    """

    def __init__(self, config=None) -> None:
        """Bind the threshold/window configuration.

        Args:
            config: Optional :class:`RegimeConfig`; defaults when omitted.
        """
        if config is None:
            from src.sandbox.regime.config import RegimeConfig

            config = RegimeConfig()
        self.config = config

    def compute_series(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Label every bar of ``bars`` with point-in-time feature values.

        Windows are clipped to what each row actually has available
        (rolling/shift produce NaN before enough history exists); rows
        shorter than ``config.min_bars`` stay NaN and classifiers should
        skip them rather than guess.

        Args:
            bars: Daily OHLCV frame with a Close column.

        Returns:
            Frame indexed like ``bars`` with columns
            ``close, sma_200, trend_3m, off_high_1m, drawdown``.
        """
        cfg = self.config
        closes = _closes(bars)

        # Trend window clipped so shift never reaches before the SMA floor.
        trend_lag = min(cfg.trend_window, max(cfg.sma_period - 1, 1))
        one_month = min(21, trend_lag)

        out = pd.DataFrame(index=closes.index)
        out["close"] = closes
        out["sma_200"] = closes.rolling(cfg.sma_period).mean()
        base = closes.shift(trend_lag)
        out["trend_3m"] = np.where(base > 0, closes / base - 1.0, np.nan)
        high_1m = closes.rolling(one_month).max()
        out["off_high_1m"] = np.where(high_1m > 0, closes / high_1m - 1.0, np.nan)
        peak = closes.rolling(cfg.sma_period).max()
        out["drawdown"] = np.where(peak > 0, closes / peak - 1.0, np.nan)
        return out

    def compute(self, bars: pd.DataFrame) -> RegimeFeatures:
        """Compute features for the latest bar of ``bars``.

        Args:
            bars: Daily OHLCV frame; at least ``config.min_bars`` rows are
                required (extra history is fine — only windows are used).

        Returns:
            Features describing the latest bar.

        Raises:
            ValueError: When fewer than ``min_bars`` bars are supplied or
                the frame lacks a Close column.
        """
        cfg = self.config
        n = len(bars)
        if n < cfg.min_bars:
            raise ValueError(f"need >= {cfg.min_bars} bars for regime classification, got {n}")

        series = self.compute_series(bars)
        row = series.iloc[-1]
        as_of = pd.Timestamp(series.index[-1]).date()
        return RegimeFeatures(
            close=float(row["close"]),
            sma_200=float(row["sma_200"]),
            trend_3m=float(row["trend_3m"]),
            off_high_1m=float(row["off_high_1m"]),
            drawdown=float(row["drawdown"]),
            as_of=as_of,
            bars_used=n,
        )


def compute_features(bars: pd.DataFrame, config=None) -> RegimeFeatures:
    """Convenience wrapper around :class:`FeatureCalculator`."""
    return FeatureCalculator(config).compute(bars)