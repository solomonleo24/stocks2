"""Point-in-time market data access.

:class:`MarketData` wraps cached bars plus the risk-free and VIX series
and enforces the two data-layer invariants the rest of the sandbox
relies on:

- ``history(date)`` never returns rows after ``date`` (no lookahead).
- At least one year of warmup bars is loaded before the run start date
  so volatility estimates and indicators are valid on day one.

Uses split-adjusted ``Close`` (not ``Adj Close``); dividends are kept
separately so the engine can credit them as cash without double-counting.
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import timedelta
from pathlib import Path

import pandas as pd

from src.sandbox.core.calendar import on_or_before, trading_days
from src.sandbox.core.types import Bar
from src.sandbox.data import cache as cache_mod
from src.sandbox.data import yahoo

# Default bars loaded before the run start for vol/indicator warmup.
# Long-window indicators (e.g. 5y log-regression regimes) raise this.
WARMUP_YEARS = 1


class MarketData:
    """Read-only, point-in-time view of one ticker's data.

    Attributes:
        symbol: Underlying ticker.
        start: First date of the trading window (after warmup).
        end: Last date of the trading window.
    """

    def __init__(
        self,
        symbol: str,
        ohlcv: pd.DataFrame,
        risk_free: pd.Series,
        vix: pd.Series | None,
        start: date_type,
        end: date_type,
    ) -> None:
        self.symbol = symbol
        self.start = start
        self.end = end
        self._ohlcv = ohlcv.sort_index()
        self._risk_free = risk_free.sort_index()
        self._vix = vix.sort_index() if vix is not None else None
        self._dates = trading_days(self._ohlcv.index)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def load(
        cls,
        symbol: str,
        start: date_type,
        end: date_type,
        cache_dir: Path = cache_mod.DEFAULT_CACHE_DIR,
        warmup_years: int = WARMUP_YEARS,
    ) -> "MarketData":
        """Load (or download+cache) data for a trading window.

        Pads the download window ``warmup_years`` earlier so long-window
        indicators (e.g. 5y log-regression regimes) have full history
        on day one.

        Args:
            symbol: Equity ticker.
            start: First trading date of the run.
            end: Last trading date of the run.
            cache_dir: Parquet cache directory.
            warmup_years: Years of bars to load before ``start``.

        Returns:
            A ready :class:`MarketData`.
        """
        warm_start = start - timedelta(days=365 * warmup_years)
        ohlcv = cache_mod.load_or_download(cache_dir, symbol, warm_start, end)
        risk_free = cache_mod.load_series_cached(
            cache_dir, "^IRX", warm_start, end, yahoo.download_risk_free
        )
        vix = cache_mod.load_series_cached(cache_dir, "^VIX", warm_start, end, yahoo.download_vix)
        return cls(symbol, ohlcv, risk_free, vix, start, end)

    # ------------------------------------------------------------------
    # Calendar / bars
    # ------------------------------------------------------------------
    @property
    def dates(self) -> list[date_type]:
        """All bar dates including warmup."""
        return list(self._dates)

    @property
    def trading_days(self) -> list[date_type]:
        """Bar dates inside the trading window ``[start, end]``."""
        return [d for d in self._dates if self.start <= d <= self.end]

    def bar(self, d: date_type) -> Bar | None:
        """The bar for ``d``, or None when ``d`` is not a trading day."""
        if d not in self._ohlcv.index:
            return None
        row = self._ohlcv.loc[d]
        return Bar(
            date=d,
            open=float(row["Open"]),
            high=float(row["High"]),
            low=float(row["Low"]),
            close=float(row["Close"]),
            volume=float(row["Volume"]),
            dividend=float(row.get("Dividends", 0.0) or 0.0),
        )

    def history(self, d: date_type, lookback: int | None = None) -> pd.DataFrame:
        """Bars up to and including ``d`` — never any row after ``d``.

        Args:
            d: Cutoff date (inclusive).
            lookback: Optional max number of bars to return.

        Returns:
            DataFrame of OHLCV rows with a DatetimeIndex-free date index.
        """
        frame = self._ohlcv.loc[:d]
        if lookback is not None:
            frame = frame.tail(lookback)
        return frame

    def spot(self, d: date_type) -> float:
        """Split-adjusted close on ``d`` (or the last close <= ``d``)."""
        prior = on_or_before(self._dates, d)
        if prior is None:
            raise ValueError(f"no data on or before {d}")
        return float(self._ohlcv.loc[prior, "Close"])

    def dividends_between(self, start: date_type, end: date_type) -> list[tuple[date_type, float]]:
        """Ex-dates and amounts in ``(start, end]`` (for cash credits)."""
        frame = self._ohlcv.loc[start:end]
        out = []
        for d, row in frame.iterrows():
            div = float(row.get("Dividends", 0.0) or 0.0)
            if div > 0:
                out.append((d, div))
        return out

    def trailing_dividend_yield(self, d: date_type, window_days: int = 365) -> float:
        """Trailing-12-month dividends per share divided by spot.

        Uses dividends only (never Adj Close), converted to a continuous
        yield approximation ``sum(div) / spot / window_years``.

        Args:
            d: As-of date.
            window_days: Trailing window (default one year).

        Returns:
            Continuous dividend yield as a decimal.
        """
        start = d - timedelta(days=window_days)
        total = sum(amt for ex, amt in self.dividends_between(start, d))
        return total / self.spot(d) / (window_days / 365.0)

    # ------------------------------------------------------------------
    # Rates and vol proxies
    # ------------------------------------------------------------------
    def risk_free_rate(self, d: date_type) -> float:
        """Latest ``^IRX`` decimal rate on or before ``d``."""
        series = self._risk_free.loc[:d]
        if series.empty:
            return 0.04  # fallback; sandbox is synthetic anyway
        return float(series.iloc[-1])

    def vix(self, d: date_type) -> float | None:
        """Latest ``^VIX`` value on or before ``d``, or None if unavailable."""
        if self._vix is None:
            return None
        series = self._vix.loc[:d]
        if series.empty:
            return None
        return float(series.iloc[-1])

    def realized_vol(self, d: date_type, window: int = 30) -> float:
        """Annualized realized volatility from log returns over ``window`` bars.

        Args:
            d: As-of date.
            window: Number of bars (default 30).

        Returns:
            Annualized sigma as a decimal; 0.0 when not enough history.
        """
        closes = self._ohlcv.loc[:d, "Close"].tail(window + 1)
        if len(closes) < 2:
            return 0.0
        import numpy as np

        log_rets = np.log(closes.to_numpy()[1:] / closes.to_numpy()[:-1])
        if len(log_rets) < 2:
            return 0.0
        return float(log_rets.std(ddof=1) * np.sqrt(252))