"""Shared fixtures: synthetic market data that never touches the network."""

from __future__ import annotations

from datetime import date as date_type
from datetime import timedelta

import pandas as pd
import pytest

from src.sandbox.data.market import MarketData


def business_days(start: date_type, n: int) -> list[date_type]:
    """The first ``n`` weekdays starting at ``start``."""
    days: list[date_type] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def make_market(
    closes: list[tuple[date_type, float]],
    start: date_type,
    end: date_type,
    symbol: str = "TEST",
    dividends: dict[date_type, float] | None = None,
    risk_free: float = 0.05,
    vix_points: float | None = 20.0,
) -> MarketData:
    """Build a :class:`MarketData` from explicit (date, close) pairs.

    Args:
        closes: Every bar's date and close (Open=High=Low=Close).
        start: First date of the trading window.
        end: Last date of the trading window.
        symbol: Ticker label.
        dividends: Ex-date → per-share dividend.
        risk_free: Constant decimal rate for every date.
        vix_points: Constant VIX value, or None for no VIX series.

    Returns:
        A ready MarketData (no cache, no network).
    """
    dividends = dividends or {}
    rows = []
    for d, close in closes:
        rows.append(
            {
                "Date": d,
                "Open": close,
                "High": close,
                "Low": close,
                "Close": close,
                "Volume": 1_000_000.0,
                "Dividends": dividends.get(d, 0.0),
                "Stock Splits": 0.0,
            }
        )
    ohlcv = pd.DataFrame(rows).set_index("Date")
    all_dates = [d for d, _ in closes]
    rf = pd.Series(risk_free, index=all_dates, dtype=float)
    vix = pd.Series(vix_points, index=all_dates, dtype=float) if vix_points is not None else None
    return MarketData(symbol, ohlcv, rf, vix, start, end)


@pytest.fixture
def flat_market() -> MarketData:
    """10 flat bars at $100, window 2024-01-01 → 2024-01-12."""
    days = business_days(date_type(2024, 1, 1), 10)
    closes = [(d, 100.0) for d in days]
    return make_market(closes, start=days[0], end=days[-1])