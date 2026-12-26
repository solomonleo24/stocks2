"""yfinance download layer.

Downloads raw OHLCV with ``auto_adjust=False`` plus dividends and splits
so the sandbox can apply its own accounting (use split-adjusted
``Close``, credit dividends as cash — never ``Adj Close``, which would
double-count). Also fetches ``^IRX`` (13-week T-bill, risk-free proxy)
and ``^VIX`` (ATM vol proxy for SPY).
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import timedelta

import pandas as pd
import yfinance as yf

# yfinance returns percent for ^IRX; convert to decimal once, here.
_IRX_PERCENT_TO_DECIMAL = 0.01


def _fetch(ticker: str, start: date_type, end: date_type) -> pd.DataFrame:
    """Download one ticker's daily history.

    Args:
        ticker: Yahoo symbol (e.g. ``"SPY"``, ``"^IRX"``).
        start: First bar date (inclusive; padded earlier for warmup by
            the caller).
        end: Last bar date (inclusive).

    Returns:
        DataFrame indexed by date with the downloaded columns.
    """
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    # yfinance >=0.2 returns MultiIndex columns even for one ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).date
    return df


def download_ohlcv(symbol: str, start: date_type, end: date_type) -> pd.DataFrame:
    """Download raw daily OHLCV + dividends + splits for ``symbol``.

    Args:
        symbol: Equity ticker.
        start: First needed bar date.
        end: Last needed bar date.

    Returns:
        DataFrame with at least ``Open/High/Low/Close/Volume`` and
        ``Dividends``/``Stock Splits`` when yfinance provides them.
    """
    df = _fetch(symbol, start, end)
    for col in ("Dividends", "Stock Splits"):
        if col not in df.columns:
            df[col] = 0.0
    return df


def download_risk_free(start: date_type, end: date_type) -> pd.Series:
    """Download ``^IRX`` and convert percent to a decimal rate.

    Args:
        start: First date.
        end: Last date.

    Returns:
        Series indexed by date with the decimal risk-free rate.
    """
    df = _fetch("^IRX", start, end)
    col = "Close" if "Close" in df.columns else df.columns[0]
    return df[col] * _IRX_PERCENT_TO_DECIMAL


def download_vix(start: date_type, end: date_type) -> pd.Series:
    """Download ``^VIX`` close (already in vol points, e.g. 17.2).

    Args:
        start: First date.
        end: Last date.

    Returns:
        Series indexed by date with VIX values.
    """
    df = _fetch("^VIX", start, end)
    col = "Close" if "Close" in df.columns else df.columns[0]
    return df[col]