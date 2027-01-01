"""Signals package: sandbox strategy base classes plus ML feature builders.

Feature-building public API lives here so callers get a single entry point
without importing every group module:

* :func:`fetch_daily` — pull daily OHLCV bars from Yahoo Finance.
* :func:`feature_frame` — build the per-bar technical feature matrix for one
  ticker by running all six checklist groupings and concatenating them.

The groups themselves live in ``features_drift_trend``,
``features_stretch_reversal``, ``features_mean_reversion``,
``features_vol_tail_risk``, ``features_volume_liquidity`` and
``features_cross_sectional``; import those directly for fine-grained use.
Indicator math is delegated to **TA-Lib** wherever an equivalent function
exists (see each group module's docstring for its mapping and the handful of
remaining custom pieces); :func:`feature_frame` — the X-assembly entry point
— just calls into those TA-Lib-backed builders.

Contract (all groups): output length equals input length, warmup/undefined
bars are NaN, and bar-t values use data through bar t only (no lookahead).
Input columns must be gap-free (no interior NaN) — a hard precondition of
TA-Lib's rolling accumulators, enforced by ``utils.ta_in``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Action, BaseStrategy, Signal
from .features_cross_sectional import feat_cross_sectional
from .features_drift_trend import feat_drift_trend
from .features_mean_reversion import feat_mean_reversion
from .features_stretch_reversal import feat_stretch_reversal
from .features_vol_tail_risk import feat_vol_tail_risk
from .features_volume_liquidity import feat_volume_liquidity

__all__ = [
    "Action",
    "BaseStrategy",
    "Signal",
    "fetch_daily",
    "feature_frame",
]


def fetch_daily(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Fetch daily OHLCV bars from Yahoo Finance for feature building.

    Args:
        ticker: Symbol, e.g. "SPY".
        period: yfinance period string ("1mo", "1y", "5y", "max", ...).

    Returns:
        DataFrame indexed by date with canonical Open/High/Low/Close/Volume
        columns, sorted oldest first (auto-adjusted prices).
    """
    import yfinance as yf

    hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if hist.empty:
        raise ValueError(f"no data returned for {ticker!r} (period={period})")
    lower = {str(c).lower(): c for c in hist.columns}
    renames = {}
    for want in ("open", "high", "low", "close", "volume"):
        if want not in lower:
            raise KeyError(f"missing OHLCV column {want!r}; got {list(hist.columns)}")
        renames[lower[want]] = want.capitalize()
    out = hist.rename(columns=renames)[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.DatetimeIndex(out.index)
    return out.sort_index()


def feature_frame(ohlcv: pd.DataFrame, market_close: pd.Series | None = None) -> pd.DataFrame:
    """Build the per-bar technical feature matrix for one ticker.

    Runs every checklist grouping and concatenates the results into a single
    frame with stable column order.

    Args:
        ohlcv: Daily bars indexed by date, oldest first, containing at least
            Open/High/Low/Close/Volume columns (case-insensitive names are
            accepted; extra columns are ignored).
        market_close: Optional market index closes (e.g. SPY) enabling the
            cross-sectional group; omitting it yields NaN placeholder columns
            so the schema stays stable.

    Returns:
        DataFrame with **exactly** the input length and index — one row per
        bar, ``NaN`` wherever an indicator cannot yet be computed or is
        undefined for that bar.
    """
    df = _normalize_ohlcv(ohlcv)
    c = df["Close"]

    parts = [
        feat_drift_trend(df),
        feat_stretch_reversal(df),
        feat_mean_reversion(df),
        feat_vol_tail_risk(df),
        feat_volume_liquidity(df),
        feat_cross_sectional(df, market_close=market_close),
    ]
    out = pd.concat(parts, axis=1).loc[df.index]
    assert len(out) == len(df)
    return out.replace([np.inf, -np.inf], np.nan)


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary-cased column names to canonical OHLCV and sort ascending.

    Rows with any missing OHLC value are DROPPED before returning: yfinance
    intermittently emits an incomplete-session placeholder bar (volume present,
    Open/High/Low/Close all NaN) which is untradeable yet poisons every TA-Lib
    rolling statistic downstream. Leading/trailing or interior gaps of this kind
    never carry signal-day information, so removal keeps the feature/label
    contract intact while letting same-day refreshes succeed.
    """
    lower = {str(c).lower(): c for c in df.columns}
    renames = {}
    for want in ("open", "high", "low", "close", "volume"):
        if want not in lower:
            raise KeyError(f"missing OHLCV column {want!r}; got {list(df.columns)}")
        renames[lower[want]] = want.capitalize()
    out = df.rename(columns=renames)[["Open", "High", "Low", "Close", "Volume"]].copy()
    out.index = pd.DatetimeIndex(out.index)
    out = out[out[["Open", "High", "Low", "Close"]].notna().all(axis=1)]
    return out.sort_index()