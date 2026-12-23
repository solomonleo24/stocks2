"""Technical analysis calculation functions.

Each function takes a TechnicalRaw dataclass as input and returns
calculated technical indicators. These are pure functions designed
to be easily testable with pytest.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def calc_sma(tech: "TechnicalRaw", period: int = 20) -> Optional[float]:
    """Calculate Simple Moving Average.

    Args:
        tech: TechnicalRaw instance with close prices
        period: Number of periods for the SMA

    Returns:
        Latest SMA value or None if insufficient data
    """
    if tech.close is None or len(tech.close) < period:
        return None

    sma = pd.Series(tech.close).rolling(window=period).mean()
    latest = sma.iloc[-1]
    return float(latest) if not pd.isna(latest) else None


def calc_ema(tech: "TechnicalRaw", period: int = 12) -> Optional[float]:
    """Calculate Exponential Moving Average.

    Args:
        tech: TechnicalRaw instance with close prices
        period: Number of periods for the EMA

    Returns:
        Latest EMA value or None if insufficient data
    """
    if tech.close is None or len(tech.close) < period:
        return None

    ema = pd.Series(tech.close).ewm(span=period, adjust=False).mean()
    latest = ema.iloc[-1]
    return float(latest) if not pd.isna(latest) else None


def calc_adx(
    tech: "TechnicalRaw",
    period: int = 14,
) -> Optional[Tuple[float, float, float]]:
    """Calculate Average Directional Index (ADX).

    Args:
        tech: TechnicalRaw instance with OHLC data
        period: Number of periods for ADX calculation

    Returns:
        Tuple of (adx, +DI, -DI) or None if insufficient data
    """
    if tech.high is None or tech.low is None or tech.close is None:
        return None

    if len(tech.close) < period + 1:
        return None

    high = tech.high
    low = tech.low
    close = tech.close

    # Calculate True Range
    hl = high - low
    hc = np.abs(high - np.roll(close, 1))
    lc = np.abs(low - np.roll(close, 1))
    tr = np.maximum(hl, np.maximum(hc, lc))

    # Calculate directional movements
    up_move = high - np.roll(high, 1)
    down_move = np.roll(low, 1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Smooth using Wilder's smoothing (same as EMA with alpha = 1/period)
    atr = pd.Series(tr).ewm(span=period, adjust=False, min_periods=period).mean().values
    plus_di = 100 * pd.Series(plus_dm).ewm(span=period, adjust=False, min_periods=period).mean().values / atr
    minus_di = 100 * pd.Series(minus_dm).ewm(span=period, adjust=False, min_periods=period).mean().values / atr

    # Calculate DX
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    dx = np.where((plus_di + minus_di) == 0, 0, dx)

    # ADX is EMA of DX
    adx = pd.Series(dx).ewm(span=period, adjust=False, min_periods=period).mean().values

    latest_adx = adx[-1]
    latest_plus_di = plus_di[-1]
    latest_minus_di = minus_di[-1]

    if np.isnan(latest_adx) or np.isnan(latest_plus_di) or np.isnan(latest_minus_di):
        return None

    return (float(latest_adx), float(latest_plus_di), float(latest_minus_di))


def calc_atr(tech: "TechnicalRaw", period: int = 14) -> Optional[float]:
    """Calculate Average True Range.

    Args:
        tech: TechnicalRaw instance with OHLC data
        period: Number of periods for ATR

    Returns:
        Latest ATR value or None if insufficient data
    """
    if tech.high is None or tech.low is None or tech.close is None:
        return None

    if len(tech.close) < period + 1:
        return None

    high = tech.high
    low = tech.low
    close = tech.close

    hl = high - low
    hc = np.abs(high - np.roll(close, 1))
    lc = np.abs(low - np.roll(close, 1))
    tr = np.maximum(hl, np.maximum(hc, lc))

    atr = pd.Series(tr).ewm(span=period, adjust=False, min_periods=period).mean()
    latest = atr.iloc[-1]

    return float(latest) if not pd.isna(latest) else None


def calc_bollinger_bands(
    tech: "TechnicalRaw",
    period: int = 20,
    num_std: float = 2.0,
) -> Optional[Tuple[float, float, float]]:
    """Calculate Bollinger Bands.

    Args:
        tech: TechnicalRaw instance with close prices
        period: Number of periods for the moving average
        num_std: Number of standard deviations for the bands

    Returns:
        Tuple of (upper_band, middle_band, lower_band) or None
    """
    if tech.close is None or len(tech.close) < period:
        return None

    close_series = pd.Series(tech.close)
    middle = close_series.rolling(window=period).mean()
    std = close_series.rolling(window=period).std()

    upper = middle + (num_std * std)
    lower = middle - (num_std * std)

    latest_upper = upper.iloc[-1]
    latest_middle = middle.iloc[-1]
    latest_lower = lower.iloc[-1]

    if pd.isna(latest_upper) or pd.isna(latest_middle) or pd.isna(latest_lower):
        return None

    return (float(latest_upper), float(latest_middle), float(latest_lower))


def calc_pivot_points(
    tech: "TechnicalRaw",
) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
    """Calculate standard, Fibonacci, and Camarilla pivot points.

    Uses the most recent high, low, and close values.

    Args:
        tech: TechnicalRaw instance with OHLC data

    Returns:
        Tuple of (standard_pivots, fibonacci_pivots, camarilla_pivots) dicts
    """
    if tech.high is None or tech.low is None or tech.close is None:
        return None, None, None

    if len(tech.high) == 0:
        return None, None, None

    high = tech.high[-1]
    low = tech.low[-1]
    close = tech.close[-1]

    standard = _calc_standard_pivots(high, low, close)
    fibonacci = _calc_fibonacci_pivots(high, low, close)
    camarilla = _calc_camarilla_pivots(high, low, close)

    return standard, fibonacci, camarilla


def _calc_standard_pivots(high: float, low: float, close: float) -> dict:
    """Calculate standard pivot points and support/resistance levels."""
    pp = (high + low + close) / 3

    r1 = 2 * pp - low
    s1 = 2 * pp - high

    r2 = pp + (high - low)
    s2 = pp - (high - low)

    r3 = high + 2 * (pp - low)
    s3 = low - 2 * (high - pp)

    return {
        "pp": float(pp),
        "r1": float(r1),
        "s1": float(s1),
        "r2": float(r2),
        "s2": float(s2),
        "r3": float(r3),
        "s3": float(s3),
    }


def _calc_fibonacci_pivots(high: float, low: float, close: float) -> dict:
    """Calculate Fibonacci pivot points."""
    pp = (high + low + close) / 3
    diff = high - low

    r1 = pp + 0.382 * diff
    s1 = pp - 0.382 * diff

    r2 = pp + 0.618 * diff
    s2 = pp - 0.618 * diff

    r3 = pp + 1.0 * diff
    s3 = pp - 1.0 * diff

    return {
        "pp": float(pp),
        "r1": float(r1),
        "s1": float(s1),
        "r2": float(r2),
        "s2": float(s2),
        "r3": float(r3),
        "s3": float(s3),
    }


def _calc_camarilla_pivots(high: float, low: float, close: float) -> dict:
    """Calculate Camarilla pivot points (L1-L4)."""
    pp = (high + low + close) / 3
    diff = high - low

    r1 = pp + 0.08333 * diff
    s1 = pp - 0.08333 * diff

    r2 = pp + 0.16667 * diff
    s2 = pp - 0.16667 * diff

    r3 = pp + 0.33333 * diff
    s3 = pp - 0.33333 * diff

    r4 = pp + 0.66667 * diff
    s4 = pp - 0.66667 * diff

    return {
        "pp": float(pp),
        "r1": float(r1),
        "s1": float(s1),
        "r2": float(r2),
        "s2": float(s2),
        "r3": float(r3),
        "s3": float(s3),
        "r4": float(r4),
        "s4": float(s4),
    }


def calc_realized_vol(tech: "TechnicalRaw", lookback: int = 20) -> float:
    """Calculate annualized realized volatility over the last n closes.

    Std (ddof=1) of simple daily returns over the most recent ``lookback``
    returns, annualized by sqrt(252). Only the last ``lookback + 1``
    closes are used.

    Args:
        tech: TechnicalRaw instance with close prices.
        lookback: Number of daily returns (ticks back) to use.

    Returns:
        Annualized realized volatility as a decimal (e.g. 0.15 = 15%).

    Raises:
        ValueError: If close data is missing, contains non-positive
            prices, or holds fewer than ``lookback + 1`` observations.
    """
    if tech.close is None or len(tech.close) == 0:
        raise ValueError("TechnicalRaw has no close data")
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    if len(tech.close) < lookback + 1:
        raise ValueError(
            f"Insufficient data for realized vol: {len(tech.close)} closes "
            f"(need >= {lookback + 1} for lookback={lookback})"
        )
    closes = np.asarray(tech.close[-(lookback + 1):], dtype=float)
    if np.any(closes <= 0):
        raise ValueError("Realized vol requires strictly positive closes")
    returns = np.diff(closes) / closes[:-1]
    return float(np.std(returns, ddof=1) * np.sqrt(252))


def calc_ibs(tech: "TechnicalRaw") -> Optional[float]:
    """Calculate the Inside Bar Strength (IBS) at the latest bar.

    ``IBS = (close - low) / (high - low)`` on the most recent bar.
    Values near 0 mark closes at the session low (exhaustion/panic);
    values near 1 mark closes at the session high.

    Args:
        tech: TechnicalRaw instance with OHLC data.

    Returns:
        IBS in [0, 1] as float, or None if data is missing or the
        latest bar has a zero range (high == low).
    """
    if tech.high is None or tech.low is None or tech.close is None:
        return None
    if len(tech.close) == 0:
        return None
    high = float(tech.high[-1])
    low = float(tech.low[-1])
    close = float(tech.close[-1])
    if high <= low:
        return None
    return (close - low) / (high - low)


def calc_window_stats(
    tech: "TechnicalRaw",
    field: str = "close",
    window: int = 20,
) -> Optional[dict]:
    """Calculate statistics over a rolling window.

    Args:
        tech: TechnicalRaw instance with data
        field: Which field to calculate stats on ("close" or "volume")
        window: Number of periods for the window

    Returns:
        Dict with max, min, std, median values or None
    """
    data = None
    if field == "close":
        data = tech.close
    elif field == "volume":
        data = tech.volume
    else:
        return None

    if data is None or len(data) < window:
        return None

    series = pd.Series(data[-window:])

    return {
        "max": float(series.max()),
        "min": float(series.min()),
        "std": float(series.std()),
        "median": float(series.median()),
    }
