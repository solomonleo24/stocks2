"""Shared price metrics for the Pre-Gate screeners.

Small pure functions over ``PriceWindow`` used by multiple screeners so the
triage schema fields (``price``, ``pct_off_5y_high``, ``adv_dollar_vol``,
``pct_off_52w_high``) are computed identically everywhere.

Trading-day conventions: 52 weeks ≈ 252 bars, 5 years ≈ 1260 bars,
30 calendar days ≈ 30 bars (approximation is fine for volume/return gates).
"""

from __future__ import annotations

from typing import Optional

from .models import PriceWindow, UniverseEntry

TRADING_DAYS_52W = 252
TRADING_DAYS_5Y = 1260
TRADING_DAYS_30 = 30


def pct_off_high(prices: PriceWindow, days: int = TRADING_DAYS_5Y) -> Optional[float]:
    """Percentage the latest close is below the highest high over ``days`` bars.

    Uses whatever history is available when the window is shorter than
    ``days``. Returns None when there is no usable data.

    Args:
        prices: Daily price window.
        days: Lookback in trading bars (capped at available history).

    Returns:
        Percent off the high (0.0 = at the high), or None if no data.
    """
    window = prices.highs[-days:] if days > 0 else prices.highs
    last = prices.last_close
    if not window or last is None:
        return None
    high = max(window)
    if high <= 0:
        return None
    return (high - last) / high * 100.0


def pct_off_low(prices: PriceWindow, days: int = TRADING_DAYS_52W) -> Optional[float]:
    """Percentage the latest close is above the lowest low over ``days`` bars.

    Args:
        prices: Daily price window.
        days: Lookback in trading bars (capped at available history).

    Returns:
        Percent off the low, or None if no data.
    """
    window = prices.lows[-days:] if days > 0 else prices.lows
    window = [x for x in window if x and x > 0]
    last = prices.last_close
    if not window or last is None:
        return None
    low = min(window)
    return (last - low) / low * 100.0


def ret_pct(prices: PriceWindow, days: int = TRADING_DAYS_30) -> Optional[float]:
    """Percentage return over the trailing ``days`` bars.

    Returns None when the window has fewer than ``days + 1`` closes.

    Args:
        prices: Daily price window.
        days: Lookback in trading bars.

    Returns:
        Percent return over the window, or None if insufficient history.
    """
    if len(prices) < days + 1:
        return None
    old = prices.closes[-(days + 1)]
    last = prices.last_close
    if old <= 0 or last is None:
        return None
    return (last - old) / old * 100.0


def dollar_vol(prices: PriceWindow, days: int = TRADING_DAYS_30) -> Optional[float]:
    """Average daily dollar volume (close × volume) over the trailing ``days`` bars.

    Args:
        prices: Daily price window.
        days: Lookback in trading bars (capped at available history).

    Returns:
        Mean dollar volume in USD, or None if no data.
    """
    n = min(days, len(prices))
    if n <= 0:
        return None
    vals = [
        c * v
        for c, v in zip(prices.closes[-n:], prices.volumes[-n:])
        if c is not None
    ]
    if not vals:
        return None
    return sum(vals) / len(vals)


def common_triage_metrics(
    prices: PriceWindow,
    entry: UniverseEntry,
) -> dict[str, Optional[float]]:
    """Build the unified triage metric fields shared by every Pre-Gate screener.

    Fields: ``price``, ``pct_off_5y_high``, ``adv_dollar_vol``,
    ``pct_off_52w_high``, ``market_cap``. Missing values are None (never 0)
    so the watchlist merge can prefer newer non-null data.

    Args:
        prices: Daily price window.
        entry: Universe entry (carries market cap when known).

    Returns:
        Dict of triage fields.
    """
    last = prices.last_close
    dv = dollar_vol(prices, TRADING_DAYS_30)
    return {
        "price": round(last, 4) if last is not None else None,
        "pct_off_5y_high": _r2(pct_off_high(prices, TRADING_DAYS_5Y)),
        "pct_off_52w_high": _r2(pct_off_high(prices, TRADING_DAYS_52W)),
        "adv_dollar_vol": round(dv, 2) if dv is not None else None,
        "market_cap": entry.market_cap,
    }


def _r2(value: Optional[float]) -> Optional[float]:
    """Round to 2 decimals, preserving None."""
    return round(value, 2) if value is not None else None