"""Trading-calendar helpers over a sorted sequence of bar dates.

All functions are pure over the provided date list; the sandbox never
assumes a weekday calendar because yfinance bar dates are the ground
truth for what traded.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date as date_type
from typing import Sequence


def trading_days(bars: Sequence[date_type]) -> list[date_type]:
    """Return the sorted, deduplicated list of bar dates."""
    return sorted(set(bars))


def on_or_after(days: Sequence[date_type], d: date_type) -> date_type | None:
    """First trading day >= ``d``, or None if past the end."""
    i = bisect_left(days, d)
    return days[i] if i < len(days) else None


def on_or_before(days: Sequence[date_type], d: date_type) -> date_type | None:
    """Last trading day <= ``d``, or None if before the start."""
    i = bisect_right(days, d)
    return days[i - 1] if i > 0 else None


def strictly_after(days: Sequence[date_type], d: date_type) -> date_type | None:
    """First trading day > ``d``, or None if past the end."""
    i = bisect_right(days, d)
    return days[i] if i < len(days) else None


def strictly_before(days: Sequence[date_type], d: date_type) -> date_type | None:
    """Last trading day < ``d``, or None if before the start."""
    i = bisect_left(days, d)
    return days[i - 1] if i > 0 else None


def dte(d: date_type, expiry: date_type) -> int:
    """Calendar days to expiry (can be zero on expiry day)."""
    return (expiry - d).days


def nth_friday_on_or_after(days: Sequence[date_type], d: date_type, n: int) -> date_type | None:
    """The n-th Friday (1-indexed) on or after ``d`` within ``days``.

    Used to place monthly expiries on the third Friday. Fridays that are
    not trading days are skipped, so the result is always a real bar date.

    Args:
        days: Sorted trading-day list.
        d: Lower bound (inclusive).
        n: Which Friday of the month (1 = first).

    Returns:
        The matching trading day, or None if none exists in ``days``.
    """
    count = 0
    for day in days:
        if day < d:
            continue
        if day.weekday() == 4:  # Friday
            count += 1
            if count == n:
                return day
    return None


def is_monthly_expiry(days: Sequence[date_type], d: date_type) -> bool:
    """True if ``d`` is the third Friday of its month (and a trading day)."""
    return nth_friday_on_or_after(days, d.replace(day=1), 3) == d


def weekly_expiries(days: Sequence[date_type], start: date_type, end: date_type) -> list[date_type]:
    """All Friday trading days in ``[start, end]``."""
    return [d for d in days if start <= d <= end and d.weekday() == 4]


def monthly_expiries(days: Sequence[date_type], start: date_type, end: date_type) -> list[date_type]:
    """All third-Friday trading days in ``[start, end]``."""
    out = []
    for d in days:
        if start <= d <= end and is_monthly_expiry(days, d):
            out.append(d)
    return out