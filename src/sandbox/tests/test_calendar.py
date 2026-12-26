"""Calendar helpers: DTE, Friday expiries, point-in-time bounds."""

from __future__ import annotations

from datetime import date

from src.sandbox.core.calendar import (
    dte,
    monthly_expiries,
    nth_friday_on_or_after,
    on_or_after,
    on_or_before,
    strictly_after,
    weekly_expiries,
)

# 2024-01-01 is a Monday; Fridays: 5, 12, 19, 26; third Friday: 19.
DAYS = [date(2024, 1, d) for d in (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26)]


def test_dte() -> None:
    """DTE is calendar days to expiry."""
    assert dte(date(2024, 1, 5), date(2024, 1, 19)) == 14
    assert dte(date(2024, 1, 19), date(2024, 1, 19)) == 0


def test_point_in_time_bounds() -> None:
    """Bounds respect inclusivity."""
    assert on_or_after(DAYS, date(2024, 1, 6)) == date(2024, 1, 8)
    assert on_or_before(DAYS, date(2024, 1, 6)) == date(2024, 1, 5)
    assert strictly_after(DAYS, date(2024, 1, 5)) == date(2024, 1, 8)
    assert on_or_after(DAYS, date(2030, 1, 1)) is None


def test_third_friday() -> None:
    """The monthly expiry is the third Friday of the month."""
    assert nth_friday_on_or_after(DAYS, date(2024, 1, 1), 3) == date(2024, 1, 19)
    assert monthly_expiries(DAYS, date(2024, 1, 1), date(2024, 1, 31)) == [date(2024, 1, 19)]


def test_weekly_expiries_are_fridays() -> None:
    """Weeklies are every Friday trading day in range."""
    assert weekly_expiries(DAYS, date(2024, 1, 1), date(2024, 1, 31)) == [
        date(2024, 1, 5),
        date(2024, 1, 12),
        date(2024, 1, 19),
        date(2024, 1, 26),
    ]