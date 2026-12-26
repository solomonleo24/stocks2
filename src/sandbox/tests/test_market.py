"""MarketData invariants: no lookahead, warmup, dividends, rates."""

from __future__ import annotations

from datetime import date

from src.sandbox.tests.conftest import business_days, make_market


def test_history_never_returns_future_rows() -> None:
    """history(d) contains no row after d — the no-lookahead invariant."""
    days = business_days(date(2024, 1, 1), 10)
    market = make_market([(d, 100.0 + i) for i, d in enumerate(days)], start=days[0], end=days[-1])
    cutoff = days[4]
    frame = market.history(cutoff)
    assert frame.index.max() <= cutoff
    assert len(frame) == 5


def test_trading_days_respects_window() -> None:
    """trading_days only includes [start, end]; warmup bars stay outside."""
    warm = business_days(date(2023, 6, 1), 30)
    window = business_days(date(2024, 1, 1), 10)
    closes = [(d, 100.0) for d in warm + window]
    market = make_market(closes, start=window[0], end=window[-1])
    assert market.trading_days == window
    assert len(market.dates) == len(closes)  # warmup included in dates


def test_trailing_dividend_yield_uses_dividends_only() -> None:
    """Yield = trailing-12m dividends / spot (never Adj Close)."""
    days = business_days(date(2024, 1, 1), 10)
    ex_date = days[5]
    market = make_market(
        [(d, 100.0) for d in days],
        start=days[0],
        end=days[-1],
        dividends={ex_date: 1.50},
    )
    q = market.trailing_dividend_yield(days[-1])
    assert q == 1.50 / 100.0 / (365 / 365.0)


def test_risk_free_is_latest_on_or_before() -> None:
    """The rate series is read point-in-time."""
    days = business_days(date(2024, 1, 1), 5)
    market = make_market([(d, 100.0) for d in days], start=days[0], end=days[-1], risk_free=0.042)
    assert market.risk_free_rate(days[3]) == 0.042


def test_realized_vol_positive_on_trending_path() -> None:
    """Vol is computable from the first window bar onward (warmup)."""
    days = business_days(date(2023, 6, 1), 60)
    closes = [(d, 100.0 * (1.01 ** (i % 7 - 3))) for i, d in enumerate(days)]
    market = make_market(closes, start=days[-10], end=days[-1])
    vol = market.realized_vol(days[-1], window=30)
    assert vol > 0


def test_spot_is_split_adjusted_close() -> None:
    """spot() reads Close (already split-adjusted), not Adj Close."""
    days = business_days(date(2024, 1, 1), 3)
    market = make_market([(d, 55.0) for d in days], start=days[0], end=days[-1])
    assert market.spot(days[1]) == 55.0