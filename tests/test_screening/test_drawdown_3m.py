"""Tests for the drawdown_3m screener — synthetic series, hand-computed values."""

from __future__ import annotations

import pytest

from src.screening.models import Candidate, PriceWindow, UniverseEntry
from src.screening.screeners import drawdown_3m


def _make_candidate(
    ticker: str = "TEST",
    closes: list[float] | None = None,
    highs: list[float] | None = None,
    volume: int = 2_000_000,
) -> Candidate:
    """Build a Candidate with n synthetic days.

    Default: flat series at $100 close, $101 high, 2M volume.
    """
    n = len(closes) if closes else 80
    closes = closes or [100.0] * n
    highs = highs or [c + 1.0 for c in closes]
    dates = [f"2025-01-01"] * n  # dates irrelevant to screen math
    return Candidate(
        entry=UniverseEntry(ticker=ticker),
        prices=PriceWindow(
            ticker=ticker,
            dates=dates,
            closes=closes,
            highs=highs,
            lows=[c - 1.0 for c in closes],
            volumes=[volume] * n,
        ),
    )


def test_drop_pct_math() -> None:
    # 80 days; high of 150 within the 63-day lookback; last close 100.
    closes = [100.0] * 80
    closes[-1] = 100.0
    highs = [101.0] * 80
    highs[20] = 150.0  # index 20 is within last 63 days (80-63=17)
    result = drawdown_3m.screen([_make_candidate(closes=closes, highs=highs)])[0]

    assert result.passed
    # drop = (150 - 100) / 150 * 100 = 33.33
    assert result.metrics["drop_pct"] == pytest.approx(33.33, abs=0.01)
    assert result.rank_key == pytest.approx(33.33, abs=0.01)
    assert "33.3%" in result.reason


def test_high_outside_lookback_ignored() -> None:
    # Spike at index 0 is outside the 63-day window for an 80-day series.
    closes = [100.0] * 80
    highs = [101.0] * 80
    highs[0] = 500.0
    result = drawdown_3m.screen([_make_candidate(closes=closes, highs=highs)])[0]

    assert result.metrics["recent_high"] == pytest.approx(101.0)
    assert result.metrics["drop_pct"] == pytest.approx((101.0 - 100.0) / 101.0 * 100, abs=0.01)


def test_ranking_sorted_by_drop_desc() -> None:
    shallow = _make_candidate(ticker="SHALLOW")  # drop ~1%
    deep_closes = [100.0] * 80
    deep_closes[-1] = 50.0
    deep = _make_candidate(ticker="DEEP", closes=deep_closes)

    results = drawdown_3m.screen([shallow, deep])
    passed = [r for r in results if r.passed]
    assert [r.ticker for r in passed] == ["DEEP", "SHALLOW"]


def test_price_gate() -> None:
    closes = [3.0] * 80
    result = drawdown_3m.screen([_make_candidate(closes=closes, highs=[3.5] * 80)])[0]
    assert not result.passed
    assert any("price" in f for f in result.failures)


def test_volume_gate() -> None:
    result = drawdown_3m.screen([_make_candidate(volume=500_000)])[0]
    assert not result.passed
    assert any("avg_vol" in f for f in result.failures)


def test_history_gate() -> None:
    closes = [100.0] * 30
    result = drawdown_3m.screen([_make_candidate(closes=closes, highs=[101.0] * 30)])[0]
    assert not result.passed
    assert any("history" in f for f in result.failures)


def test_custom_options() -> None:
    closes = [100.0] * 40
    result = drawdown_3m.screen(
        [_make_candidate(closes=closes, highs=[101.0] * 40)],
        min_history=30,
        lookback=30,
    )[0]
    assert result.passed
    assert result.metrics["days"] == 40


def test_failed_results_appended_after_passed() -> None:
    good = _make_candidate(ticker="GOOD")
    bad = _make_candidate(ticker="BAD", volume=10)
    results = drawdown_3m.screen([bad, good])
    assert results[0].ticker == "GOOD"
    assert results[1].ticker == "BAD"
    assert results[1].rank_key == 0.0