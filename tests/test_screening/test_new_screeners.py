"""Tests for the oversold_rsi2, breakout_volume, and trend_reclaim screeners."""

from __future__ import annotations

import pytest

from src.screening.models import Candidate, PriceWindow, UniverseEntry
from src.screening.screeners import breakout_volume, oversold_rsi2, trend_reclaim


def _make_candidate(
    ticker: str = "TEST",
    closes: list[float] | None = None,
    highs: list[float] | None = None,
    volume: int = 2_000_000,
    volumes: list[int] | None = None,
) -> Candidate:
    """Build a Candidate with a synthetic series (flat $100 default)."""
    n = len(closes) if closes else 260
    closes = closes or [100.0] * n
    highs = highs or [c + 1.0 for c in closes]
    dates = ["2025-01-01"] * n
    volumes = volumes or [volume] * n
    return Candidate(
        entry=UniverseEntry(ticker=ticker),
        prices=PriceWindow(
            ticker=ticker,
            dates=dates,
            closes=closes,
            highs=highs,
            lows=[c - 1.0 for c in closes],
            volumes=volumes,
        ),
    )


# --- oversold_rsi2 ---------------------------------------------------------


def test_rsi2_oversold_passes() -> None:
    # Sharp two-day drop into the last bar → RSI(2) near 0.
    closes = [100.0] * 78 + [98.0, 96.0, 94.0, 92.0]
    result = oversold_rsi2.screen([_make_candidate(closes=closes)])[0]
    assert result.passed
    assert result.metrics["rsi2"] < 10.0


def test_rsi2_flat_series_fails() -> None:
    # Flat series: no losses → RSI(2) = 100, not oversold.
    result = oversold_rsi2.screen([_make_candidate()])[0]
    assert not result.passed
    assert "not oversold" in result.reason


def test_rsi2_ranking_most_oversold_first() -> None:
    # DEEP: two straight down bars → RSI(2) = 0 (rank 100).
    deep = [100.0] * 78 + [98.0, 96.0]
    # SHALLOW: small up bar then one small down bar → RSI(2) ~ 9 (still passes).
    shallow = [100.0] * 78 + [100.1, 99.6]
    results = oversold_rsi2.screen(
        [_make_candidate(ticker="SHALLOW", closes=shallow), _make_candidate(ticker="DEEP", closes=deep)]
    )
    passed = [r for r in results if r.passed]
    assert [r.ticker for r in passed] == ["DEEP", "SHALLOW"]


# --- breakout_volume ---------------------------------------------------------


def test_breakout_with_volume_passes() -> None:
    closes = [100.0] * 80
    highs = [101.0] * 80
    closes[-1] = 102.0  # above prior 20d high
    volumes = [2_000_000] * 80
    volumes[-1] = 4_000_000  # 2x average
    result = breakout_volume.screen(
        [_make_candidate(closes=closes, highs=highs, volumes=volumes)]
    )[0]
    assert result.passed
    assert result.metrics["vol_ratio"] >= 1.5


def test_breakout_without_volume_fails() -> None:
    closes = [100.0] * 80
    highs = [101.0] * 80
    closes[-1] = 102.0
    result = breakout_volume.screen([_make_candidate(closes=closes, highs=highs)])[0]
    assert not result.passed
    assert "no_breakout" in result.failures


def test_no_breakout_fails() -> None:
    result = breakout_volume.screen([_make_candidate()])[0]
    assert not result.passed


# --- trend_reclaim ------------------------------------------------------------


def test_reclaim_passes() -> None:
    # Long decline (259 bars), then a close above its SMA50 on the last bar.
    closes = [300.0 - 0.5 * i for i in range(259)]  # ends at 171, below SMA50
    assert closes[-1] < sum(closes[-50:]) / 50
    closes.append(190.0)  # above the SMA50 that includes it → reclaim
    result = trend_reclaim.screen([_make_candidate(closes=closes)])[0]
    assert result.passed
    assert result.metrics["days_since"] == 0.0


def test_no_reclaim_fails() -> None:
    # Steadily declining, always below its SMA50.
    closes = [200.0 - 0.5 * i for i in range(260)]
    result = trend_reclaim.screen([_make_candidate(closes=closes)])[0]
    assert not result.passed
    assert "no_reclaim" in result.failures


def test_double_reclaim_ranks_first() -> None:
    # SINGLE: long decline, reclaim SMA50 but still below SMA200.
    single = [200.0 - 0.5 * i for i in range(255)]  # ends at 73, below both SMAs
    single.append(100.0)  # reclaim SMA50 (~85), still under SMA200 (~122)

    # DOUBLE: rise, dip below SMA50, reclaim well above SMA200.
    rising = [50.0 + 0.3 * i for i in range(250)]  # ends at 124.7
    declining = [rising[-1] - 2.0 * (k + 1) for k in range(6)]  # dip to 112.7
    double = rising + declining + [125.0]  # reclaim, far above SMA200

    r_single = trend_reclaim.screen([_make_candidate(ticker="S", closes=single)])[0]
    r_double = trend_reclaim.screen([_make_candidate(ticker="D", closes=double)])[0]
    assert r_single.passed and r_double.passed
    assert r_single.metrics["double_reclaim"] == 0.0
    assert r_double.metrics["double_reclaim"] == 1.0

    results = trend_reclaim.screen(
        [_make_candidate(ticker="S", closes=single), _make_candidate(ticker="D", closes=double)]
    )
    assert [r.ticker for r in results if r.passed][0] == "D"

def test_reclaim_degrades_without_slow_history() -> None:
    # Only ~120 bars (6mo fetch default): slow SMA unavailable, but a
    # single SMA50 reclaim should still pass instead of gating out.
    closes = [300.0 - 0.5 * i for i in range(119)]  # ends below SMA50
    assert closes[-1] < sum(closes[-50:]) / 50
    closes.append(260.0)  # reclaim SMA50 (~253); no SMA200 available
    result = trend_reclaim.screen([_make_candidate(closes=closes)])[0]
    assert result.passed
    assert result.metrics["double_reclaim"] == 0.0
