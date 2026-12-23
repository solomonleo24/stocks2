"""Tests for the shared Pre-Gate metrics helpers."""

from __future__ import annotations

import pytest

from src.screening.metrics import (
    TRADING_DAYS_52W,
    common_triage_metrics,
    dollar_vol,
    pct_off_high,
    pct_off_low,
    ret_pct,
)
from src.screening.models import PriceWindow, UniverseEntry


def _window(closes, volumes=None, highs=None, lows=None) -> PriceWindow:
    n = len(closes)
    return PriceWindow(
        ticker="TEST",
        dates=[f"2024-01-{i + 1:02d}" for i in range(n)],
        closes=list(closes),
        highs=list(highs) if highs else list(closes),
        lows=list(lows) if lows else list(closes),
        volumes=list(volumes) if volumes else [1_000_000] * n,
    )


def test_pct_off_high_basic() -> None:
    prices = _window([100.0] * 99 + [50.0], highs=[200.0] * 100)
    assert pct_off_high(prices, 100) == pytest.approx(75.0)


def test_pct_off_high_caps_window() -> None:
    # 200 high only in the first bar — outside a 10-bar window.
    prices = _window([100.0] * 99 + [50.0], highs=[200.0] + [100.0] * 99)
    assert pct_off_high(prices, 10) == pytest.approx(50.0)  # vs the 100 window high
    assert pct_off_high(prices, 100) == pytest.approx(75.0)  # vs the 200 all-time high


def test_pct_off_high_short_history() -> None:
    prices = _window([80.0, 100.0, 90.0], highs=[80.0, 100.0, 90.0])
    assert pct_off_high(prices, 1260) == pytest.approx(10.0)


def test_pct_off_high_empty_and_zero() -> None:
    empty = _window([])
    assert pct_off_high(empty, 100) is None
    zeros = _window([0.0], highs=[0.0])
    assert pct_off_high(zeros, 10) is None


def test_pct_off_low() -> None:
    prices = _window([100.0, 50.0, 75.0], lows=[100.0, 50.0, 75.0])
    assert pct_off_low(prices, 3) == pytest.approx(50.0)
    assert pct_off_low(_window([]), 10) is None


def test_ret_pct() -> None:
    closes = [100.0] * 30 + [110.0]
    prices = _window(closes)
    assert ret_pct(prices, 30) == pytest.approx(10.0)
    assert ret_pct(_window([100.0, 101.0]), 30) is None  # insufficient history


def test_dollar_vol() -> None:
    prices = _window([10.0] * 40, volumes=[100_000] * 40)
    assert dollar_vol(prices, 30) == pytest.approx(1_000_000.0)
    assert dollar_vol(_window([]), 30) is None


def test_common_triage_metrics() -> None:
    prices = _window([100.0] * 300, volumes=[200_000] * 300)
    entry = UniverseEntry(ticker="TEST", market_cap=5e8)
    triage = common_triage_metrics(prices, entry)
    assert triage["price"] == pytest.approx(100.0)
    assert triage["market_cap"] == 5e8
    assert triage["pct_off_5y_high"] == pytest.approx(0.0)
    assert triage["adv_dollar_vol"] == pytest.approx(20_000_000.0)


def test_common_triage_metrics_missing_data() -> None:
    empty = _window([])
    triage = common_triage_metrics(empty, UniverseEntry(ticker="TEST"))
    assert triage["price"] is None
    assert triage["pct_off_5y_high"] is None
    assert triage["adv_dollar_vol"] is None
    assert triage["market_cap"] is None