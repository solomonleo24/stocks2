"""Unit tests for realized volatility, IBS, and the Technical extension."""

from __future__ import annotations

import numpy as np
import pytest

from src.technical.calculations import calc_ibs, calc_realized_vol
from src.technical.dataclass import (
    ADX,
    ATR,
    BollingerBands,
    MovingAverages,
    PivotPoints,
    RealizedVol,
    Technical,
    TechnicalRaw,
    WindowStats,
)


def _raw(close, high=None, low=None) -> TechnicalRaw:
    """Build a minimal TechnicalRaw from closes (flat H/L by default).

    Args:
        close: Close prices.
        high: Optional high prices.
        low: Optional low prices.

    Returns:
        TechnicalRaw with dates attached.
    """
    close = np.asarray(close, dtype=float)
    dates = np.array([f"2024-{i // 28 + 1:02d}-{i % 28 + 1:02d}" for i in range(len(close))])
    return TechnicalRaw(
        ticker="TEST",
        dates=dates,
        close=close,
        high=np.asarray(high, dtype=float) if high is not None else close,
        low=np.asarray(low, dtype=float) if low is not None else close,
    )


class TestCalcRealizedVol:
    """calc_realized_vol contract tests."""

    def test_hand_computed_fixture(self):
        """RV matches std(returns, ddof=1) * sqrt(252) over the last n."""
        closes = np.array([100.0, 101.0, 99.0, 102.0, 100.5])
        rv = calc_realized_vol(_raw(closes), lookback=4)
        returns = np.diff(closes) / closes[:-1]
        expected = float(np.std(returns, ddof=1) * np.sqrt(252))
        assert rv == pytest.approx(expected)

    def test_uses_only_last_n_returns(self):
        """Older bars outside the lookback window don't affect the result."""
        base = np.linspace(100, 110, 30)
        recent = np.array([110.0, 112.0, 108.0, 111.0, 109.5])
        closes_a = np.r_[np.full(25, 50.0), recent]  # wild old history
        closes_b = np.r_[np.full(25, 200.0), recent]  # different old history
        assert calc_realized_vol(_raw(closes_a), 4) == pytest.approx(
            calc_realized_vol(_raw(closes_b), 4)
        )

    def test_annualization_scale(self):
        """Alternating ±1% daily moves give std×sqrt(252) exactly."""
        # 20 returns alternating +1%/-1%: mean 0, ddof=1 std = 0.01*sqrt(20/19).
        returns = np.array([0.01, -0.01] * 10)
        closes = np.array([100.0])
        for r in returns:
            closes = np.append(closes, closes[-1] * (1 + r))
        rv = calc_realized_vol(_raw(closes), lookback=20)
        expected = float(np.std(returns, ddof=1) * np.sqrt(252))
        assert rv == pytest.approx(expected, rel=1e-9)

    def test_raises_on_short_history(self):
        """Fewer than lookback+1 closes is a ValueError."""
        with pytest.raises(ValueError, match="Insufficient"):
            calc_realized_vol(_raw([100.0, 101.0]), lookback=20)

    def test_raises_on_bad_lookback(self):
        """lookback < 1 is rejected."""
        with pytest.raises(ValueError):
            calc_realized_vol(_raw(np.linspace(100, 110, 30)), lookback=0)

    def test_raises_on_nonpositive_prices(self):
        """Non-positive closes break the log-return math."""
        closes = np.r_[np.linspace(100, 110, 25), [110.0, 0.0, 109.0, 108.0, 107.0]]
        with pytest.raises(ValueError):
            calc_realized_vol(_raw(closes), lookback=4)


class TestCalcIBS:
    """calc_ibs boundary tests."""

    def test_close_at_high_is_one(self):
        """IBS = 1.0 when the close is the session high."""
        raw = _raw([100.0], high=[105.0], low=[95.0])
        raw.close = np.array([105.0])
        assert calc_ibs(raw) == pytest.approx(1.0)

    def test_close_at_low_is_zero(self):
        """IBS = 0.0 when the close is the session low."""
        raw = _raw([95.0], high=[105.0], low=[95.0])
        raw.close = np.array([95.0])
        assert calc_ibs(raw) == pytest.approx(0.0)

    def test_midpoint(self):
        """IBS = 0.5 at the middle of the range."""
        raw = _raw([100.0], high=[110.0], low=[90.0])
        assert calc_ibs(raw) == pytest.approx(0.5)

    def test_zero_range_is_none(self):
        """A flat bar (high == low) has no defined IBS."""
        raw = _raw([100.0], high=[100.0], low=[100.0])
        assert calc_ibs(raw) is None

    def test_missing_data_is_none(self):
        """Missing OHLC returns None, not an error."""
        raw = TechnicalRaw(ticker="TEST", dates=None, close=None, high=None, low=None)
        assert calc_ibs(raw) is None


class TestTechnicalExtension:
    """Technical.from_raw populates the new fields backward-compatibly."""

    def _full_technical(self, n=100):
        closes = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, n)))
        highs = closes * 1.01
        lows = closes * 0.99
        raw = _raw(closes, high=highs, low=lows)
        return Technical.from_raw(raw), raw

    def test_realized_vol_populated(self):
        """RV(20)/RV(60) compute from a 100-bar series."""
        tech, _ = self._full_technical(100)
        assert tech.realized_vol is not None
        assert tech.realized_vol.rv_20 is not None
        assert tech.realized_vol.rv_60 is not None
        assert 0.0 < tech.realized_vol.rv_20 < 1.0

    def test_realized_vol_none_on_short_series(self):
        """Short series leave RV fields None (no exception)."""
        raw = _raw([100.0, 101.0, 102.0])
        tech = Technical.from_raw(raw)
        assert tech.realized_vol.rv_20 is None
        assert tech.realized_vol.rv_60 is None

    def test_ibs_populated(self):
        """IBS computes from the latest bar."""
        tech, _ = self._full_technical(50)
        assert tech.ibs is not None
        assert 0.0 <= tech.ibs <= 1.0

    def test_options_defaults_none(self):
        """The options field stays None unless supplied."""
        tech, _ = self._full_technical(50)
        assert tech.options is None

    def test_to_dict_includes_new_sections(self):
        """to_dict exposes realized_vol and ibs."""
        tech, _ = self._full_technical(50)
        d = tech.to_dict()
        assert "realized_vol" in d and "rv_20" in d["realized_vol"]
        assert "ibs" in d
        assert d["options"] is None

    def test_realized_vol_dataclass_standalone(self):
        """RealizedVol.from_raw works directly."""
        closes = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, 80)))
        rv = RealizedVol.from_raw(_raw(closes))
        assert rv.rv_20 is not None
        assert rv.rv_60 is not None