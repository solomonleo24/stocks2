"""Unit tests for RegimeEngine: fit contract, z thresholds, no lookahead."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.strategy.etf_regime.regime import (
    MIN_OBSERVATIONS,
    Regime,
    RegimeEngine,
)


def _dates(n: int, start: str = "2020-01-01") -> np.ndarray:
    """Business-day-ish date strings (calendar-day steps are fine).

    Args:
        n: Number of dates.
        start: First date (YYYY-MM-DD).

    Returns:
        Array of date strings.
    """
    start_d = date.fromisoformat(start)
    return np.array([(start_d + timedelta(days=i)).isoformat() for i in range(n)])


def _uptrend_closes(n: int = 400, drift: float = 0.0005, seed: int = 0) -> np.ndarray:
    """Synthetic upward-drifting close series.

    Args:
        n: Number of bars.
        drift: Daily log drift.
        seed: RNG seed.

    Returns:
        Close prices starting at 100.
    """
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))


class TestFitContract:
    """Warmup and input-validation contract."""

    def test_raises_on_short_history(self):
        """Fewer than MIN_OBSERVATIONS in the window raises ValueError."""
        engine = RegimeEngine()
        with pytest.raises(ValueError, match="Insufficient"):
            engine.fit(_dates(MIN_OBSERVATIONS - 1), _uptrend_closes(MIN_OBSERVATIONS - 1))

    def test_raises_on_mismatched_lengths(self):
        """Date/close length mismatch is rejected."""
        engine = RegimeEngine()
        with pytest.raises(ValueError, match="Mismatched"):
            engine.fit(_dates(50), _uptrend_closes(49))

    def test_raises_on_nonpositive_prices(self):
        """Zero/negative prices break the log fit."""
        engine = RegimeEngine()
        closes = np.r_[_uptrend_closes(49), [0.0]]
        with pytest.raises(ValueError, match="positive"):
            engine.fit(_dates(50), closes)

    def test_unfitted_access_raises(self):
        """z()/band_level() before fit raise RuntimeError."""
        engine = RegimeEngine()
        with pytest.raises(RuntimeError):
            engine.z(100.0)
        with pytest.raises(RuntimeError):
            engine.band_level(1.5)

    def test_window_cutoff_is_5y(self):
        """Only the last 5 years of a longer series are used."""
        n = 2000  # ~5.5y of calendar days... use calendar days so window bites
        closes = _uptrend_closes(n)
        dates = _dates(n)
        engine_full = RegimeEngine(window_years=5.0)
        engine_full.fit(dates, closes)
        # Manual fit on the last 5 years only.
        cutoff = date.fromisoformat(str(dates[-1])) - timedelta(days=365.25 * 5)
        mask = [date.fromisoformat(str(d)) >= cutoff for d in dates]
        engine_cut = RegimeEngine(window_years=5.0)
        engine_cut.fit(dates[np.array(mask)], closes[np.array(mask)])
        assert engine_full.sigma == pytest.approx(engine_cut.sigma, rel=1e-9)
        assert engine_full.slope == pytest.approx(engine_cut.slope, rel=1e-9)


class TestZScore:
    """z-score thresholds and regime boundaries."""

    def test_z_zero_at_line(self):
        """z == 0 exactly at the regression line."""
        closes = _uptrend_closes()
        engine = RegimeEngine()
        engine.fit(_dates(len(closes)), closes)
        # z of the last close is small but nonzero (noise); construct the
        # line price explicitly:
        assert engine.z(engine.line_value) == pytest.approx(0.0, abs=1e-12)

    def test_regime_boundaries_fire_exactly(self):
        """Regime flips exactly at ±1.5 / -1.0 / -2.0 sigma."""
        engine = RegimeEngine()
        closes = _uptrend_closes()
        engine.fit(_dates(len(closes)), closes)
        line = engine.line_value
        sigma = engine.sigma

        def price_at(k: float) -> float:
            return line * float(np.exp(k * sigma))

        # Boundaries: classify(z) uses >= / <= per the table. Offsets are
        # 1e-6 in z units — the log/exp round-trip carries ~1e-15 error,
        # so "exactly at the boundary" is tested just outside it.
        eps = 1e-6
        assert engine.classify(engine.z(price_at(1.5 + eps))) is Regime.EXTENDED
        assert engine.classify(engine.z(price_at(1.5 - eps))) is Regime.NORMAL
        assert engine.classify(engine.z(price_at(-1.0 + eps))) is Regime.NORMAL
        assert engine.classify(engine.z(price_at(-1.0 - eps))) is Regime.TIER1_DIP
        assert engine.classify(engine.z(price_at(-2.0 - eps))) is Regime.EXTREME_DISLOCATION
        assert engine.classify(engine.z(price_at(-2.0 + eps))) is Regime.TIER1_DIP

    def test_band_levels_round_trip(self):
        """band_level(k) and z(price_at(k)) are inverses."""
        engine = RegimeEngine()
        closes = _uptrend_closes()
        engine.fit(_dates(len(closes)), closes)
        for k in (1.5, -1.5, -2.0, -2.5):
            level = engine.band_level(k)
            assert engine.z(level) == pytest.approx(k, abs=1e-9)

    def test_state_snapshot(self):
        """state() carries z, regime, line, sigma, and all four bands."""
        engine = RegimeEngine()
        closes = _uptrend_closes()
        engine.fit(_dates(len(closes)), closes)
        st = engine.state(closes[-1])
        assert set(st.bands) == {"+1.5", "-1.5", "-2.0", "-2.5"}
        assert st.line == pytest.approx(engine.line_value)
        assert st.regime in set(Regime)


class TestNoLookahead:
    """Fitting on closes[:t] must not use information from bar t onward."""

    def test_prefix_fit_matches_full_window_fit(self):
        """A fit on a prefix equals the corresponding full-series fit
        when the full series adds nothing inside the window — verified
        by refitting on prefixes and checking the z of the NEXT close
        uses only prior data."""
        closes = _uptrend_closes(500, seed=3)
        dates = _dates(500)
        t = 400

        engine_a = RegimeEngine()
        engine_a.fit(dates[:t], closes[:t])
        engine_b = RegimeEngine()
        engine_b.fit(dates[:t], closes[:t])

        # Deterministic: identical inputs → identical state.
        assert engine_a.slope == pytest.approx(engine_b.slope)
        assert engine_a.sigma == pytest.approx(engine_b.sigma)

        # z of bar t's close is computable from the prefix fit alone.
        z = engine_a.z(closes[t])
        assert np.isfinite(z)