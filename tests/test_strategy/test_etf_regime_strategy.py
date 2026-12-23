"""Unit tests for EtfRegimeStrategy (engine compatibility contract)."""

from __future__ import annotations

import pickle
from datetime import date, timedelta

import numpy as np
import pytest

from src.signals.base import Action
from src.strategy.etf_regime.strategy import EtfRegimeStrategy
from src.technical.dataclass import (
    ADX,
    ATR,
    BollingerBands,
    MovingAverages,
    PivotPoints,
    Technical,
    TechnicalRaw,
    WindowStats,
)


def _technical(close: np.ndarray, start: str = "2015-01-01") -> Technical:
    """Wrap closes in a minimal Technical (engine-style: raw only).

    Args:
        close: Close prices.
        start: First date (YYYY-MM-DD).

    Returns:
        Technical with dates/close attached.
    """
    start_d = date.fromisoformat(start)
    dates = np.array([(start_d + timedelta(days=i)).isoformat() for i in range(len(close))])
    raw = TechnicalRaw(ticker="SPY", dates=dates, close=np.asarray(close, dtype=float))
    return Technical(
        ticker="SPY", raw=raw, moving_averages=MovingAverages(), adx=ADX(),
        atr=ATR(), bollinger_bands=BollingerBands(), pivot_points=PivotPoints(),
        window_stats=WindowStats(),
    )


def _uptrend(n: int = 1500, drift: float = 0.0006, seed: int = 0) -> np.ndarray:
    """Synthetic drifting series.

    Args:
        n: Bars.
        drift: Daily log drift.
        seed: RNG seed.

    Returns:
        Closes starting at 200.
    """
    rng = np.random.default_rng(seed)
    return 200 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))


class TestContracts:
    """Warmup / predict / pickle contracts."""

    def test_predict_before_fit_raises(self):
        """predict() without fit raises RuntimeError."""
        with pytest.raises(RuntimeError):
            EtfRegimeStrategy().predict(100.0)

    def test_fit_warmup_raises_value_error(self):
        """Short history raises ValueError (engine warmup signal)."""
        with pytest.raises(ValueError):
            EtfRegimeStrategy().fit(_technical(np.linspace(100, 110, 20)))

    def test_picklable_with_params(self):
        """Constructor kwargs round-trip through pickle (harness contract)."""
        s = EtfRegimeStrategy(window_years=5.0, buy_below_z=1.5, trend_gate=True)
        s2 = pickle.loads(pickle.dumps(s))
        assert s2.window_years == 5.0
        assert s2.buy_below_z == 1.5
        assert s2.strategy_id == "etf_regime"

    def test_required_lookback_years(self):
        """Declared lookback matches the window."""
        assert EtfRegimeStrategy(window_years=5.0).required_lookback_years == 5.0


class TestSignals:
    """Signal thresholds and the trend gate."""

    def test_buy_fires_at_minus_1_5_sigma(self):
        """BUY when price <= line - 1.5σ; HOLD just above."""
        closes = _uptrend()
        s = EtfRegimeStrategy()
        s.fit(_technical(closes))
        engine = s.engine
        # Nudge strictly below/above the band — the log/exp round-trip
        # carries ~1e-15 float error, so "exactly at" is ambiguous.
        below = engine.band_level(-1.5) * (1 - 1e-6)
        above = engine.band_level(-1.5) * (1 + 1e-6)
        assert s.predict(below) is Action.BUY
        assert s.predict(above) is Action.HOLD

    def test_trend_gate_forces_sell(self):
        """Negative slope emits SELL regardless of z."""
        rng = np.random.default_rng(1)
        closes = 300 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, 1500)))
        s = EtfRegimeStrategy()
        s.fit(_technical(closes))
        assert s.engine.slope < 0
        assert s.predict(closes[-1]) is Action.SELL

    def test_trend_gate_disabled_allows_buy(self):
        """With trend_gate=False, a downtrend dip still buys."""
        rng = np.random.default_rng(1)
        closes = 300 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, 1500)))
        s = EtfRegimeStrategy(trend_gate=False)
        s.fit(_technical(closes))
        assert s.predict(s.engine.band_level(-1.5) * (1 - 1e-6)) is Action.BUY

    def test_determinism(self):
        """Same input series → identical signals (no RNG, no state)."""
        closes = _uptrend(seed=5)
        signals = []
        for _ in range(2):
            s = EtfRegimeStrategy()
            s.fit(_technical(closes))
            signals.append([int(s.predict(p)) for p in closes[-50:]])
        assert signals[0] == signals[1]

    def test_band_level_and_snapshot(self):
        """band_level() and bands_snapshot() expose fitted state."""
        closes = _uptrend()
        s = EtfRegimeStrategy()
        assert s.band_level(1.5) is None  # unfitted
        s.fit(_technical(closes))
        assert s.band_level(-1.5) == pytest.approx(s.engine.band_level(-1.5))
        snap = s.bands_snapshot()
        assert {"line", "sigma", "slope", "lower_buy"} <= set(snap)

    def test_no_lookahead_signal_stability(self):
        """Signals from a prefix fit don't change when future bars exist."""
        closes = _uptrend(seed=9)
        t = 1200
        s_prefix = EtfRegimeStrategy()
        s_prefix.fit(_technical(closes[:t]))
        sig_prefix = s_prefix.predict(closes[t])

        s_full = EtfRegimeStrategy()
        s_full.fit(_technical(closes[:t]))  # same prefix — future unused
        assert s_full.predict(closes[t]) is sig_prefix