"""Indicator ports: regime engine parity with the legacy RegimeEngine,
plus ATR/IBS math."""

from __future__ import annotations

import numpy as np
import pytest

from src.sandbox.indicators.atr import atr, ibs, true_range
from src.sandbox.indicators.regime import Regime, RegimeEngine, RegimeState


def _series(n: int = 1300, seed: int = 7):
    """Deterministic 5y-ish daily path with drift and noise."""
    rng = np.random.default_rng(seed)
    dates = np.busday_offset("2020-01-01", np.arange(n), roll="forward")
    dates = np.array([str(d) for d in dates])
    t = np.arange(n, dtype=float)
    log_p = 4.5 + 0.0002 * t + np.cumsum(rng.normal(0, 0.01, n))
    closes = np.exp(log_p)
    return dates, closes


def test_regime_parity_with_legacy_engine() -> None:
    """Sandbox port matches src.strategy.etf_regime.regime to the decimal."""
    from src.strategy.etf_regime.regime import RegimeEngine as LegacyEngine

    dates, closes = _series()
    legacy = LegacyEngine(window_years=5.0)
    legacy.fit(dates, closes)
    port = RegimeEngine(window_years=5.0)
    port.fit([str(d) for d in dates], closes)

    price = float(closes[-1]) * 0.9  # slightly below the line
    assert port.z(price) == pytest.approx(legacy.z(price), abs=1e-12)
    assert port.classify(port.z(price)) == legacy.classify(legacy.z(price))
    for k in (1.5, -1.0, -1.5, -2.0, -2.5):
        assert port.band_level(k) == pytest.approx(legacy.band_level(k), abs=1e-9)
    assert port.line_value == pytest.approx(legacy.line_value, abs=1e-9)
    assert port.slope == pytest.approx(legacy.slope, abs=1e-12)
    assert port.sigma == pytest.approx(legacy.sigma, abs=1e-12)


def test_regime_state_bands_and_classification() -> None:
    """State carries bands; extreme z classifies as dislocation."""
    dates, closes = _series()
    engine = RegimeEngine(window_years=5.0)
    engine.fit(list(dates), closes)
    price = float(closes[-1]) * 0.5  # deep below the line
    state = engine.state(price)
    assert isinstance(state, RegimeState)
    assert state.z < -2.5
    assert state.regime is Regime.EXTREME_DISLOCATION
    assert set(state.bands) == {"+1.5", "-1.0", "-1.5", "-2.0", "-2.5"}
    # Bands are ordered above the line downward.
    assert state.bands["+1.5"] > state.bands["-1.0"] > state.bands["-2.5"]


def test_regime_fit_requires_window_data() -> None:
    """Too few observations in the window raises."""
    engine = RegimeEngine(window_years=5.0)
    with pytest.raises(ValueError):
        engine.fit(["2024-01-01", "2024-01-02"], [100.0, 101.0])


def test_true_range_and_atr() -> None:
    """ATR hand calc on a three-bar example."""
    import pandas as pd

    # TRs (each vs the previous close): bar1 max(12-8,|12-10|,|8-10|)=4,
    # bar2 max(13-9,|13-12|,|9-12|)=4, bar3 max(11-7,|11-13|,|7-13|)=5.
    history = pd.DataFrame(
        {
            "High": [12.0, 13.0, 11.0],
            "Low": [8.0, 9.0, 7.0],
            "Close": [10.0, 12.0, 9.0],
        }
    )
    assert true_range(12.0, 8.0, 10.0) == 4.0
    # window=2 averages the last two TRs: (4 + 5) / 2.
    assert atr(history, window=2) == pytest.approx(4.5)
    assert atr(history, window=14) == 0.0  # not enough bars


def test_ibs() -> None:
    """IBS = (C − L)/(H − L) on the latest bar; 0.5 on a flat bar."""
    import pandas as pd

    history = pd.DataFrame({"High": [12.0], "Low": [8.0], "Close": [10.0]})
    assert ibs(history) == pytest.approx(0.5)
    history2 = pd.DataFrame({"High": [12.0], "Low": [8.0], "Close": [9.0]})
    assert ibs(history2) == pytest.approx(0.25)
    flat = pd.DataFrame({"High": [10.0], "Low": [10.0], "Close": [10.0]})
    assert ibs(flat) == 0.5