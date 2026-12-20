"""Unit tests for the log-price regression bands strategy with trend gate."""

from __future__ import annotations

import numpy as np
import pytest

from src.signals.base import Action
from src.signals.log_regression_bands import LogRegressionBandsStrategy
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


def _technical(close: np.ndarray, start: str = "2010-01-01") -> Technical:
    """Wrap a close array in a Technical with business-day dates.

    Args:
        close: Close prices.
        start: First date (YYYY-MM-DD); subsequent bars are calendar days.

    Returns:
        Technical instance with raw dates/close attached.
    """
    from datetime import date, timedelta

    start_d = date.fromisoformat(start)
    dates = np.array([(start_d + timedelta(days=i)).isoformat() for i in range(len(close))])
    raw = TechnicalRaw(ticker="TEST", dates=dates, close=np.asarray(close, dtype=float))
    return Technical(
        ticker="TEST",
        raw=raw,
        moving_averages=MovingAverages(),
        adx=ADX(),
        atr=ATR(),
        bollinger_bands=BollingerBands(),
        pivot_points=PivotPoints(),
        window_stats=WindowStats(),
    )


def test_log_space_fit_noiseless():
    """Noiseless exponential growth recovers slope/intercept, sigma ~ 0."""
    n = 400
    t = np.arange(n, dtype=float)
    true_slope, true_intercept = 0.001, 3.0
    close = np.exp(true_intercept + true_slope * t)

    strategy = LogRegressionBandsStrategy()
    strategy.fit(_technical(close))

    assert strategy.slope == pytest.approx(true_slope, abs=1e-9)
    assert strategy.intercept == pytest.approx(true_intercept, abs=1e-9)
    assert strategy.sigma == pytest.approx(0.0, abs=1e-9)
    # Price-space line at latest date equals the true price.
    assert strategy.line_value == pytest.approx(close[-1], rel=1e-9)


def test_bands_are_price_space_exp_conversions():
    """Band levels equal exp(log_line -+ k*sigma) of the fitted window."""
    rng = np.random.default_rng(1)
    n = 500
    t = np.arange(n, dtype=float)
    close = np.exp(4.0 + 0.0005 * t + rng.normal(0, 0.02, n))

    strategy = LogRegressionBandsStrategy(buy_below_sigma=2.0, sell_above_sigma=1.5)
    strategy.fit(_technical(close))

    # Recompute expected values independently.
    y = np.log(close)
    slope, intercept = np.polyfit(t, y, deg=1)
    sigma = float(np.std(y - (slope * t + intercept), ddof=1))
    log_line = slope * t[-1] + intercept

    assert strategy.sigma == pytest.approx(sigma, rel=1e-9)
    assert strategy.lower_buy == pytest.approx(np.exp(log_line - 2.0 * sigma), rel=1e-9)
    assert strategy.upper_sell == pytest.approx(np.exp(log_line + 1.5 * sigma), rel=1e-9)


def _downtrend_close() -> np.ndarray:
    """Flat-then-crash series: net negative slope, price far below line."""
    n = 300
    close = np.full(n, 100.0)
    close[250:] = np.linspace(100.0, 50.0, n - 250)
    return close


def test_trend_gate_blocks_entry_on_downtrend():
    """Negative slope + price far below band -> SELL, never BUY."""
    strategy = LogRegressionBandsStrategy(trend_gate=True)
    strategy.fit(_technical(_downtrend_close()))

    assert strategy.slope < 0
    # Price is deeply below the lower band, but the gate overrides.
    assert strategy.lower_buy > 50.0
    assert strategy.predict(50.0) == Action.SELL


def test_trend_gate_disabled_allows_cheap_buy():
    """Same series with trend_gate=False -> BUY (band logic only).

    The EMA reclaim gate is disabled here too: mid-crash the price sits
    below its EMA10, which is exactly what that gate is for (covered
    separately below).
    """
    strategy = LogRegressionBandsStrategy(
        trend_gate=False, require_ema_reclaim=False
    )
    strategy.fit(_technical(_downtrend_close()))

    assert strategy.predict(50.0) == Action.BUY


def test_trend_gate_forces_exit_when_slope_flips():
    """Position held in an uptrend exits (SELL) once the slope turns negative."""
    n = 400
    t = np.arange(n, dtype=float)
    up = np.exp(4.0 + 0.001 * t)
    down_close = _downtrend_close()

    strategy = LogRegressionBandsStrategy(trend_gate=True)

    # Fitted on the uptrend: mid-band price is HOLD.
    strategy.fit(_technical(up))
    mid_price = float(np.exp(strategy.line[-1]))
    assert strategy.slope > 0
    assert strategy.predict(mid_price) == Action.HOLD

    # Refit on the downtrend: same price now triggers the exit gate.
    strategy.fit(_technical(down_close))
    assert strategy.slope < 0
    assert strategy.predict(mid_price) == Action.SELL


def test_thresholds_map_to_actions():
    """Prices around the (noiseless) line map to BUY / HOLD / SELL."""
    n = 100
    t = np.arange(n, dtype=float)
    close = np.exp(4.0 + 0.001 * t)  # sigma ~ 0 -> bands collapse onto line

    strategy = LogRegressionBandsStrategy()
    strategy.fit(_technical(close))
    line = strategy.line_value

    assert strategy.predict(line * 0.999) == Action.BUY
    assert strategy.predict(line) == Action.HOLD
    assert strategy.predict(line * 1.001) == Action.SELL


def test_predict_before_fit_raises():
    """predict() and band accessors require a prior fit()."""
    strategy = LogRegressionBandsStrategy()
    with pytest.raises(RuntimeError):
        strategy.predict(100.0)
    with pytest.raises(RuntimeError):
        _ = strategy.line_value


def test_insufficient_data_raises():
    """Fewer than MIN_OBSERVATIONS in the window raises ValueError."""
    strategy = LogRegressionBandsStrategy()
    with pytest.raises(ValueError, match="Insufficient data"):
        strategy.fit(_technical(np.full(10, 100.0)))


def test_bands_snapshot_keys():
    """Snapshot exposes price-space bands and log-space sigma/slope."""
    n = 100
    t = np.arange(n, dtype=float)
    close = np.exp(4.0 + 0.001 * t)

    strategy = LogRegressionBandsStrategy()
    strategy.fit(_technical(close))
    snap = strategy.bands_snapshot()

    assert set(snap) == {
        "line", "sigma", "slope", "lower_buy", "upper_sell", "ema",
    }
    assert snap["line"] == pytest.approx(strategy.line_value)
    assert snap["lower_buy"] <= snap["line"] <= snap["upper_sell"]


# --- EMA-10 reclaim gate (v3) ---


def test_ema_gate_blocks_mid_crash_entry():
    """Price below band but below EMA10 -> HOLD, not BUY."""
    strategy = LogRegressionBandsStrategy(require_ema_reclaim=True)
    strategy.fit(_technical(_uptrend_with_crash()))
    assert strategy.slope > 0  # trend gate inactive; band/EMA logic in play

    # A price below the buy band AND below the lagging EMA.
    price = min(strategy.lower_buy, strategy.ema_latest) * 0.99
    assert price <= strategy.lower_buy
    assert price < strategy.ema_latest
    assert strategy.predict(price) == Action.HOLD


def test_ema_gate_allows_reclaim_entry():
    """Price below band but above EMA10 -> BUY (crash has paused)."""
    strategy = LogRegressionBandsStrategy(require_ema_reclaim=True)
    strategy.fit(_technical(_uptrend_with_crash()))

    # Reclaim window: EMA lags below the lower band after the bounce,
    # so a price between them is cheap AND stabilized.
    assert strategy.ema_latest < strategy.lower_buy, (
        "test series must produce ema < lower_buy for a reclaim window"
    )
    price = (strategy.ema_latest + strategy.lower_buy) / 2
    assert strategy.predict(price) == Action.BUY


def test_ema_gate_disabled_restores_v2_behavior():
    """require_ema_reclaim=False -> band logic alone decides."""
    tech = _technical(_uptrend_with_crash())

    gated = LogRegressionBandsStrategy(require_ema_reclaim=True)
    gated.fit(tech)
    ungated = LogRegressionBandsStrategy(require_ema_reclaim=False)
    ungated.fit(tech)

    price = min(gated.lower_buy, gated.ema_latest) * 0.99
    assert gated.predict(price) == Action.HOLD
    assert ungated.predict(price) == Action.BUY


def test_band_level_returns_price_space_levels():
    """band_level(k) == exp(log_line + k*sigma) at the latest window bar."""
    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n, dtype=float)
    close = np.exp(4.0 + 0.0005 * t + rng.normal(0, 0.02, n))

    strategy = LogRegressionBandsStrategy()
    strategy.fit(_technical(close))

    y = np.log(close)
    slope, intercept = np.polyfit(t, y, deg=1)
    sigma = float(np.std(y - (slope * t + intercept), ddof=1))
    log_line = slope * t[-1] + intercept

    assert strategy.band_level(1.5) == pytest.approx(
        np.exp(log_line + 1.5 * sigma), rel=1e-9)
    assert strategy.band_level(2.0) == pytest.approx(
        np.exp(log_line + 2.0 * sigma), rel=1e-9)


def test_ema_recursive_value():
    """_ema matches pandas ewm(span=10) on the same series."""
    import pandas as pd

    rng = np.random.default_rng(4)
    close = 100.0 + np.cumsum(rng.normal(0, 1, 200))
    expected = float(pd.Series(close).ewm(span=10).mean().iloc[-1])
    assert LogRegressionBandsStrategy._ema(close, span=10) == pytest.approx(
        expected, rel=1e-9)


def _uptrend_with_crash() -> np.ndarray:
    """Long uptrend, sharp 20-bar crash, 3-bar bounce.

    Produces: positive slope, wide σ, and a price that is below the
    lower band but above the lagging EMA10 after the bounce... or at
    least below EMA mid-crash for gate-blocking tests.
    """
    up = np.exp(np.linspace(np.log(100.0), np.log(200.0), 250))
    crash = np.linspace(200.0, 140.0, 20)
    bounce = np.linspace(140.0, 155.0, 3)
    return np.concatenate([up, crash, bounce])

# --- Dynamic stop loss (stop_below_sigma → SELL_ALL) ---


def _noiseless_uptrend_close(n: int = 400) -> np.ndarray:
    """Noiseless exponential growth (σ ≈ 0 → bands collapse onto line)."""
    t = np.arange(n, dtype=float)
    return np.exp(3.0 + 0.001 * t)


def test_stop_below_sigma_emits_sell_all():
    """Price at/below line − k·σ → SELL_ALL (hard exit).

    With a noiseless fit σ ≈ 0, so the stop level sits on the line: a
    price just below it would normally be a BUY (lower band = line),
    but the stop takes precedence.
    """
    close = _noiseless_uptrend_close()
    strategy = LogRegressionBandsStrategy(
        stop_below_sigma=4.0, require_ema_reclaim=False
    )
    strategy.fit(_technical(close))

    line = strategy.line_value
    assert strategy.predict(line * 0.99) == Action.SELL_ALL


def test_stop_overrides_trend_gate():
    """The stop (SELL_ALL) beats the trend gate (SELL) when both apply."""
    down = _downtrend_close()
    strategy = LogRegressionBandsStrategy(
        trend_gate=True, stop_below_sigma=4.0, require_ema_reclaim=False
    )
    strategy.fit(_technical(down))

    assert strategy.slope < 0
    # 50.0 is far below any band — the stop fires first.
    assert strategy.predict(50.0) == Action.SELL_ALL


def test_no_stop_by_default():
    """Without stop_below_sigma, deep dips keep the normal band logic."""
    close = _noiseless_uptrend_close()
    strategy = LogRegressionBandsStrategy(require_ema_reclaim=False)
    strategy.fit(_technical(close))

    line = strategy.line_value
    assert strategy.predict(line * 0.99) == Action.BUY


def test_stop_level_property_and_guard():
    """stop_level exposes the price-space level; unset stop raises."""
    close = _noiseless_uptrend_close()
    stopped = LogRegressionBandsStrategy(stop_below_sigma=4.0)
    stopped.fit(_technical(close))
    assert stopped.stop_level > 0

    unstopped = LogRegressionBandsStrategy()
    unstopped.fit(_technical(close))
    with pytest.raises(RuntimeError):
        _ = unstopped.stop_level
