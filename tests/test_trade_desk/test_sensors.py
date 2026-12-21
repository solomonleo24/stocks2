"""Tests for the trade desk sensor layer (SetupSnapshot, registry)."""

import numpy as np
import pytest

from src.signals import sensors
from src.signals.base import Action, SetupSnapshot
from src.signals.log_regression_bands import LogRegressionBandsStrategy
from src.technical.dataclass import Technical, TechnicalRaw


def _make_technical(closes: list[float], start_year: int = 2019) -> Technical:
    """Build a Technical snapshot from synthetic daily closes.

    Args:
        closes: Synthetic close prices.
        start_year: First date's year (business-day spacing).

    Returns:
        Technical with dates/close populated.
    """
    dates = np.array(
        [f"2020-01-01"] * len(closes)  # placeholder, replaced below
    )
    # Simple sequential dates (fit uses calendar math; spacing ~1 day).
    from datetime import date, timedelta

    d = date(start_year, 1, 1)
    date_list = []
    for _ in closes:
        date_list.append(d.isoformat())
        d += timedelta(days=1)

    raw = TechnicalRaw(
        ticker="TEST",
        dates=np.array(date_list),
        close=np.array(closes, dtype=float),
    )
    return Technical.from_raw(raw)


def _uptrend_closes(n: int = 1200, start: float = 100.0, daily: float = 0.0005,
                    noise: float = 0.01) -> list[float]:
    """Generate a noisy uptrend series (n daily closes).

    A pure exponential has σ≈0, which makes z-scores meaningless; the
    seeded daily noise gives the fit realistic residual dispersion.
    """
    import random

    rng = random.Random(42)
    closes = [start]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + daily) * (1 + rng.gauss(0, noise)))
    return closes


class TestSnapshotMath:
    """SetupSnapshot values must match the strategy's fitted state."""

    def test_snapshot_matches_fitted_levels(self):
        closes = _uptrend_closes()
        strat = LogRegressionBandsStrategy(window_years=5.0)
        strat.fit(_make_technical(closes))

        price = closes[-1]
        snap = strat.snapshot("TEST", "2024-06-01", price)

        assert snap.sensor_id == "log_regression_bands"
        assert snap.ticker == "TEST"
        # At the last close of an uptrend fit, z is small.
        assert abs(snap.z_score) < 1.5
        assert snap.sigma > 0
        assert snap.slope > 0
        # Band ordering: lower_buy < line < upper_sell.
        assert snap.lower_buy < snap.line < snap.upper_sell
        # Targets are +1σ/+2σ above the line, above the line.
        assert snap.targets["+1σ"] > snap.line
        assert snap.targets["+2σ"] > snap.targets["+1σ"]

    def test_snapshot_z_score_manual(self):
        """z must equal (log(price) − log_line) / sigma exactly."""
        closes = _uptrend_closes()
        strat = LogRegressionBandsStrategy(window_years=5.0)
        strat.fit(_make_technical(closes))

        price = closes[-1] * 0.9
        snap = strat.snapshot("TEST", "2024-06-01", price)
        expected_z = (np.log(price) - np.log(strat.line_value)) / strat.sigma
        assert snap.z_score == pytest.approx(expected_z, rel=1e-9)

    def test_snapshot_ema_state_and_distance(self):
        closes = _uptrend_closes()
        strat = LogRegressionBandsStrategy(window_years=5.0)
        strat.fit(_make_technical(closes))

        price = closes[-1]
        snap = strat.snapshot("TEST", "2024-06-01", price)
        expected_ema_state = "above" if price > strat.ema_latest else "below"
        assert snap.ema_state == expected_ema_state
        expected_dist = (price - strat.lower_buy) / price
        assert snap.distance_to_trigger_pct == pytest.approx(expected_dist, rel=1e-9)

    def test_snapshot_deep_dip_is_buy(self):
        """A price 3σ below the line triggers BUY (v5: -2.5σ buy, EMA gate off)."""
        closes = _uptrend_closes()
        strat = LogRegressionBandsStrategy(
            window_years=5.0, require_ema_reclaim=False
        )
        strat.fit(_make_technical(closes))

        dip_price = closes[-1] * 0.6  # deep dip
        snap = strat.snapshot("TEST", "2024-06-01", dip_price)
        assert snap.action == Action.BUY
        assert snap.z_score < -2.0
        assert snap.distance_to_trigger_pct < 0  # below the buy trigger

    def test_snapshot_declining_trend_gates_sell(self):
        """Negative slope + trend gate → SELL regardless of cheapness."""
        closes = [200.0 * (1 - 0.001) ** i for i in range(1200)]
        strat = LogRegressionBandsStrategy(window_years=5.0)
        strat.fit(_make_technical(closes))

        snap = strat.snapshot("TEST", "2024-06-01", closes[-1])
        assert snap.action == Action.SELL
        assert snap.slope < 0

    def test_snapshot_unfitted_raises(self):
        strat = LogRegressionBandsStrategy()
        with pytest.raises(RuntimeError):
            strat.snapshot("TEST", "2024-06-01", 100.0)

    def test_snapshot_bad_price_raises(self):
        strat = LogRegressionBandsStrategy(window_years=5.0)
        strat.fit(_make_technical(_uptrend_closes()))
        with pytest.raises(ValueError):
            strat.snapshot("TEST", "2024-06-01", -5.0)


class TestSensorRegistry:
    """The registry hands out fresh v5-configured sensors by id."""

    def test_default_sensor_registered(self):
        assert "log_regression_bands" in sensors.list_ids()
        assert sensors.DEFAULT_SENSORS == ["log_regression_bands"]

    def test_get_returns_v5_frozen_config(self):
        s = sensors.get("log_regression_bands")
        assert isinstance(s, LogRegressionBandsStrategy)
        # Frozen v5 config (mirrors scripts/step_common.py FROZEN_SPEC).
        assert s.window_years == 5.0
        assert s.buy_below_sigma == 2.5
        assert s.sell_above_sigma == 2.0
        assert s.require_ema_reclaim is True
        assert s.stop_below_sigma is None

    def test_get_returns_fresh_instance(self):
        a = sensors.get("log_regression_bands")
        b = sensors.get("log_regression_bands")
        assert a is not b

    def test_unknown_sensor_raises(self):
        with pytest.raises(KeyError):
            sensors.get("does_not_exist")

    def test_register_duplicate_raises(self):
        with pytest.raises(ValueError):
            @sensors.register("log_regression_bands")
            def _dupe():
                return LogRegressionBandsStrategy()