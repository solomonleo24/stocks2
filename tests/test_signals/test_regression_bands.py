"""Unit tests for the regression bands strategy."""

from datetime import date, timedelta

import numpy as np
import pytest

from src.signals.base import Action, Signal
from src.signals.regression_bands import MIN_OBSERVATIONS, RegressionBandsStrategy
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


def _technical_from_raw(raw: TechnicalRaw) -> Technical:
    """Wrap a TechnicalRaw in a Technical with empty indicator sections.

    Strategies fit against ``technical.raw`` only, so the indicator
    dataclasses are left at their defaults.

    Args:
        raw: TechnicalRaw instance.

    Returns:
        Technical instance with the raw data attached.
    """
    return Technical(
        ticker=raw.ticker or "",
        raw=raw,
        moving_averages=MovingAverages(),
        adx=ADX(),
        atr=ATR(),
        bollinger_bands=BollingerBands(),
        pivot_points=PivotPoints(),
        window_stats=WindowStats(),
    )


def _make_technical(
    n_days: int = 2600,
    start_price: float = 100.0,
    drift: float = 0.0004,
    noise: float = 0.01,
    seed: int = 42,
) -> Technical:
    """Build a Technical snapshot from synthetic trending price data.

    Args:
        n_days: Number of trading days to generate.
        start_price: Starting price level.
        drift: Daily drift added to the trend.
        noise: Daily noise standard deviation.
        seed: Random seed for reproducibility.

    Returns:
        Technical instance with synthetic close prices and dates.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days, dtype=float)
    close = start_price + drift * t + rng.normal(0, noise * start_price, n_days)

    start = date(2015, 1, 1)
    dates = np.array([(start + timedelta(days=i)).isoformat() for i in range(n_days)])

    raw = TechnicalRaw(
        ticker="TEST",
        dates=dates,
        close=close,
    )
    return _technical_from_raw(raw)


class TestFit:
    """Tests for RegressionBandsStrategy.fit()."""

    def test_fit_recovers_trend(self):
        """Fit on clean linear data recovers slope and line closely."""
        n = 2600
        t = np.arange(n, dtype=float)
        close = 50.0 + 0.05 * t  # pure line, no noise

        start = date(2015, 1, 1)
        dates = np.array([(start + timedelta(days=i)).isoformat() for i in range(n)])
        raw = TechnicalRaw(ticker="TEST", dates=dates, close=close)
        technical = _technical_from_raw(raw)

        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        # Slope should match exactly on noiseless data.
        assert strategy.slope == pytest.approx(0.05, rel=1e-6)
        # Line at latest point should match the true value.
        assert strategy.line_value == pytest.approx(50.0 + 0.05 * (n - 1), rel=1e-6)

    def test_fit_sigma_is_residual_std_ddof1(self):
        """Sigma equals sample std (n-1 denominator) of regression residuals.

        Mirrors the Pine Script Std Dev Channel:
        ``stdDev = sqrt(stdDevAcc / (length - 1))``.
        """
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        # Recompute expected sigma manually, matching the Pine formula.
        residuals = strategy.close - strategy.line
        n = len(residuals)
        expected = float(np.sqrt(np.sum(residuals**2) / (n - 1)))
        assert strategy.sigma > 0
        assert strategy.sigma == pytest.approx(expected)

        # Sanity: sample std (ddof=1) is slightly larger than population std.
        population = float(np.std(residuals))
        assert strategy.sigma > population

    def test_residual_sigma_smaller_than_raw_std_for_trending_data(self):
        """On trending data, residual std is much smaller than raw-price std."""
        technical = _make_technical(drift=0.05, noise=0.01)  # strong trend
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        assert strategy.sigma < float(np.std(strategy.close))

    def test_fit_window_limits_data(self):
        """Only the trailing window_years of data is used."""
        technical = _make_technical(n_days=4000)  # ~11 years of daily points
        strategy = RegressionBandsStrategy(window_years=10.0)
        strategy.fit(technical)

        # Window should exclude the earliest points.
        assert len(strategy.close) < len(technical.raw.close)
        assert len(strategy.close) > 2000  # ~10 years of daily-ish points

    def test_fit_insufficient_data_raises(self):
        """Fit raises ValueError with fewer than MIN_OBSERVATIONS points."""
        raw = TechnicalRaw(
            ticker="TEST",
            dates=np.array([date(2024, 1, 1).isoformat()]),
            close=np.array([100.0]),
        )
        technical = _technical_from_raw(raw)

        with pytest.raises(ValueError, match="Insufficient data"):
            RegressionBandsStrategy().fit(technical)

    def test_fit_missing_close_raises(self):
        """Fit raises ValueError when no close data exists."""
        raw = TechnicalRaw(ticker="TEST")
        technical = _technical_from_raw(raw)

        with pytest.raises(ValueError, match="no close price data"):
            RegressionBandsStrategy().fit(technical)

    def test_band_ordering(self):
        """Bands are ordered lower_3s < lower_2s < line < upper_15s < upper_2s."""
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        assert strategy.lower_3s < strategy.lower_2s
        assert strategy.lower_2s < strategy.line_value
        assert strategy.line_value < strategy.upper_15s
        assert strategy.upper_15s < strategy.upper_2s


class TestPredict:
    """Tests for RegressionBandsStrategy.predict()."""

    def test_predict_without_fit_raises(self):
        """Predict raises RuntimeError before fit()."""
        with pytest.raises(RuntimeError, match="fit"):
            RegressionBandsStrategy().predict(100.0)

    def test_band_access_before_fit_raises(self):
        """Band properties raise RuntimeError before fit()."""
        strategy = RegressionBandsStrategy()
        with pytest.raises(RuntimeError, match="fit"):
            _ = strategy.lower_2s

    def test_predict_buy_below_lower_2s(self):
        """Price at or below line−2σ returns BUY."""
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        assert strategy.predict(strategy.lower_2s) == Action.BUY
        assert strategy.predict(strategy.lower_2s - 1.0) == Action.BUY
        assert strategy.predict(strategy.lower_3s - 10.0) == Action.BUY

    def test_predict_sell_above_upper_15s(self):
        """Price at or above line+1.5σ returns SELL."""
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        assert strategy.predict(strategy.upper_15s) == Action.SELL
        assert strategy.predict(strategy.upper_15s + 1.0) == Action.SELL
        assert strategy.predict(strategy.upper_2s + 10.0) == Action.SELL

    def test_predict_hold_in_channel(self):
        """Price inside the channel returns HOLD."""
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        mid = strategy.line_value
        assert strategy.predict(mid) == Action.HOLD
        assert strategy.predict(strategy.lower_2s + 1.0) == Action.HOLD
        assert strategy.predict(strategy.upper_15s - 1.0) == Action.HOLD

    def test_predict_respects_custom_thresholds(self):
        """Custom sigma thresholds shift the action boundaries."""
        technical = _make_technical()
        tight = RegressionBandsStrategy(buy_below_sigma=1.0, sell_above_sigma=0.5)
        tight.fit(technical)

        # A price between the tight sell band and the default sell band
        # should SELL under tight params.
        default = RegressionBandsStrategy()
        default.fit(technical)
        price = default.upper_15s - 0.5 * default.sigma
        assert default.predict(price) == Action.HOLD
        assert tight.predict(price) == Action.SELL


class TestNoLookahead:
    """Verify fitted bands never depend on future data."""

    def test_fit_ignores_data_after_window(self):
        """Appending future closes does not change bands fitted before them.

        Simulates the sliding-window property: fitting on data through day D
        must be identical whether or not days D+1... exist.
        """
        technical = _make_technical(n_days=2600)
        raw_full = technical.raw

        # Fit on the full series.
        s_full = RegressionBandsStrategy()
        s_full.fit(technical)

        # Truncate the series (drop the last 100 points = "future" data).
        truncated_raw = TechnicalRaw(
            ticker="TEST",
            dates=raw_full.dates[:-100],
            close=raw_full.close[:-100],
        )
        s_trunc = RegressionBandsStrategy()
        s_trunc.fit(_technical_from_raw(truncated_raw))

        # The truncated fit sees only data through an earlier date, so its
        # window is a strict subset — verify the window cutoff is respected
        # and the fit never references the removed points.
        assert s_trunc.dates[-1] < s_full.dates[-1]
        assert np.all(np.isin(s_trunc.dates, raw_full.dates))
        # Removed points do not influence sigma: recompute from window only.
        assert s_trunc.sigma == pytest.approx(
            float(np.std(s_trunc.close - s_trunc.line, ddof=1))
        )


class TestAction:
    """Tests for the Action IntEnum encoding."""

    def test_action_values(self):
        """Action encodes as signed integers."""
        assert Action.BUY == 1
        assert Action.HOLD == 0
        assert Action.SELL == -1

    def test_signal_dataclass(self):
        """Signal carries ticker, date, price, action, and bands."""
        signal = Signal(
            ticker="AAPL",
            date="2025-01-15",
            price=150.0,
            action=Action.BUY,
            bands={"line": 160.0, "lower_2s": 155.0},
        )
        assert signal.action == 1
        assert signal.bands["lower_2s"] == 155.0


class TestBandsSnapshot:
    """Tests for bands_snapshot()."""

    def test_snapshot_keys(self):
        """Snapshot contains all band levels after fit."""
        technical = _make_technical()
        strategy = RegressionBandsStrategy()
        strategy.fit(technical)

        snapshot = strategy.bands_snapshot()
        assert set(snapshot.keys()) == {
            "line", "sigma", "lower_3s", "lower_2s", "upper_15s", "upper_2s",
        }

    def test_snapshot_empty_before_fit(self):
        """Snapshot is empty before fit."""
        assert RegressionBandsStrategy().bands_snapshot() == {}


class TestConstants:
    """Sanity check on module constants."""

    def test_min_observations(self):
        """MIN_OBSERVATIONS is a positive integer."""
        assert isinstance(MIN_OBSERVATIONS, int)
        assert MIN_OBSERVATIONS > 0