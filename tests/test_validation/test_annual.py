"""Tests for the annual permutation harness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.annual import (
    build_permutation_frame,
    observed_frame,
    pool_returns,
    warmup_frame,
    year_bounds,
    year_metrics,
)


def _frame(n_years: int = 12, seed: int = 0) -> pd.DataFrame:
    """Deterministic multi-year daily frame ending mid-2026.

    Args:
        n_years: Years of business-day bars.
        seed: RNG seed for noise.

    Returns:
        OHLCV frame indexed 2014-01-01 onward.
    """
    rng = np.random.default_rng(seed)
    n = n_years * 252
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    index = pd.bdate_range("2014-01-01", periods=n)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.zeros(n),
        },
        index=index,
    )


class TestYearBounds:
    def test_bounds(self):
        """Year bounds are [Jan 1, next Jan 1)."""
        day0, day1 = year_bounds(2025)
        assert day0 == pd.Timestamp("2025-01-01")
        assert day1 == pd.Timestamp("2026-01-01")


class TestFrameSlicing:
    def test_warmup_length_and_end(self):
        """Warmup is exactly lookback_years ending before day 0."""
        frame = _frame()
        warm = warmup_frame(frame, 2025, lookback_years=10)
        assert warm.index.min() >= pd.Timestamp("2015-01-01")
        assert warm.index.max() < pd.Timestamp("2025-01-01")
        # ~10 calendar years of business days.
        assert 2400 < len(warm) < 2700

    def test_observed_frame_spans_warmup_plus_year(self):
        """Observed frame = warmup + the full test year."""
        frame = _frame()
        obs = observed_frame(frame, 2025, lookback_years=10)
        assert obs.index.min() >= pd.Timestamp("2015-01-01")
        assert obs.index.max() < pd.Timestamp("2026-01-01")
        assert len(obs) > len(warmup_frame(frame, 2025, 10))

    def test_pool_excludes_test_year(self):
        """Bootstrap pool contains only pre-day-0 returns."""
        frame = _frame()
        pool = pool_returns(frame, 2025)
        day0 = pd.Timestamp("2025-01-01")
        pre = frame[frame.index < day0]
        assert len(pool) == len(pre) - 1


class TestPermutationFrame:
    def test_structure_and_dates(self):
        """Hybrid frame = warmup bars + n_year business days, contiguous."""
        frame = _frame()
        warm = warmup_frame(frame, 2025, 10)
        pool = pool_returns(frame, 2025)
        hybrid = build_permutation_frame(warm, pool, 2025, n_window_bars=250, block_size=20, seed=7)
        assert len(hybrid) == len(warm) + 250
        # Synthetic year starts on the first business day of 2025.
        synth_part = hybrid.iloc[len(warm):]
        assert synth_part.index.min() >= pd.Timestamp("2025-01-01")
        # No gap: first synthetic open chains from the last warmup close.
        assert synth_part["Open"].iloc[0] == pytest.approx(float(warm["Close"].iloc[-1]) * np.exp(0) , rel=0.05)

    def test_seed_reproducibility(self):
        """Same seed → identical hybrid frames."""
        frame = _frame()
        warm = warmup_frame(frame, 2025, 10)
        pool = pool_returns(frame, 2025)
        a = build_permutation_frame(warm, pool, 2025, 250, 20, seed=7)
        b = build_permutation_frame(warm, pool, 2025, 250, 20, seed=7)
        c = build_permutation_frame(warm, pool, 2025, 250, 20, seed=8)
        pd.testing.assert_frame_equal(a, b)
        assert not a["Close"].equals(c["Close"])

    def test_prices_positive(self):
        """Synthetic closes stay positive."""
        frame = _frame()
        warm = warmup_frame(frame, 2025, 10)
        pool = pool_returns(frame, 2025)
        hybrid = build_permutation_frame(warm, pool, 2025, 250, 20, seed=3)
        assert (hybrid["Close"] > 0).all()
        assert np.isfinite(hybrid[["Open", "High", "Low", "Close"]].to_numpy()).all()


class TestYearMetrics:
    def _result_with_trades(self):
        """Build a fake BacktestResult-like object with year trades."""

        class FakeResult:
            def __init__(self):
                self.trades = pd.DataFrame(
                    {
                        "entry_time": pd.to_datetime(
                            ["2024-06-01", "2025-03-01", "2025-08-01", "2026-02-01"]
                        ),
                        "exit_time": pd.to_datetime(
                            ["2024-07-01", "2025-04-01", "2025-09-01", "2026-03-01"]
                        ),
                        "pl": [100.0, 200.0, -50.0, 300.0],
                    }
                )
                self.equity_curve = pd.Series([1.0, 2.0, 1.5], index=pd.date_range("2024-01-01", periods=3))

        return FakeResult()

    def test_filters_to_test_year(self):
        """Only trades entered within the test year are counted."""
        ym = year_metrics(self._result_with_trades(), 2025)
        assert ym.n_trades == 2
        # PF = 200 / 50 = 4.0
        assert ym.profit_factor == pytest.approx(4.0)
        assert ym.expectancy == pytest.approx(75.0)

    def test_no_trades(self):
        """Empty trade log → NaN PF, zero expectancy."""
        class Empty:
            trades = pd.DataFrame(columns=["entry_time", "exit_time", "pl"])
            equity_curve = pd.Series([1.0], index=pd.date_range("2024-01-01", periods=1))

        ym = year_metrics(Empty(), 2025)
        assert ym.n_trades == 0
        assert ym.profit_factor != ym.profit_factor  # NaN
        assert ym.expectancy == 0.0