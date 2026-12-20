"""Tests for block-bootstrap null construction."""

from __future__ import annotations

import numpy as np
import pytest

from src.validation.permutation import (
    block_bootstrap_paths,
    log_returns,
    prices_from_returns,
    synthetic_frame,
)
import numpy as _np
import pandas as _pd


def _returns(n: int = 500, seed: int = 0) -> np.ndarray:
    """Deterministic synthetic log returns.

    Args:
        n: Number of returns.
        seed: RNG seed.

    Returns:
        Array of daily log returns.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(0.0005, 0.02, n)


class TestLogReturns:
    def test_math(self):
        """Log returns match hand-computed values."""
        closes = np.array([100.0, 110.0, 99.0])
        expected = np.log(closes[1:] / closes[:-1])
        np.testing.assert_allclose(log_returns(closes), expected)

    def test_rejects_bad_input(self):
        """Fewer than 2 prices or non-positive prices raise."""
        with pytest.raises(ValueError):
            log_returns(np.array([100.0]))
        with pytest.raises(ValueError):
            log_returns(np.array([100.0, -5.0]))


class TestBlockBootstrap:
    def test_length_and_count(self):
        """Output shape matches (n_paths, len(returns))."""
        returns = _returns()
        paths = block_bootstrap_paths(returns, n_paths=7, block_size=20, seed=1)
        assert len(paths) == 7
        assert all(len(p) == len(returns) for p in paths)

    def test_seed_reproducibility(self):
        """Same seed produces identical paths; different seeds differ."""
        returns = _returns()
        a = block_bootstrap_paths(returns, 3, 20, seed=42)
        b = block_bootstrap_paths(returns, 3, 20, seed=42)
        c = block_bootstrap_paths(returns, 3, 20, seed=43)
        for pa, pb in zip(a, b):
            np.testing.assert_array_equal(pa, pb)
        assert not np.array_equal(a[0], c[0])

    def test_preserve_drift_mean(self):
        """Drift-preserving null keeps roughly the sample mean."""
        returns = _returns(n=2000, seed=2)
        paths = block_bootstrap_paths(returns, 50, 20, seed=3, drift_mode="preserve")
        means = [p.mean() for p in paths]
        # Block resampling has high variance in the mean; check the average
        # across paths stays near the original within bootstrap tolerance.
        assert abs(np.mean(means) - returns.mean()) < 0.002

    def test_zero_drift_centered(self):
        """Zero-drift null paths average ~zero mean."""
        returns = _returns(n=2000, seed=2)
        paths = block_bootstrap_paths(returns, 50, 20, seed=3, drift_mode="zero")
        grand_mean = np.mean([p.mean() for p in paths])
        # Expected value is zero; block resampling has sampling error.
        assert abs(grand_mean) < 1e-3

    def test_volatility_roughly_preserved(self):
        """Null paths keep roughly the input's dispersion."""
        returns = _returns(n=2000, seed=4)
        paths = block_bootstrap_paths(returns, 30, 20, seed=5)
        stds = [p.std() for p in paths]
        assert abs(np.mean(stds) - returns.std()) / returns.std() < 0.25

    def test_invalid_args(self):
        """Invalid block size / drift mode / empty input raise."""
        returns = _returns(100)
        with pytest.raises(ValueError):
            block_bootstrap_paths(returns, 3, 0, seed=1)
        with pytest.raises(ValueError):
            block_bootstrap_paths(returns, 3, 101, seed=1)
        with pytest.raises(ValueError):
            block_bootstrap_paths(returns, 3, 10, seed=1, drift_mode="bogus")
        with pytest.raises(ValueError):
            block_bootstrap_paths(np.array([]), 3, 5, seed=1)


class TestSyntheticFrame:
    def _frame(self, n: int = 300):
        rng = _np.random.default_rng(0)
        closes = 100.0 * _np.exp(_np.cumsum(rng.normal(0, 0.02, n)))
        index = _pd.bdate_range("2015-01-01", periods=n)
        return _pd.DataFrame(
            {"Open": closes, "High": closes, "Low": closes,
             "Close": closes, "Volume": 0},
            index=index,
        )

    def test_length_contract(self):
        """Path of len(frame)-1 returns yields a frame with len(frame) bars."""
        frame = self._frame()
        returns = log_returns(frame["Close"].to_numpy(float))
        assert len(returns) == len(frame) - 1
        out = synthetic_frame(returns, frame, seed=1)
        assert len(out) == len(frame)
        assert (out.index == frame.index).all()

    def test_anchored_at_first_close(self):
        """First synthetic close equals the real frame's first close."""
        frame = self._frame()
        returns = log_returns(frame["Close"].to_numpy(float))
        out = synthetic_frame(returns, frame, seed=1)
        assert out["Close"].iloc[0] == frame["Close"].iloc[0]


class TestPricesFromReturns:
    def test_round_trip(self):
        """prices → log_returns round-trips up to the start price."""
        closes = np.linspace(100, 200, 300)
        returns = log_returns(closes)
        rebuilt = prices_from_returns(returns, closes[0])
        np.testing.assert_allclose(rebuilt, closes[1:], rtol=1e-10)