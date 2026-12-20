"""Tests for synthetic OHLC expansion of bootstrap paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.permutation import synthesize_ohlcv


def _frame_inputs(n: int = 100):
    """Deterministic closes + business-day index.

    Args:
        n: Number of bars.

    Returns:
        (closes, index) tuple.
    """
    rng = np.random.default_rng(0)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    index = pd.bdate_range("2020-01-01", periods=n)
    return closes, index


class TestSynthesizeOhlcv:
    def test_ohl_invariants(self):
        """High ≥ max(Open, Close) and Low ≤ min(Open, Close) always."""
        closes, index = _frame_inputs()
        frame = synthesize_ohlcv(closes, index, daily_sigma=0.02, seed=7)
        assert (frame["High"] >= np.maximum(frame["Open"], frame["Close"])).all()
        assert (frame["Low"] <= np.minimum(frame["Open"], frame["Close"])).all()
        assert (frame["High"] >= frame["Low"]).all()

    def test_open_is_prev_close(self):
        """No overnight gaps: Open[i] == Close[i-1], Open[0] == Close[0]."""
        closes, index = _frame_inputs()
        frame = synthesize_ohlcv(closes, index, daily_sigma=0.02, seed=7)
        np.testing.assert_allclose(frame["Open"].to_numpy()[1:], closes[:-1])
        assert frame["Open"].iloc[0] == closes[0]

    def test_closes_preserved(self):
        """Synthesized Close column equals the input path exactly."""
        closes, index = _frame_inputs()
        frame = synthesize_ohlcv(closes, index, daily_sigma=0.02, seed=7)
        np.testing.assert_array_equal(frame["Close"].to_numpy(), closes)

    def test_no_nan(self):
        """No NaN/inf in any column."""
        closes, index = _frame_inputs()
        frame = synthesize_ohlcv(closes, index, daily_sigma=0.02, seed=7)
        assert np.isfinite(frame[["Open", "High", "Low", "Close"]].to_numpy()).all()

    def test_seed_reproducibility(self):
        """Same seed → identical High/Low noise."""
        closes, index = _frame_inputs()
        a = synthesize_ohlcv(closes, index, 0.02, seed=11)
        b = synthesize_ohlcv(closes, index, 0.02, seed=11)
        c = synthesize_ohlcv(closes, index, 0.02, seed=12)
        pd.testing.assert_frame_equal(a, b)
        assert not a["High"].equals(c["High"])

    def test_engine_frame_contract(self):
        """Output satisfies the engine's required columns/index."""
        closes, index = _frame_inputs()
        frame = synthesize_ohlcv(closes, index, 0.02, seed=7)
        assert {"Open", "High", "Low", "Close", "Volume"}.issubset(frame.columns)
        assert isinstance(frame.index, pd.DatetimeIndex)

    def test_length_mismatch_raises(self):
        """Mismatched closes/index lengths raise ValueError."""
        closes, _ = _frame_inputs(50)
        short_index = pd.bdate_range("2020-01-01", periods=49)
        with pytest.raises(ValueError):
            synthesize_ohlcv(closes, short_index, 0.02, seed=7)