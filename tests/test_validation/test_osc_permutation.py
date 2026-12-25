"""Tests for the turtle_rev oscillator permutation harness.

Covers: block-bootstrap shape/determinism/validation, and the pool worker
(anchored synthetic path -> metrics dict) end-to-end on a temp CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation.osc_permutation import (
    BARS_PER_BLOCK,
    REALISTIC_KWARGS,
    _worker,
    bootstrap_5m_returns,
)


def _make_close(n: int = 3000, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, 0.002, n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    # Business-hour-ish 5m index spanning ~11 trading days (daily ADX warmup).
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="5min",
                        tz="America/New_York")
    return pd.Series(closes, index=idx)


def test_bootstrap_5m_returns_shape_and_length():
    close = _make_close()
    paths = bootstrap_5m_returns(close, n_paths=3, block_size=BARS_PER_BLOCK, seed=1)
    assert len(paths) == 3
    for p in paths:
        assert len(p) == len(close) - 1


def test_bootstrap_5m_returns_deterministic_and_seeded():
    close = _make_close()
    p1 = bootstrap_5m_returns(close, n_paths=2, block_size=BARS_PER_BLOCK, seed=7)
    p2 = bootstrap_5m_returns(close, n_paths=2, block_size=BARS_PER_BLOCK, seed=7)
    p3 = bootstrap_5m_returns(close, n_paths=2, block_size=BARS_PER_BLOCK, seed=8)
    for a, b in zip(p1, p2):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(p1[0], p3[0])


def test_bootstrap_5m_returns_zero_drift_mean_subtracts_pool():
    """The zero-drift null resamples from mean-subtracted returns: a path
    built from whole blocks of a constant-return series is exactly zero."""
    n = 500
    flat_rets = np.full(n - 1, 0.01)  # constant drift -> zero-drift pool = 0
    close = pd.Series(100.0 * np.exp(np.cumsum(np.concatenate([[0.0], flat_rets]))))
    paths = bootstrap_5m_returns(close, n_paths=1, block_size=50, seed=3,
                                 drift_mode="zero")
    np.testing.assert_allclose(paths[0], 0.0, atol=1e-12)
    # preserve mode keeps the drift
    paths_p = bootstrap_5m_returns(close, n_paths=1, block_size=50, seed=3,
                                   drift_mode="preserve")
    np.testing.assert_allclose(paths_p[0], 0.01, atol=1e-12)


def test_bootstrap_5m_returns_validates_inputs():
    close = _make_close()
    with pytest.raises(ValueError, match="drift_mode"):
        bootstrap_5m_returns(close, n_paths=1, block_size=50, seed=1,
                             drift_mode="bogus")
    with pytest.raises(ValueError, match="block_size"):
        bootstrap_5m_returns(close, n_paths=1, block_size=0, seed=1)
    with pytest.raises(ValueError, match="block_size"):
        bootstrap_5m_returns(close, n_paths=1, block_size=len(close), seed=1)


def test_worker_anchored_path_metrics(tmp_path):
    """The pool worker anchors at the real first close and returns a metrics
    dict whose pls length matches n_trades."""
    csv = tmp_path / "TEST_5m_ext.csv"
    n = 12000  # ~42 sessions: feature warmup + daily ADX(14) both converge
    close = _make_close(n=n)
    frame = pd.DataFrame({
        "Datetime": close.index.strftime("%Y-%m-%d %H:%M:%S%z"),
        "Open": close, "High": close * 1.001, "Low": close * 0.999,
        "Close": close, "Volume": 1000,
    })
    frame.to_csv(csv, index=False)

    rng = np.random.default_rng(11)
    returns = rng.normal(0.0, 0.002, n - 1)
    m = _worker((0, "TEST", str(csv), returns, dict(REALISTIC_KWARGS)))
    assert m["ticker"] == "TEST" and m["path_idx"] == 0
    assert set(m) >= {"n_trades", "pf", "pnl", "max_dd_pct", "pls"}
    assert len(m["pls"]) == m["n_trades"]
