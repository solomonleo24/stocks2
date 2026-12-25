"""Tests for the RV floor pre-screen (rv20 series, trailing-percentile
verdict, row->series conversion)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.strategy.turtle.rv_floor import (
    _closes_from_rows,
    rv_floor_verdict,
    rv_series,
)


def _mk_closes(prices) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=len(prices), freq="D")
    return pd.Series(prices, index=idx, dtype=float)


# ---------------------------------------------------------------------------
# rv_series
# ---------------------------------------------------------------------------


class TestRvSeries:
    def test_constant_prices_zero_vol_after_warmup(self):
        rv = rv_series(_mk_closes([100.0] * 60))
        assert rv.iloc[:20].isna().all()          # warmup NaN
        assert rv.iloc[-1] == pytest.approx(0.0)  # dead tape -> zero vol

    def test_matches_rolling_std_of_log_returns(self):
        rng = np.random.default_rng(5)
        closes = _mk_closes(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200))))
        rv = rv_series(closes, window=20)
        lr = np.log(closes).diff()
        assert rv.iloc[-1] == pytest.approx(
            float(lr.iloc[-20:].std()) * np.sqrt(252.0), rel=1e-9)

    def test_window_param(self):
        closes = _mk_closes([100.0] * 60)
        assert rv_series(closes, window=5).notna().sum() == 60 - 5
        assert rv_series(closes, window=20).notna().sum() == 60 - 20


# ---------------------------------------------------------------------------
# rv_floor_verdict
# ---------------------------------------------------------------------------


class TestRvFloorVerdict:
    def test_insufficient_history(self):
        closes = _mk_closes([100.0 + i * 0.1 for i in range(100)])
        v = rv_floor_verdict(rv_series(closes), min_obs=120)
        assert v["verdict"] == "insufficient"
        assert v["rv_now"] is None

    def test_pass_when_current_vol_spikes(self):
        rng = np.random.default_rng(7)
        calm = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 300)))
        spike = calm[-1] * np.exp(np.cumsum(rng.normal(0, 0.03, 25)))
        v = rv_floor_verdict(rv_series(_mk_closes(np.concatenate([calm, spike]))))
        assert v["verdict"] == "pass"
        assert v["rv_now"] > v["floor"]

    def test_drop_when_current_vol_collapses(self):
        rng = np.random.default_rng(3)
        busy = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300)))
        dead = np.full(25, busy[-1])              # dead tape at the end
        v = rv_floor_verdict(rv_series(_mk_closes(np.concatenate([busy, dead]))))
        assert v["verdict"] == "drop"
        assert v["rv_now"] < v["floor"]

    def test_floor_is_trailing_window_percentile(self):
        rng = np.random.default_rng(11)
        closes = _mk_closes(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))))
        rv = rv_series(closes)
        v = rv_floor_verdict(rv, pctile=33, lookback=252)
        window = rv.dropna().to_numpy()[-252:]
        assert v["floor"] == pytest.approx(float(np.percentile(window, 33)))
        assert v["rv_now"] == pytest.approx(float(rv.dropna().iloc[-1]))
        assert v["n_obs"] == 252

    def test_equal_to_floor_passes_boundary(self):
        # constant tape: rv == 0 everywhere -> now == floor -> pass (>=)
        v = rv_floor_verdict(rv_series(_mk_closes([100.0] * 300)))
        assert v["rv_now"] == pytest.approx(0.0)
        assert v["floor"] == pytest.approx(0.0)
        assert v["verdict"] == "pass"


# ---------------------------------------------------------------------------
# _closes_from_rows
# ---------------------------------------------------------------------------


class TestClosesFromRows:
    def test_sorts_chronologically_and_coerces_floats(self):
        rows = [
            {"date": "2026-01-02", "close": 101},
            {"date": "2026-01-01", "close": "100"},
        ]
        s = _closes_from_rows(rows)
        assert list(s.index.strftime("%Y-%m-%d")) == ["2026-01-01", "2026-01-02"]
        assert s.iloc[0] == pytest.approx(100.0)
        assert s.iloc[1] == pytest.approx(101.0)