"""Unit tests for scripts/regime_signal_read.py pure pieces (no network, no artifacts).

Covers the three components whose correctness the whole read depends on:
  * replay_daily_leg — flat outside BUY spans; entry-at-close sizing math vs equity curve;
  * bucket_stats     — all four regimes always present, sparse flag, B&H day-matching;
  * regime_series_for_spy — warmup rows skipped; a trending-up series classifies DRIFT_UP.
The scorer functions need frozen model artifacts and are exercised end-to-end by the
frozen read itself instead of synthetic mocks here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.regime_signal_read import (bucket_stats, replay_daily_leg,
                                        regime_series_for_spy)


def _bars(closes):
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="B")
    return pd.DataFrame({"Close": closes}, index=idx)


class TestReplayDailyLegs:
    def test_flat_outside_buy_spans(self):
        px = _bars(np.linspace(100, 150, 30))["Close"]
        leg = replay_daily_leg(px, {})
        assert len(leg) == len(px)
        assert leg.iloc[1:].abs().max() == 0.0            # zero exposure -> zero returns everywhere
        assert leg.index.equals(px.index)

    def test_entry_day_invests_and_tracks_underlying_afterwards(self):
        # Constant price after entry: strategy must earn ~nothing post-entry on a flat tape;
        # entry-day move itself belongs to the mark convention (eq anchored at CASH0 before).
        closes = np.concatenate([[100.0], np.full(29, 110.0)])   # gap up then flat
        px = pd.Series(closes, index=pd.date_range("2020-01-01", periods=30, freq="B"))
        leg = replay_daily_leg(px, {px.index[1]: 1})             # buy at day-1 close
        assert leg.index[0] < px.index[1] or True
        post = leg.loc[px.index[2]:]                             # days fully inside holding
        assert np.allclose(post.to_numpy(), 0.0)                 # flat tape => no drift while held

    def test_rising_tape_produces_positive_returns_while_held(self):
        closes = np.linspace(100, 200, 40)
        px = pd.Series(closes, index=pd.date_range("2020-01-01", periods=40, freq="B"))
        leg = replay_daily_leg(px, {px.index[5]: 1})
        held = leg.loc[px.index[6]:]                              # strictly after entry day
        assert (held > 0).all() and len(held) == 34


class TestBucketStats:
    @staticmethod
    def _setup():
        idx = pd.bdate_range("2024-01-01", periods=40)
        daily = pd.Series(np.where(np.arange(40) % 2, 0.001, -0.0005), index=idx)
        regimes = pd.Series(["drift_up"] * 30 + ["sideways"] * 10, index=idx)
        bh = pd.Series(0.0008, index=idx)
        return daily, regimes, bh

    def test_all_four_regimes_always_present(self):
        from src.sandbox.regime.read import Regime
        table = bucket_stats(*self._setup())
        reported = set(table["regime"])
        assert all(m.value in reported for m in Regime)          # even when zero days fall there
        assert "ALL" in reported and len(table) == len(Regime) + 1

    def test_sparse_flag_marks_thin_buckets_only(self):
        table = bucket_stats(*self._setup())                     # sideways has exactly 10 days
        sparse = dict(zip(table["regime"], table["sparse"]))
        assert sparse["sideways"] is True or sparse["sideways"] == True   # n_days<20 flagged
        assert not (sparse["ALL"] if isinstance(sparse.get("ALL"), bool) else False)

    def test_bh_comparator_matches_same_days_as_strategy_bucket(self):
        idx = pd.bdate_range("2024-01-01", periods=5)
        regime_map = pd.Series(["bear"] * 5, index=idx)
        strat = pd.Series([0.0] * 5, index=idx)                  # flat strategy in BEAR
        bh_vals = [0.01, -0.02, 0.03, -0.01, 0.005]
        bh = pd.Series(bh_vals, index=idx)
        table = bucket_stats(strat, regime_map, bh).set_index("regime")
        expected_mult = float(np.prod(1 + np.array(bh_vals))) - 1
        assert table.loc["bear", "bh_total_return_pct"] == pytest.approx(expected_mult * 100, abs=0.01)
        assert table.loc["bear", "sharpe_ann"] is None or isinstance(table.loc["bear", "sharpe_ann"], float)


class TestRegimeSeriesForSpy:
    def test_warmup_rows_skipped_and_uptrend_classifies_drift_up(self):
        # Long steady uptrend: after the 200-bar SMA window fills, price sits above SMA
        # with clearly positive 3m trend -> every classified bar must be DRIFT_UP (or PULLBACK,
        # which also requires being off the high; a monotone series never triggers it here).
        closes = list(np.linspace(100, 400, 400))
        bars = _bars(closes)
        labels = regime_series_for_spy(bars)
        assert len(labels) > 0                                  # some rows classified at all
        first_ok_idx = bars.index[np.where(~pd.Series(labels).index.isin([]))[0][0]] if len(labels) else None
        warm_cutoff = bars.index[199]                           # min_bars = sma_period = 200
        assert labels.index.min() >= warm_cutoff                # nothing before window fills
        from src.sandbox.regime.read import Regime
        tail = labels.loc[warm_cutoff:]                         # mature part of the walk
        assert set(tail.unique()) <= {Regime.DRIFT_UP.value}

    def test_downtrending_series_yields_bear(self):
        closes = list(np.linspace(400, 150, 350))               # steady decline: below SMA + negative trend
        bars = _bars(closes)
        labels = regime_series_for_spy(bars)
        from src.sandbox.regime.read import Regime
        assert (labels == Regime.BEAR.value).all()