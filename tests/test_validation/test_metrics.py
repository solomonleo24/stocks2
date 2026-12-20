"""Tests for validation metrics and permutation p-values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.validation.permutation import (
    PF_CAP,
    NullPathResult,
    aggregate_null,
    max_drawdown_pct,
    permutation_pvalue,
    profit_factor,
)


class TestProfitFactor:
    def test_hand_computed(self):
        """PF = gross wins / gross |losses| on a fixture."""
        pls = np.array([100.0, 50.0, -80.0, -20.0, 30.0])
        # wins 180, losses 100 → PF 1.8
        assert profit_factor(pls) == pytest.approx(1.8)

    def test_no_losses_capped(self):
        """Wins without losses return the PF cap."""
        assert profit_factor(np.array([10.0, 20.0])) == PF_CAP

    def test_no_trades_nan(self):
        """Empty or all-zero P&L yields NaN."""
        assert math.isnan(profit_factor(np.array([])))
        assert math.isnan(profit_factor(np.array([0.0, 0.0])))

    def test_all_losses(self):
        """All losses → PF 0."""
        assert profit_factor(np.array([-10.0, -5.0])) == pytest.approx(0.0)


class TestMaxDrawdown:
    def test_hand_computed(self):
        """DD from peak 100 → trough 70 is −30%."""
        equity = pd.Series([100.0, 90.0, 70.0, 85.0], index=pd.date_range("2024-01-01", periods=4))
        assert max_drawdown_pct(equity) == pytest.approx(-30.0)

    def test_flat_curve(self):
        """Monotonic curve has zero drawdown."""
        equity = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2024-01-01", periods=3))
        assert max_drawdown_pct(equity) == pytest.approx(0.0)

    def test_empty(self):
        """Empty equity curve → 0."""
        assert max_drawdown_pct(pd.Series([], dtype=float)) == 0.0


class TestPermutationPvalue:
    def test_observed_above_all_null(self):
        """Observed beyond the null maximum → minimal p-value."""
        null = np.array([0.5, 1.0, 1.5])
        p = permutation_pvalue(2.0, null)
        assert p == pytest.approx((1 + 0) / (1 + 3))

    def test_observed_at_null_median(self):
        """Mid-rank observed gives an intermediate p-value."""
        null = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        p = permutation_pvalue(3.0, null)
        # null >= 3.0: {3,4,5} → (1+3)/(1+5)
        assert p == pytest.approx(4 / 6)

    def test_empty_null(self):
        """Empty null → p = 1.0 (no evidence)."""
        assert permutation_pvalue(2.0, np.array([])) == 1.0

    def test_nan_observed(self):
        """NaN observed → p = 1.0."""
        assert permutation_pvalue(math.nan, np.array([1.0, 2.0])) == 1.0

    def test_nan_values_excluded(self):
        """NaN entries in the null are ignored."""
        null = np.array([1.0, np.nan, 3.0])
        p = permutation_pvalue(2.0, null)
        assert p == pytest.approx((1 + 1) / (1 + 2))


class TestAggregateNull:
    def test_pools_across_tickers(self):
        """Per-path PF pools trade P&L across tickers."""
        results = [
            NullPathResult(path_idx=0, ticker="AAA", pls=[100.0, -50.0], max_drawdown_pct=-10.0),
            NullPathResult(path_idx=0, ticker="BBB", pls=[40.0], max_drawdown_pct=-25.0),
            NullPathResult(path_idx=1, ticker="AAA", pls=[-30.0], max_drawdown_pct=-5.0),
            NullPathResult(path_idx=1, ticker="BBB", pls=[], max_drawdown_pct=-8.0),
        ]
        dist = aggregate_null(results)
        # Path 0 pooled: wins 140, losses 50 → 2.8; path 1 pooled: all losses → 0
        np.testing.assert_allclose(dist.profit_factors, [2.8, 0.0])
        # Worst DD per path: path 0 → -25, path 1 → -8
        np.testing.assert_allclose(dist.drawdowns, [-25.0, -8.0])
        assert dist.n_paths == 2

    def test_no_trade_paths_excluded_from_pf(self):
        """Paths with zero trades are excluded from the PF distribution."""
        results = [
            NullPathResult(path_idx=0, ticker="AAA", pls=[], max_drawdown_pct=0.0),
            NullPathResult(path_idx=1, ticker="AAA", pls=[10.0, -5.0], max_drawdown_pct=-3.0),
        ]
        dist = aggregate_null(results)
        assert len(dist.profit_factors) == 1
        assert dist.profit_factors[0] == pytest.approx(2.0)