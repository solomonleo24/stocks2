"""Sweep acceptance: tune on one period, test on a held-out one, and
stress reruns with higher/lower vol and wider spreads.

Uses buy-and-hold over a synthetic market so the sweep machinery is
exercised without option pricing noise.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.analysis.sweep import run_sweep
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig
from src.sandbox.pricing.vol import RealizedVolModel
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _market():
    days = business_days(date(2024, 1, 1), 40)
    prices = [100.0 + (i % 5) for i in range(len(days))]
    return make_market(list(zip(days, prices)), start=days[0], end=days[-1]), days


def test_sweep_produces_tune_holdout_and_stress_rows() -> None:
    """Grid → tune rows; winner → holdout row; stress → 3 more rows."""
    market, days = _market()

    def config_factory(start, end):
        return SandboxConfig(
            symbol="TEST", start=start, end=end, initial_cash=10_000.0,
            market=market, broker=BrokerConfig(),
        )

    result = run_sweep(
        strategy_factory=lambda p: BuyHoldStrategy(p),
        config_factory=config_factory,
        param_grid={"fraction": [0.5, 0.9]},
        start=days[0],
        end=days[-1],
        stress=True,
    )
    periods = [r.period for r in result.rows]
    assert periods.count("tune") == 2
    assert periods.count("holdout") == 1
    assert periods.count("vol_low") == 1
    assert periods.count("vol_high") == 1
    assert periods.count("wide_spread") == 1
    assert result.best_params is not None
    assert result.best_params["fraction"] in (0.5, 0.9)
    # No run should have errored.
    assert all(r.error is None for r in result.rows)


def test_sweep_ranks_by_metric() -> None:
    """The winner is the tune-period best by the ranking metric."""
    market, days = _market()

    def config_factory(start, end):
        return SandboxConfig(
            symbol="TEST", start=start, end=end, initial_cash=10_000.0,
            market=market, broker=BrokerConfig(),
        )

    result = run_sweep(
        strategy_factory=lambda p: BuyHoldStrategy(p),
        config_factory=config_factory,
        param_grid={"fraction": [0.1, 0.95]},
        start=days[0],
        end=days[-1],
        rank_by="sharpe",
        stress=False,
    )
    tune_rows = [r for r in result.rows if r.period == "tune"]
    assert len(tune_rows) == 2
    best_tune = max(tune_rows, key=lambda r: r.metrics.sharpe if r.metrics else float("-inf"))
    assert result.best_params == best_tune.params