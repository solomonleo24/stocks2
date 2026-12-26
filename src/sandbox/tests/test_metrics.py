"""Metrics: hand-computed CAGR/MDD/Sharpe and the buy-and-hold comparison."""

from __future__ import annotations

from datetime import date

import pytest

from src.sandbox.analysis.metrics import (
    buy_hold_comparison,
    compute_metrics,
    max_drawdown,
    sharpe,
)
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.buy_hold import BuyHoldStrategy
from src.sandbox.tests.conftest import business_days, make_market


def _curve(points: list[tuple[date, float]]):
    return points


def test_max_drawdown_hand_calc() -> None:
    """MDD = largest peak-to-trough decline."""
    days = business_days(date(2024, 1, 1), 3)
    curve = _curve([(days[0], 100.0), (days[1], 110.0), (days[2], 99.0)])
    assert max_drawdown(curve) == pytest.approx((110.0 - 99.0) / 110.0)


def test_sharpe_zero_when_flat() -> None:
    """A flat equity curve has zero (not infinite) Sharpe."""
    days = business_days(date(2024, 1, 1), 5)
    curve = _curve([(d, 100.0) for d in days])
    assert sharpe(curve) == 0.0


def test_sharpe_positive_on_steady_gain() -> None:
    """Monotonic gains give a positive Sharpe."""
    days = business_days(date(2024, 1, 1), 10)
    curve = _curve([(d, 100.0 * (1.01 ** i)) for i, d in enumerate(days)])
    assert sharpe(curve) > 0


def test_buy_hold_comparison_matches_hand_calc() -> None:
    """B&H return = last/first − 1 over the window."""
    days = business_days(date(2024, 1, 1), 5)
    prices = [100.0, 101.0, 102.0, 103.0, 110.0]
    market = make_market(list(zip(days, prices)), start=days[0], end=days[-1])
    bh_cagr, bh_return = buy_hold_comparison(market, 10_000.0)
    assert bh_return == pytest.approx(0.10)
    assert bh_cagr > 0  # tiny window, huge annualized rate


def test_compute_metrics_on_buyhold_run() -> None:
    """Full metrics pipeline on a deterministic buy-and-hold run."""
    days = business_days(date(2024, 1, 1), 6)
    prices = [100.0, 99.0, 98.0, 99.0, 102.0, 105.0]
    market = make_market(list(zip(days, prices)), start=days[0], end=days[-1])
    config = SandboxConfig(
        symbol="TEST", start=days[0], end=days[-1], initial_cash=10_000.0,
        market=market, broker=BrokerConfig(),
    )
    result = run_sandbox(config, BuyHoldStrategy({"fraction": 0.99}))
    metrics = compute_metrics(result, market, 10_000.0)

    # Final equity from the hand calc in test_engine_stock.
    shares = 99
    expected_final = 10_000.0 - shares * prices[1] + shares * prices[-1]
    assert result.final_equity == pytest.approx(expected_final)
    assert metrics.total_pnl == pytest.approx(expected_final - 10_000.0)
    assert metrics.bh_return == pytest.approx(prices[-1] / prices[0] - 1.0)
    assert metrics.max_drawdown >= 0
    assert metrics.n_trades == 1  # the buyhold tag