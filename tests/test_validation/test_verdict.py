"""Tests for the pre-registered generalization verdict logic."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.validation.forward import (
    FAIL,
    INCONCLUSIVE,
    PASS,
    PooledValidation,
    TradeMetrics,
    generalization_verdict,
)
from src.validation.permutation import ObservedMetrics, TradeMetrics as TM


def _train(pf: float = 2.5, worst: float = -35.0, dd: float = -30.0, n: int = 6) -> ObservedMetrics:
    """Build a training-era ObservedMetrics fixture.

    Args:
        pf: Pooled profit factor.
        worst: Worst trade return (%).
        dd: Worst max drawdown (%).
        n: Trade count.

    Returns:
        ObservedMetrics fixture.
    """
    tm = TM(n_trades=n, profit_factor=pf, expectancy=500.0,
            max_drawdown_pct=dd, worst_trade_pl_pct=worst)
    return ObservedMetrics(
        per_ticker={"AAA": tm},
        pooled_profit_factor=pf,
        pooled_expectancy=500.0,
        worst_trade_pl_pct=worst,
        max_drawdown_pct=dd,
        n_trades=n,
    )


def _validation(pf: float = 1.8, worst: float = -10.0, dd: float = -20.0, n: int = 1) -> PooledValidation:
    """Build a pooled validation fixture.

    Args:
        pf: Pooled validation profit factor.
        worst: Worst validation trade return (%).
        dd: Worst validation max drawdown (%).
        n: Validation trade count.

    Returns:
        PooledValidation fixture.
    """
    tm = TM(n_trades=n, profit_factor=pf, expectancy=300.0,
            max_drawdown_pct=dd, worst_trade_pl_pct=worst)
    return PooledValidation(
        per_ticker={"AAA": _report(n)},
        profit_factor=pf,
        expectancy=300.0,
        worst_trade_pl_pct=worst,
        max_drawdown_pct=dd,
        n_trades=n,
    )


def _report(n: int):
    """Build a minimal ValidationReport fixture.

    Args:
        n: Trade count (unused beyond typing).

    Returns:
        ValidationReport with an empty trade frame.
    """
    from src.validation.forward import ValidationReport

    return ValidationReport(
        ticker="AAA",
        trades=pd.DataFrame(
            columns=["entry_time", "exit_time", "size", "entry_price", "exit_price", "pl", "pl_pct"]
        ),
        metrics=TM(n_trades=n, profit_factor=1.0, expectancy=0.0,
                   max_drawdown_pct=0.0, worst_trade_pl_pct=math.nan),
        max_drawdown_pct=0.0,
        eval_start="2025-01-01",
    )


class TestGeneralizationVerdict:
    def test_pass(self):
        """All criteria met → PASS."""
        v = generalization_verdict(_train(), _validation())
        assert v.status == PASS
        assert all(v.checks.values())

    def test_zero_trades_inconclusive(self):
        """No validation trades → INCONCLUSIVE, never PASS."""
        v = generalization_verdict(_train(), _validation(pf=math.nan, n=0))
        assert v.status == INCONCLUSIVE

    def test_pf_below_threshold_fails(self):
        """Validation PF < 1.0 → FAIL."""
        v = generalization_verdict(_train(), _validation(pf=0.6))
        assert v.status == FAIL
        assert v.checks["profit_factor"] is False

    def test_nan_pf_fails(self):
        """Undefined PF (trades but no P&L signal) → FAIL, not PASS."""
        v = generalization_verdict(_train(), _validation(pf=math.nan, n=1))
        assert v.status == FAIL

    def test_worse_mae_fails(self):
        """A validation trade worse than the training-era worst → FAIL."""
        v = generalization_verdict(_train(worst=-35.0), _validation(worst=-42.0))
        assert v.status == FAIL
        assert v.checks["no_worse_mae"] is False

    def test_drawdown_breach_fails(self):
        """Validation DD beyond 1.2× training DD → FAIL."""
        # training −30% → threshold −36%; validation −40% breaches
        v = generalization_verdict(_train(dd=-30.0), _validation(dd=-40.0))
        assert v.status == FAIL
        assert v.checks["drawdown"] is False

    def test_drawdown_within_tolerance_passes(self):
        """Validation DD inside 1.2× training DD passes the check."""
        v = generalization_verdict(_train(dd=-30.0), _validation(dd=-35.0))
        assert v.checks["drawdown"] is True
        assert v.status == PASS

    def test_custom_thresholds(self):
        """min_pf and dd_tolerance are honored."""
        v = generalization_verdict(
            _train(pf=1.5, dd=-30.0), _validation(pf=1.1, dd=-35.0),
            min_pf=1.0, dd_tolerance=1.2,
        )
        assert v.status == PASS
        v2 = generalization_verdict(
            _train(pf=1.5, dd=-30.0), _validation(pf=1.1, dd=-35.0),
            min_pf=1.2, dd_tolerance=1.2,
        )
        assert v2.status == FAIL