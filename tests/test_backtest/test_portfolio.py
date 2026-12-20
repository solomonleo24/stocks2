"""Unit tests for the portfolio-level backtest runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.portfolio import run_portfolio
from src.signals.base import Action, BaseStrategy


class BuyOnceSpy(BaseStrategy):
    """Buys once at the first fitted evaluation, then holds."""

    def __init__(self) -> None:
        self._done = False

    @property
    def strategy_id(self) -> str:
        return "buy_once_spy"

    def fit(self, technical) -> None:
        """No-op fit."""

    def predict(self, price: float) -> Action:
        if self._done:
            return Action.HOLD
        self._done = True
        return Action.BUY


def _frame(close: np.ndarray, start: str = "2020-01-01") -> pd.DataFrame:
    """Build a synthetic OHLCV frame (open = close).

    Args:
        close: Close prices.
        start: First date.

    Returns:
        OHLCV DataFrame with a DatetimeIndex.
    """
    close = np.asarray(close, dtype=float)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(len(close), 1_000.0),
        },
        index=pd.date_range(start, periods=len(close), freq="D"),
    )


def _frames() -> dict[str, pd.DataFrame]:
    """Two disjoint-calendar frames with known prices.

    Returns:
        Ticker → frame (AAA: 30 bars flat at 100; BBB: 30 bars, 100→110).
    """
    return {
        "AAA": _frame(np.full(30, 100.0)),
        "BBB": _frame(np.linspace(100.0, 110.0, 30)),
    }


def test_portfolio_sums_equity_and_labels_trades():
    """Combined equity = sleeve sum; trade log carries a ticker column."""
    portfolio = run_portfolio(
        BuyOnceSpy, _frames(), {}, cash_per_ticker=10_000.0
    )
    # Both sleeves fully deploy at constant/rising prices; final equity
    # equals the sum of the per-ticker finals.
    expected_final = sum(
        r.stats["equity_final"] for r in portfolio.per_ticker.values()
    )
    assert portfolio.stats["equity_final"] == pytest.approx(expected_final)
    assert len(portfolio.equity_curve) == 30
    assert "ticker" in portfolio.trades.columns
    assert set(portfolio.trades["ticker"]) == {"AAA", "BBB"}
    assert portfolio.stats["n_trades"] == len(portfolio.trades)


def test_portfolio_benchmark_is_mean_buy_hold():
    """Benchmark = equal-weight mean of per-ticker B&H returns."""
    portfolio = run_portfolio(
        BuyOnceSpy, _frames(), {}, cash_per_ticker=10_000.0
    )
    expected = float(
        np.mean([r.benchmark_return_pct for r in portfolio.per_ticker.values()])
    )
    assert portfolio.benchmark_return_pct == pytest.approx(expected)
    # BBB rose 10%, AAA flat → mean 5%.
    assert portfolio.benchmark_return_pct == pytest.approx(5.0, abs=0.1)


def test_portfolio_alignment_across_disjoint_calendars():
    """Union index with carry-forward: staggered starts still aggregate."""
    frames = {
        "AAA": _frame(np.full(30, 100.0), start="2020-01-01"),
        # BBB starts 10 days later.
        "BBB": _frame(np.full(20, 50.0), start="2020-01-11"),
    }
    portfolio = run_portfolio(BuyOnceSpy, frames, {}, cash_per_ticker=10_000.0)
    # Union spans 2020-01-01 → 2020-01-30 (30 bars).
    assert len(portfolio.equity_curve) == 30
    assert portfolio.equity_curve.index[0] == pd.Timestamp("2020-01-01")
    # Before BBB's first bar it sits at its initial cash sleeve.
    first_day = portfolio.equity_curve.iloc[0]
    assert first_day == pytest.approx(20_000.0)


def test_portfolio_requires_frames():
    """Empty frame dict raises."""
    with pytest.raises(ValueError, match="at least one"):
        run_portfolio(BuyOnceSpy, {}, {})


def test_portfolio_no_trades_empty_log():
    """Hold-only strategy → empty (but well-typed) trade log."""

    class HoldSpy(BaseStrategy):
        @property
        def strategy_id(self) -> str:
            return "hold_spy"

        def fit(self, technical) -> None:
            """No-op."""

        def predict(self, price: float) -> Action:
            return Action.HOLD

    portfolio = run_portfolio(HoldSpy, _frames(), {})
    assert len(portfolio.trades) == 0
    assert portfolio.stats["n_trades"] == 0
    assert portfolio.stats["return_pct"] == pytest.approx(0.0)