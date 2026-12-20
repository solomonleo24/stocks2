"""Portfolio-level backtesting — run one strategy across many tickers.

The strategy is configured per ticker but deployed as a single portfolio:
each ticker gets an equal cash sleeve (default $10,000), sleeves trade
independently (no cross-ticker capital sharing), and results are
aggregated into one equity curve, one trade log, and portfolio-level
stats. This matches how the strategy is meant to be run — multiple
stocks at the same time, capital spread equally.

The aggregation is a pure post-processing of per-ticker
:func:`src.backtest.engine.run_backtest` runs: equity curves are aligned
on the union of trading dates (ffill across gaps, initial cash before a
ticker's first bar) and summed; trade logs are concatenated with a
``ticker`` column.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.backtest.engine import TRADING_DAYS_PER_YEAR, run_backtest, strategy_ticker
from src.backtest.report import BacktestResult
from src.signals.base import BaseStrategy


@dataclass
class PortfolioResult:
    """Aggregated portfolio outcome across tickers.

    Attributes:
        equity_curve: Combined equity (USD) indexed by the union of
            ticker dates.
        trades: Concatenated trade log with an added ``ticker`` column.
        stats: Portfolio headline stats (return_pct,
            annualized_return_pct, volatility_ann_pct, sharpe,
            max_drawdown_pct, exposure_pct, n_trades, win_rate_pct,
            equity_final, benchmark_return_pct).
        benchmark_return_pct: Equal-weight buy-&-hold return over the
            same sleeves (mean of per-ticker B&H returns).
        per_ticker: Ticker → individual BacktestResult.
        rf_adjusted_sharpe: Excess-return Sharpe (or None).
    """

    equity_curve: pd.Series
    trades: pd.DataFrame
    stats: dict
    benchmark_return_pct: float
    per_ticker: dict[str, BacktestResult] = field(default_factory=dict)
    rf_adjusted_sharpe: Optional[float] = None


def run_portfolio(
    strategy_factory: Callable[[], BaseStrategy],
    frames: dict[str, pd.DataFrame],
    engine_kwargs: dict,
    cash_per_ticker: float = 10_000.0,
    risk_free_rate: float = 0.0,
    position_fraction: float = 1.0,
) -> PortfolioResult:
    """Run one strategy config across many tickers as a single portfolio.

    Args:
        strategy_factory: Zero-arg callable returning a fresh strategy
            instance (one per ticker — strategies hold fit state).
        frames: Ticker → OHLCV DataFrame.
        engine_kwargs: Engine execution kwargs passed to every run
            (tp_half_sigma, target_vol, stop_loss_pct, ...).
        cash_per_ticker: Equal cash sleeve per ticker (default $10,000).
        risk_free_rate: Annual risk-free rate for the rf-adj Sharpe.
        position_fraction: Entry fraction passthrough.

    Returns:
        PortfolioResult with the combined equity curve, concatenated
        trade log, portfolio stats, and per-ticker results.

    Raises:
        ValueError: If ``frames`` is empty.
    """
    if not frames:
        raise ValueError("run_portfolio requires at least one ticker frame")

    per_ticker: dict[str, BacktestResult] = {}
    for ticker, frame in frames.items():
        per_ticker[ticker] = run_backtest(
            strategy_factory(),
            frame,
            ticker=ticker,
            cash=cash_per_ticker,
            position_fraction=position_fraction,
            risk_free_rate=risk_free_rate,
            **engine_kwargs,
        )

    # Align equity curves on the union of dates: carry forward across
    # gaps; sleeves not yet started sit at their initial cash.
    union_index = per_ticker[list(per_ticker)[0]].equity_curve.index
    for result in per_ticker.values():
        union_index = union_index.union(result.equity_curve.index)
    union_index = union_index.sort_values()

    aligned = pd.concat(
        [
            r.equity_curve.reindex(union_index).ffill().fillna(cash_per_ticker)
            for r in per_ticker.values()
        ],
        axis=1,
    )
    equity_curve = aligned.sum(axis=1)
    equity_curve.name = "portfolio_equity"

    # Concatenate trade logs with a ticker column.
    trade_frames = []
    for ticker, result in per_ticker.items():
        if len(result.trades):
            tf = result.trades.copy()
            tf.insert(0, "ticker", ticker)
            trade_frames.append(tf)
    trades = (
        pd.concat(trade_frames, ignore_index=True)
        if trade_frames
        else pd.DataFrame(
            columns=["ticker", "entry_time", "exit_time", "size",
                     "entry_price", "exit_price", "pl", "pl_pct"]
        )
    )

    stats = _portfolio_stats(
        equity_curve, trades, per_ticker, cash_per_ticker * len(per_ticker)
    )
    benchmark = float(
        np.mean([r.benchmark_return_pct for r in per_ticker.values()])
    )
    stats["benchmark_return_pct"] = benchmark

    rf_sharpe = None
    ann = stats["annualized_return_pct"]
    vol = stats["volatility_ann_pct"]
    if vol and vol > 0 and not math.isnan(vol):
        rf_sharpe = float((ann - risk_free_rate * 100.0) / vol)

    return PortfolioResult(
        equity_curve=equity_curve,
        trades=trades,
        stats=stats,
        benchmark_return_pct=benchmark,
        per_ticker=per_ticker,
        rf_adjusted_sharpe=rf_sharpe,
    )


def _portfolio_stats(
    equity_curve: pd.Series,
    trades: pd.DataFrame,
    per_ticker: dict[str, BacktestResult],
    start_cash: float,
) -> dict:
    """Compute portfolio headline stats from the combined curve.

    Args:
        equity_curve: Combined equity (USD).
        trades: Concatenated trade log.
        per_ticker: Per-ticker results (exposure source).
        start_cash: Total initial capital (sleeves × cash each).

    Returns:
        Stats dict (see :class:`PortfolioResult`).
    """
    equity = equity_curve.to_numpy(dtype=float)
    n = len(equity)
    growth = equity[-1] / start_cash

    return_pct = (growth - 1.0) * 100.0
    annualized = (
        (growth ** (TRADING_DAYS_PER_YEAR / n) - 1.0) * 100.0 if n else 0.0
    )

    if n > 2:
        bar_returns = np.diff(equity) / equity[:-1]
        vol_ann = float(
            np.std(bar_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
        )
    else:
        vol_ann = float("nan")
    sharpe = (
        annualized / vol_ann
        if vol_ann and vol_ann > 0 and not math.isnan(vol_ann)
        else float("nan")
    )

    running_max = np.maximum.accumulate(equity)
    max_dd = float(((equity / running_max) - 1.0).min() * 100.0) if n else 0.0

    exposure = float(
        np.mean([r.stats.get("exposure_pct", 0.0) for r in per_ticker.values()])
    )

    pls = trades["pl"].to_numpy(dtype=float) if len(trades) else np.array([])
    win_rate = float((pls > 0).mean() * 100.0) if len(pls) else 0.0

    return {
        "start": equity_curve.index[0],
        "end": equity_curve.index[-1],
        "return_pct": return_pct,
        "annualized_return_pct": annualized,
        "volatility_ann_pct": vol_ann,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd,
        "exposure_pct": exposure,
        "n_trades": int(len(trades)),
        "win_rate_pct": win_rate,
        "equity_final": float(equity[-1]),
    }