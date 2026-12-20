"""Backtest engine — paper trading simulation for signal strategies.

Turns any :class:`src.signals.base.BaseStrategy` into a walk-forward
backtest over daily OHLCV bars:

- Each bar is evaluated twice — at the open and at the close — with
  fills at the evaluated price (market on open/close).
- The strategy refits at every bar's close on a rolling window (new
  close appended, oldest dropped); open evaluations reuse the prior
  bar's fitted state (no lookahead).
- Signals (``Action`` = 1 / 0 / -1) drive long-only, whole-share
  execution with add-ons and an optional partial take-profit ladder.

Typical usage::

    from src.backtest.engine import run_backtest
    from src.backtest.data import load_raw, to_ohlcv_frame
    from src.signals.regression_bands import RegressionBandsStrategy

    raw = load_raw("AAPL")
    df = to_ohlcv_frame(raw)
    result = run_backtest(RegressionBandsStrategy(), df, ticker="AAPL")
    print(result.summary())
"""

from src.backtest.engine import run_backtest
from src.backtest.portfolio import PortfolioResult, run_portfolio
from src.backtest.report import BacktestResult

__all__ = [
    "run_backtest",
    "run_portfolio",
    "PortfolioResult",
    "BacktestResult",
]