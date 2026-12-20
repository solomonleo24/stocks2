"""Backtest engine — simple bar loop with open/close evaluation.

The public entry point is :func:`run_backtest`, which runs a
:class:`src.signals.base.BaseStrategy` over an OHLCV frame with a plain
loop (no external backtesting library) and returns an in-memory
:class:`src.backtest.report.BacktestResult`.

Execution model (day-bar trading at market prices):

- **Two evaluation points per bar** — the bar's open and the bar's close.
  If the open is in the buy zone, the strategy buys and the order fills
  at the open price; the bar's close is then evaluated again, and a buy
  signal there fills at the close price (add-on while long).
- **Refit only at close** — a refit flag is set whenever a new close is
  appended to the strategy's data window and consumed by the refit step
  that follows. The refit uses the current window *plus the new data
  point appended and the oldest dropped* (a rolling window sized to the
  strategy's declared ``required_lookback_years``). Open evaluations use
  the state fitted at the prior bar's close — no lookahead.
- **Long-only**, whole shares, SELL when flat is a no-op.
- **SELL_ALL (-2)** — a hard exit: closes the entire position at market,
  bypassing the TP ladder (stop-loss breaches).
- **Add-ons** — a BUY while long deploys available cash on top of the
  existing position (average entry price updates, earliest entry time is
  kept) and re-arms the partial take-profit ladder.
- **Partial TP ladder** — when ``tp_half_sigma``/``tp_full_sigma`` are
  set and the strategy exposes band levels, a SELL at/above the half
  level closes half; a later SELL at/above the full level closes the
  rest; a SELL below the half level (trend gate) closes everything.
- **Line-cross take profit** — when ``tp_line_cross`` is set (fraction,
  e.g. 0.5), an evaluation that crosses from below to above the fitted
  trendline (``strategy.band_level(0.0)``) closes that fraction of the
  position — once per position (the taken flag resets when flat). The
  remainder rides until a stop/signal exits it.
- **Stop loss** — when ``stop_loss_pct`` is set (e.g. 0.15), any
  evaluation at or below ``entry_price × (1 − stop_loss_pct)`` closes
  the entire position at that price, before signal processing. A gap
  through the level exits at the gap price (worse than the level).
- **Vol targeting** — ``target_vol`` caps the entry fraction at
  ``target_vol / realized_vol`` (annualized, from window closes).
- $0 commission, 0 spread. An open position is force-closed at the last
  bar's close when the data ends.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.report import BacktestResult, trades_to_frame
from src.signals.base import Action, BaseStrategy
from src.technical.dataclass import (
    ADX,
    ATR,
    BollingerBands,
    MovingAverages,
    PivotPoints,
    Technical,
    TechnicalRaw,
    WindowStats,
)

DEFAULT_CASH = 10_000.0

# Trading days per year (sizing / annualization / rolling-window capacity).
TRADING_DAYS_PER_YEAR = 252

# Extra bars kept beyond the strategy-declared lookback window so the
# strategy's own calendar-based cutoff always finds a full window.
LOOKBACK_MARGIN_BARS = 52


def technical_from_bars(ticker: str, dates: np.ndarray, close: np.ndarray) -> Technical:
    """Build a minimal Technical snapshot from date/close arrays.

    Strategies fit against ``technical.raw`` only, so the indicator
    dataclasses are left at their defaults.

    Args:
        ticker: Stock ticker symbol.
        dates: Date strings (YYYY-MM-DD) for each bar.
        close: Close prices for each bar.

    Returns:
        Technical instance carrying the raw date/close data.
    """
    raw = TechnicalRaw(ticker=ticker, dates=dates, close=close)
    return Technical(
        ticker=ticker,
        raw=raw,
        moving_averages=MovingAverages(),
        adx=ADX(),
        atr=ATR(),
        bollinger_bands=BollingerBands(),
        pivot_points=PivotPoints(),
        window_stats=WindowStats(),
    )


@dataclass
class _Trade:
    """One closed position leg (input to :func:`trades_to_frame`)."""

    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    size: float
    entry_price: float
    exit_price: float
    pl: float
    pl_pct: float


def run_backtest(
    strategy: BaseStrategy,
    data: pd.DataFrame,
    *,
    ticker: str = "",
    cash: Optional[float] = None,
    position_fraction: float = 1.0,
    target_vol: Optional[float] = None,
    tp_half_sigma: Optional[float] = None,
    tp_full_sigma: Optional[float] = None,
    stop_loss_pct: Optional[float] = None,
    tp_line_cross: Optional[float] = None,
    risk_free_rate: float = 0.0,
) -> BacktestResult:
    """Run a walk-forward paper-trading backtest for one strategy.

    Args:
        strategy: Signal strategy to run (any ``BaseStrategy``). It is
            refit at every bar's close on a rolling window that includes
            the new close (oldest bar dropped); open evaluations reuse
            the prior bar's fitted state.
        data: OHLCV DataFrame with ``Open``/``High``/``Low``/``Close``
            columns and a DatetimeIndex (see
            :func:`src.backtest.data.to_ohlcv_frame`).
        ticker: Ticker symbol recorded on the result.
        cash: Initial cash in USD (default: ``DEFAULT_CASH`` = $10,000).
        position_fraction: Fraction of available cash deployed on entry
            (default 1.0).
        target_vol: If set, entry fraction is capped at
            ``target_vol / realized_vol`` (annualized, from window
            closes available at evaluation time). Default ``None`` = no
            vol targeting.
        tp_half_sigma / tp_full_sigma: Partial take-profit ladder levels
            (σ above the fitted line, via ``strategy.band_level()``). A
            SELL at/above the half level closes half the position; a
            subsequent SELL at/above the full level closes the rest.
            ``tp_full_sigma=None`` with a half level set = half-only
            ladder (remainder rides until the trend gate). Both ``None``
            = SELL closes everything.
        stop_loss_pct: Exit the full position when an evaluated price
            (open or close) is at or below ``entry_price × (1 −
            stop_loss_pct)``, measured from the position's average
            entry. Checked before signal processing at every
            evaluation point. Default ``None`` = no stop loss.
        tp_line_cross: Fraction of the position (0 < x ≤ 1) to close
            when an evaluated price crosses from below to above the
            fitted trendline (``strategy.band_level(0.0)``), measured
            between consecutive evaluation points. Fires once per
            position (flag resets when flat / on add-on); the remainder
            rides. Default ``None`` = disabled.
        risk_free_rate: Annual risk-free rate (e.g. 0.02) used to compute
            an excess-return Sharpe on the result.

    Returns:
        In-memory :class:`BacktestResult` with equity curve, trade log,
        headline stats, and buy-&-hold benchmark.

    Raises:
        ValueError: If ``data`` is empty or missing required columns.
    """
    _validate_data(data)

    if cash is None:
        cash = DEFAULT_CASH
    start_cash = float(cash)

    opens = data["Open"].to_numpy(dtype=float)
    closes = data["Close"].to_numpy(dtype=float)
    index = data.index
    date_strings = [d.strftime("%Y-%m-%d") for d in index]
    n = len(data)

    capacity = _fit_capacity(strategy)
    dates_buf: deque[str] = deque()
    closes_buf: deque[float] = deque()

    # Refit flag: set when a new close is appended to the window, consumed
    # by the refit that follows (refits happen at closes only).
    refit_pending = False
    fitted = False

    cash_h = start_cash
    pos_size = 0
    pos_entry_time: Optional[pd.Timestamp] = None
    pos_entry_price = 0.0
    tp_taken = False
    # Previous evaluation price (for line-cross detection).
    prev_price: Optional[float] = None

    trade_logs: list[_Trade] = []
    equity_values: list[float] = []
    exposure_flags: list[int] = []

    def refit() -> None:
        """Refit the strategy on the current rolling window."""
        nonlocal fitted
        technical = technical_from_bars(
            ticker or strategy_ticker(data),
            np.asarray(dates_buf, dtype=object),
            np.asarray(closes_buf, dtype=float),
        )
        try:
            strategy.fit(technical)
            fitted = True
        except ValueError:
            # Insufficient data (warmup) — stay flat until it fits.
            fitted = False

    def realized_vol() -> Optional[float]:
        """Annualized realized vol from the window's closes (ddof=1)."""
        arr = np.asarray(closes_buf, dtype=float)
        if len(arr) < 2:
            return None
        returns = np.diff(arr) / arr[:-1]
        return float(np.std(returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))

    def entry_fraction() -> float:
        """Position fraction for entries (∩ vol target), floored at 1e-6."""
        fraction = position_fraction
        if target_vol is not None:
            realized = realized_vol()
            if realized is not None and realized > 0:
                fraction = min(fraction, target_vol / realized)
        return max(fraction, 1e-6)

    def line_level() -> Optional[float]:
        """Fitted trendline level (price space), or None if unavailable."""
        if not fitted:
            return None
        try:
            return strategy.band_level(0.0)
        except RuntimeError:
            return None

    def ladder_levels() -> tuple[float, Optional[float]] | None:
        """(half, full-or-None) exit levels from the strategy's bands."""
        if tp_half_sigma is None:
            return None
        half = strategy.band_level(tp_half_sigma)
        if half is None:
            return None
        full = (
            strategy.band_level(tp_full_sigma)
            if tp_full_sigma is not None
            else None
        )
        return half, full

    def close_leg(size: float, exit_time: pd.Timestamp, price: float) -> None:
        """Close ``size`` shares at ``price``; record the trade leg."""
        nonlocal cash_h, pos_size, pos_entry_time, pos_entry_price, tp_taken
        pl = (price - pos_entry_price) * size
        pl_pct = (price / pos_entry_price - 1.0) * 100.0 if pos_entry_price > 0 else 0.0
        trade_logs.append(
            _Trade(
                entry_time=pos_entry_time,
                exit_time=exit_time,
                size=size,
                entry_price=pos_entry_price,
                exit_price=price,
                pl=pl,
                pl_pct=pl_pct,
            )
        )
        cash_h += size * price
        pos_size -= size
        if pos_size <= 0:
            pos_size = 0
            pos_entry_time = None
            pos_entry_price = 0.0
            tp_taken = False

    def evaluate(price: float, bar: int) -> None:
        """Evaluate the strategy at ``price`` and execute at market."""
        nonlocal cash_h, pos_size, pos_entry_time, pos_entry_price, tp_taken

        nonlocal prev_price

        # Stop loss first: a breach exits everything regardless of signal.
        if (
            stop_loss_pct is not None
            and pos_size > 0
            and price <= pos_entry_price * (1.0 - stop_loss_pct)
        ):
            close_leg(pos_size, index[bar], price)
            prev_price = price
            return

        if not fitted:
            return

        # Line-cross take profit: below → above the fitted trendline
        # between consecutive evaluations closes a fraction of the
        # position (once per position).
        if (
            tp_line_cross is not None
            and pos_size > 0
            and not tp_taken
            and prev_price is not None
        ):
            line = line_level()
            if line is not None and prev_price < line <= price:
                portion = max(1, int(pos_size * tp_line_cross))
                if portion >= pos_size:
                    close_leg(pos_size, index[bar], price)
                else:
                    close_leg(portion, index[bar], price)
                    tp_taken = True
                return

        # Record this evaluation price for the next cross check.
        prev_price = price

        try:
            action = strategy.predict(float(price))
        except RuntimeError:
            return

        if action == Action.BUY:
            units = int(cash_h * entry_fraction() // price)
            if units < 1:
                return
            cost = units * price
            cash_h -= cost
            if pos_size > 0:
                # Add-on: merge into the open position (earliest entry
                # time kept, average entry price) and re-arm the ladder.
                pos_entry_price = (
                    pos_size * pos_entry_price + units * price
                ) / (pos_size + units)
                pos_size += units
                tp_taken = False
            else:
                pos_size = units
                pos_entry_time = index[bar]
                pos_entry_price = price

        elif action == Action.SELL_ALL and pos_size > 0:
            # Hard exit (stop loss): full close, no ladder.
            close_leg(pos_size, index[bar], price)

        elif action == Action.SELL and pos_size > 0:
            exit_time = index[bar]
            levels = ladder_levels()
            if levels is not None and price >= levels[0]:
                if not tp_taken:
                    # Bank half the position at the half level.
                    half = pos_size // 2
                    if half >= pos_size:
                        close_leg(pos_size, exit_time, price)
                    else:
                        close_leg(half, exit_time, price)
                        tp_taken = True
                elif levels[1] is not None and price >= levels[1]:
                    # Completion band reached: close the remainder.
                    close_leg(pos_size, exit_time, price)
                # Between levels (or TP pending): hold.
            else:
                # Below the half level: trend-gate style full exit.
                close_leg(pos_size, exit_time, price)
        # HOLD: nothing to do.

    for bar in range(n):
        # 1) Evaluate at the open on the prior bar's fitted state.
        evaluate(opens[bar], bar)

        # 2) Append the new close (rolling window: drop the oldest),
        #    raise the refit flag, and refit.
        dates_buf.append(date_strings[bar])
        closes_buf.append(closes[bar])
        if capacity is not None and len(closes_buf) > capacity:
            dates_buf.popleft()
            closes_buf.popleft()
        refit_pending = True
        if refit_pending:
            refit()
            refit_pending = False

        # 3) Evaluate at the close (the fit includes this bar's close).
        evaluate(closes[bar], bar)

        # Mark-to-market at the bar's close.
        equity_values.append(cash_h + pos_size * closes[bar])
        exposure_flags.append(1 if pos_size > 0 else 0)

    # Force-close any open position at the last close (data end).
    if pos_size > 0:
        close_leg(pos_size, index[-1], closes[-1])

    return _build_result(
        strategy=strategy,
        ticker=ticker or strategy_ticker(data),
        index=index,
        closes=closes,
        start_cash=start_cash,
        equity=equity_values,
        exposure=exposure_flags,
        trades=trades_to_frame(trade_logs),
        risk_free_rate=risk_free_rate,
    )


def _fit_capacity(strategy: BaseStrategy) -> Optional[int]:
    """Rolling-window capacity in bars for the strategy's fit window.

    Derived from the strategy's declared ``required_lookback_years``
    (``years × 252`` plus a margin so calendar-based cutoffs always find
    a full window). ``None`` means unbounded (full history kept).

    Args:
        strategy: The strategy being backtested.

    Returns:
        Maximum number of bars retained in the fit window, or None.
    """
    years = getattr(strategy, "required_lookback_years", None)
    if not years:
        return None
    return int(years * TRADING_DAYS_PER_YEAR) + LOOKBACK_MARGIN_BARS


def _build_result(
    *,
    strategy: BaseStrategy,
    ticker: str,
    index: pd.DatetimeIndex,
    closes: np.ndarray,
    start_cash: float,
    equity: list[float],
    exposure: list[int],
    trades: pd.DataFrame,
    risk_free_rate: float,
) -> BacktestResult:
    """Assemble the BacktestResult from a completed loop run.

    Args:
        strategy: The strategy that was run (for its id).
        ticker: Ticker symbol.
        index: Bar timestamps.
        closes: Close prices (benchmark).
        start_cash: Initial capital.
        equity: Per-bar end-of-bar equity values.
        exposure: Per-bar position flags (1 = long).
        trades: Closed-trade log frame.
        risk_free_rate: Annual risk-free rate for the rf-adj Sharpe.

    Returns:
        Populated BacktestResult.
    """
    equity_series = pd.Series(equity, index=index, dtype=float)
    final = equity[-1]
    n = len(equity)
    growth = final / start_cash

    return_pct = (growth - 1.0) * 100.0
    annualized = (growth ** (TRADING_DAYS_PER_YEAR / n) - 1.0) * 100.0 if n else 0.0

    if n > 2:
        bar_returns = np.diff(equity) / np.asarray(equity[:-1])
        vol_ann = float(np.std(bar_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)
    else:
        vol_ann = float("nan")
    sharpe = annualized / vol_ann if vol_ann and vol_ann > 0 and not math.isnan(vol_ann) else float("nan")

    running_max = np.maximum.accumulate(np.asarray(equity))
    drawdowns = np.asarray(equity) / running_max - 1.0
    max_dd_pct = float(drawdowns.min() * 100.0) if n else 0.0

    pls = trades["pl"].to_numpy(dtype=float) if len(trades) else np.array([])
    win_rate = float((pls > 0).mean() * 100.0) if len(pls) else 0.0

    stats = {
        "start": index[0],
        "end": index[-1],
        "return_pct": return_pct,
        "benchmark_return_pct": float((closes[-1] / closes[0] - 1.0) * 100.0),
        "annualized_return_pct": annualized,
        "volatility_ann_pct": vol_ann,
        "sharpe": sharpe,
        "max_drawdown_pct": max_dd_pct,
        "exposure_pct": float(np.mean(exposure) * 100.0),
        "n_trades": int(len(trades)),
        "win_rate_pct": win_rate,
        "equity_final": final,
    }

    result = BacktestResult(
        ticker=ticker,
        strategy_id=strategy.strategy_id,
        equity_curve=equity_series,
        trades=trades,
        stats=stats,
        benchmark_return_pct=stats["benchmark_return_pct"],
        risk_free_rate=risk_free_rate,
    )
    result.rf_adjusted_sharpe = _rf_adjusted_sharpe(annualized, vol_ann, risk_free_rate)
    return result


def _rf_adjusted_sharpe(
    annualized: float, vol_ann: float, risk_free_rate: float
) -> Optional[float]:
    """Compute an excess-return Sharpe ratio.

    Args:
        annualized: Annualized return in percent.
        vol_ann: Annualized volatility in percent.
        risk_free_rate: Annual risk-free rate (decimal, e.g. 0.02).

    Returns:
        Adjusted Sharpe as float, or ``None`` if not computable.
    """
    if not vol_ann or vol_ann <= 0 or math.isnan(vol_ann):
        return None
    return float((annualized - risk_free_rate * 100.0) / vol_ann)


def _validate_data(data: pd.DataFrame) -> None:
    """Validate the OHLCV DataFrame shape required by the engine.

    Args:
        data: Candidate OHLCV DataFrame.

    Raises:
        ValueError: If empty or missing required columns/index.
    """
    required = {"Open", "High", "Low", "Close"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"OHLCV data missing columns: {sorted(missing)}")
    if len(data) == 0:
        raise ValueError("OHLCV data is empty")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("OHLCV data must have a DatetimeIndex")


def strategy_ticker(data: pd.DataFrame) -> str:
    """Best-effort ticker extraction from a DataFrame's name/metadata.

    Args:
        data: OHLCV DataFrame.

    Returns:
        Ticker string (empty if unknown).
    """
    name = getattr(data, "name", "") or ""
    return str(name).upper()