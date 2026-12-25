"""Swing trading backtester — 1h bars with classic turtle sizing and exits.

Extends the oscillator breakout system to a longer timeframe (1h bars) with
classic turtle-style position sizing (ATR-based) and trailing stops (10-day
Donchian low or ATR trail).

Usage::

    python -m src.strategy.turtle_rev.backtest_swing --ticker SPY
    python -m src.strategy.turtle_rev.backtest_swing --ticker AAPL --days 365

Key differences from the 5m system:

- **Timeframe:** 1h bars instead of 5m (Yahoo Finance caps at ~730 days)
- **Position sizing:** ATR-based (``shares = floor(risk_pct * equity / (2 * N))``)
  instead of fixed dollar budgets
- **Exits:** Trailing stops (10-day Donchian low or ATR trail) instead of
  fixed TP/SL/expiry
- **Holding period:** Swing trades (1-5+ days) instead of intraday

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx, map_adx_to_index


def wilder_atr_series(
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Wilder-smoothed ATR as a time series.

    Args:
        highs: High prices.
        lows: Low prices.
        closes: Close prices.
        period: ATR lookback period (default: 20).

    Returns:
        Series of ATR values aligned with input index.
    """
    # Use the single-value wilder_atr on rolling windows
    atr_values = []
    for i in range(len(closes)):
        if i < period:
            atr_values.append(np.nan)
        else:
            # Compute ATR on the window ending at i
            h_window = highs.iloc[i - period : i + 1]
            l_window = lows.iloc[i - period : i + 1]
            c_window = closes.iloc[i - period : i + 1]
            atr_val = wilder_atr(h_window, l_window, c_window, period)
            atr_values.append(atr_val)

    return pd.Series(atr_values, index=closes.index)


@dataclass
class SwingConfig:
    """Configuration for the swing trading backtester.

    Args:
        interval: Bar interval (default: "30m"). Options: "30m", "1h".
        days: Trailing calendar days of data to fetch.
        equity: Starting equity for position sizing.
        risk_pct: Fraction of equity risked per unit (default: 0.01 = 1%).
        atr_window: ATR lookback period for N (default: 20).
        atr_trail_mult: ATR multiplier for trailing stop (default: 2.0).
        exit_mode: Exit strategy — "donchian_low" or "atr_trail".
        donchian_low_window: Lookback for Donchian low exit (default: 10).
        osc_span: Oscillator EMA span (default: 30).
        bound_mult: Bound multiplier for expected amplitude (default: 3.0).
        breakout_n: Consecutive closes outside bound for breakout (default: 2).
        velocity_threshold: Minimum velocity (|v|) multiple of sigma_v for entry (default: 0.0 = off).
        use_adx_gate: Whether to gate on ADX (default: True).
        adx_threshold: ADX threshold for trend confirmation (default: 35.0).
    """

    interval: str = "30m"
    days: int = 365
    equity: float = 100_000.0
    risk_pct: float = 0.01
    atr_window: int = 20
    atr_trail_mult: float = 2.0
    exit_mode: str = "donchian_low"
    donchian_low_window: int = 10
    osc_span: int = 30
    bound_mult: float = 3.0
    breakout_n: int = 2
    velocity_threshold: float = 0.0  # 0.0 = off, otherwise |v| > threshold * sigma_v
    use_adx_gate: bool = True
    adx_threshold: float = 25.0  # Relaxed from 35 to 25


@dataclass
class SwingPosition:
    """An open swing position.

    Attributes:
        entry_date: Date of entry.
        entry_price: Price at entry.
        shares: Number of shares.
        n_atr: ATR value at entry (for stop calculation).
        peak_price: Highest price since entry (for trailing stop).
        stop_price: Current stop level.
    """

    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    n_atr: float
    peak_price: float
    stop_price: float

    @property
    def pnl(self) -> float:
        """Unrealized P&L."""
        return (self.peak_price - self.entry_price) * self.shares

    @property
    def return_pct(self) -> float:
        """Return since entry (using peak price)."""
        return (self.peak_price / self.entry_price - 1.0) * 100.0


def fetch_hourly_data(ticker: str, days: int, interval: str = "30m") -> pd.DataFrame:
    """Fetch intraday OHLCV data from Yahoo Finance.

    Args:
        ticker: Ticker symbol.
        days: Number of trailing calendar days.
        interval: Bar interval ("30m" or "1h").

    Returns:
        DataFrame with Open, High, Low, Close, Volume columns.
    """
    end = pd.Timestamp.now(tz="America/New_York")
    start = end - pd.Timedelta(days=days)

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        prepost=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.dropna(subset=["Close"])
    if raw.empty:
        raise RuntimeError(
            f"no {ticker} {interval} bars returned for {days} days"
        )

    print(
        f"{ticker} {interval}: {len(raw)} bars  {raw.index[0]} -> {raw.index[-1]}",
        file=None,  # stderr
    )

    return raw.sort_index()


def fetch_daily_adx(ticker: str, close_index: pd.DatetimeIndex) -> pd.Series | None:
    """Fetch daily OHLC and compute Wilder ADX(14), mapped onto the intraday index.

    Args:
        ticker: Ticker symbol.
        close_index: Intraday close index to align the mapped ADX to.

    Returns:
        ADX series aligned to ``close_index``, or None on fetch failure.
    """
    end = pd.Timestamp.now(tz="America/New_York")
    start = end - pd.Timedelta(days=400)  # Warm-up margin for Wilder(14)

    d = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        prepost=False,
    )

    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)

    d = d.dropna(subset=["High", "Low", "Close"])
    if d.empty:
        return None

    adx = compute_adx(d["High"], d["Low"], d["Close"], period=14)
    return map_adx_to_index(adx, close_index)


def compute_features_1h(
    close: pd.Series,
    *,
    osc_span: int = 30,
    bound_mult: float = 3.0,
    breakout_n: int = 2,
) -> pd.DataFrame:
    """Compute oscillator features adjusted for 1h bars.

    Args:
        close: 1h close prices.
        osc_span: EMA span for oscillator (1h bars).
        bound_mult: Bound multiplier.
        breakout_n: Consecutive closes for breakout.

    Returns:
        DataFrame with oscillator features.
    """
    # For 1h bars, we need to adjust windows to match time-equivalent periods
    # 5m bars: osc_span=30 → ~2.5 days (30 bars * 5 min / 390 min per day)
    # 1h bars: osc_span=30 → 30 hours ≈ 3.75 trading days (7.5h/day)

    # Use the same feature computation but with 1h-appropriate defaults
    from src.strategy.turtle_rev.features import compute_oscillator_features

    # Adjust bound_window for 1h bars (~2 days = 48 bars for 7.5h trading day)
    bound_window = 48  # ~2 trading days of 1h bars

    # Adjust vol_window for 1h bars (~1 day = 24 bars)
    vol_window = 24

    feats = compute_oscillator_features(
        close,
        ema_span=osc_span,
        sma_span=200,  # Keep SMA200 for drift anchor
        bound_window=bound_window,
        vol_window=vol_window,
        bound_mult=bound_mult,
        breakout_n=breakout_n,
    )

    return feats


def compute_donchian_low(
    low: pd.Series,
    window: int = 10,
) -> pd.Series:
    """Compute rolling Donchian low.

    Args:
        low: Low prices (1h bars).
        window: Lookback window in bars.

    Returns:
        Rolling minimum of low prices.
    """
    return low.rolling(window, min_periods=window).min()


def compute_atr_trail_stop(
    close: pd.Series,
    atr: pd.Series,
    mult: float = 2.0,
) -> pd.Series:
    """Compute ATR trailing stop.

    The trailing stop moves up with the peak price but never down.

    Args:
        close: Close prices.
        atr: ATR values.
        mult: ATR multiplier.

    Returns:
        Trailing stop levels.
    """
    peak = close.cummax()
    stop = peak - (mult * atr)

    # Ensure stop only moves up (ratchet)
    stop = stop.cummax()

    return stop


def run_swing_backtest(
    data: pd.DataFrame,
    config: SwingConfig,
    adx_series: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Run the swing trading backtest.

    Args:
        data: OHLCV data with DatetimeIndex.
        config: Swing configuration.
        adx_series: Optional pre-computed ADX series (will fetch if None and gate enabled).

    Returns:
        (trades_df, equity_series) — trade ledger and equity curve.
    """
    close = data["Close"]
    high = data["High"]
    low = data["Low"]

    # Compute features
    feats = compute_features_1h(
        close,
        osc_span=config.osc_span,
        bound_mult=config.bound_mult,
        breakout_n=config.breakout_n,
    )

    # Compute ATR series
    atr = wilder_atr_series(high, low, close, period=config.atr_window)

    # Compute exit levels
    if config.exit_mode == "donchian_low":
        exit_level = compute_donchian_low(low, window=config.donchian_low_window)
    else:  # atr_trail
        exit_level = compute_atr_trail_stop(close, atr, mult=config.atr_trail_mult)

    # State tracking
    equity = config.equity
    equity_curve = []
    trades = []
    current_position: Optional[SwingPosition] = None

    # Walk through bars
    for i in range(len(close)):
        current_price = close.iloc[i]
        current_date = close.index[i]
        current_atr = atr.iloc[i]

        # Check for exit signal
        if current_position is not None:
            # Update peak price
            current_position.peak_price = max(current_position.peak_price, current_price)

            # Check exit condition
            should_exit = False
            exit_reason = None

            if config.exit_mode == "donchian_low":
                if current_price < exit_level.iloc[i]:
                    should_exit = True
                    exit_reason = "donchian_breakdown"
            else:  # atr_trail
                if current_price < current_position.stop_price:
                    should_exit = True
                    exit_reason = "atr_trail_stop"

            # Execute exit
            if should_exit:
                exit_price = current_price
                pnl = (exit_price - current_position.entry_price) * current_position.shares

                holding_hours = (current_date - current_position.entry_date).total_seconds() / 3600.0
                # For 1h bars, convert to trading days (7.5 hours per day)
                holding_days = holding_hours / 7.5

                trades.append({
                    "entry_date": current_position.entry_date,
                    "entry_price": current_position.entry_price,
                    "exit_date": current_date,
                    "exit_price": exit_price,
                    "shares": current_position.shares,
                    "pnl": pnl,
                    "return_pct": (exit_price / current_position.entry_price - 1.0) * 100.0,
                    "holding_hours": holding_hours,
                    "holding_days": holding_days,
                    "exit_reason": exit_reason,
                })

                equity += pnl
                current_position = None

        # Check for entry signal (oscillator breakout)
        if current_position is None:
            breakout = bool(feats["breakout"].iloc[i])

            # ADX gate (if enabled)
            adx_ok = True
            if config.use_adx_gate and adx_series is not None:
                adx_value = adx_series.iloc[i] if i < len(adx_series) else None
                if adx_value is not None and not math.isnan(adx_value):
                    adx_ok = adx_value >= config.adx_threshold
                # If ADX is NaN, fail open (allow entry)

            # Velocity threshold gate (if enabled)
            velocity_ok = True
            if config.velocity_threshold > 0.0:
                v = feats["v"].iloc[i]
                sig_v = feats["sig_v"].iloc[i]
                if not (math.isnan(v) or math.isnan(sig_v)):
                    velocity_ok = abs(v) > config.velocity_threshold * sig_v
                # If NaN, allow entry (fail open)

            if breakout and adx_ok and velocity_ok and not math.isnan(current_atr):
                # ATR-based position sizing
                n = current_atr
                risk_dollars = equity * config.risk_pct
                shares = int(risk_dollars / (2 * n))

                if shares > 0:
                    # Set initial stop
                    if config.exit_mode == "donchian_low":
                        initial_stop = exit_level.iloc[i]
                    else:  # atr_trail
                        initial_stop = current_price - (config.atr_trail_mult * n)

                    current_position = SwingPosition(
                        entry_date=current_date,
                        entry_price=current_price,
                        shares=shares,
                        n_atr=n,
                        peak_price=current_price,
                        stop_price=initial_stop,
                    )

        # Track equity
        unrealized_pnl = 0.0
        if current_position is not None:
            unrealized_pnl = (current_price - current_position.entry_price) * current_position.shares

        equity_curve.append(equity + unrealized_pnl)

    # Force close any open position at the end
    if current_position is not None:
        exit_price = close.iloc[-1]
        exit_date = close.index[-1]
        pnl = (exit_price - current_position.entry_price) * current_position.shares

        holding_hours = (exit_date - current_position.entry_date).total_seconds() / 3600.0
        holding_days = holding_hours / 7.5

        trades.append({
            "entry_date": current_position.entry_date,
            "entry_price": current_position.entry_price,
            "exit_date": exit_date,
            "exit_price": exit_price,
            "shares": current_position.shares,
            "pnl": pnl,
            "return_pct": (exit_price / current_position.entry_price - 1.0) * 100.0,
            "holding_hours": holding_hours,
            "holding_days": holding_days,
            "exit_reason": "end_of_data",
        })

        equity += pnl

    # Convert to DataFrames
    trades_df = pd.DataFrame(trades)
    equity_series = pd.Series(equity_curve, index=close.index)

    return trades_df, equity_series


def print_summary(trades_df: pd.DataFrame, equity_series: pd.Series, config: SwingConfig) -> None:
    """Print performance summary.

    Args:
        trades_df: Trade ledger.
        equity_series: Equity curve.
        config: Configuration used.
    """
    print("\n" + "=" * 60)
    print("SWING TEST RESULTS — 1h Bars, ATR Sizing")
    print("=" * 60)

    if trades_df.empty:
        print("No trades executed.")
        return

    # Overall metrics
    total_pnl = trades_df["pnl"].sum()
    total_return = (total_pnl / config.equity) * 100.0
    n_trades = len(trades_df)

    print(f"\nTotal P&L: ${total_pnl:,.2f} ({total_return:.2f}% of equity)")
    print(f"Total trades: {n_trades}")

    if n_trades > 0:
        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] <= 0]

        win_rate = len(wins) / n_trades * 100.0
        avg_win = wins["pnl"].mean() if len(wins) > 0 else 0.0
        avg_loss = losses["pnl"].mean() if len(losses) > 0 else 0.0
        avg_holding_hours = trades_df["holding_hours"].mean()
        avg_holding_days = trades_df["holding_days"].mean()

        print(f"Win rate: {win_rate:.1f}% ({len(wins)} wins, {len(losses)} losses)")
        print(f"Avg win: ${avg_win:,.2f}")
        print(f"Avg loss: ${avg_loss:,.2f}")
        print(f"Avg holding period: {avg_holding_days:.1f} days ({avg_holding_hours:.0f} hours)")

        # Profit factor
        gross_wins = wins["pnl"].sum() if len(wins) > 0 else 0.0
        gross_losses = abs(losses["pnl"].sum()) if len(losses) > 0 else 0.0
        pf = gross_wins / gross_losses if gross_losses > 0 else float("inf")
        print(f"Profit factor: {pf:.2f}")

    # Equity curve metrics
    peak = equity_series.cummax()
    drawdown = (equity_series - peak) / peak
    max_dd = drawdown.min() * 100.0
    print(f"Max drawdown: {max_dd:.2f}%")

    # Exit reasons
    print("\nExit reasons:")
    for reason, group in trades_df.groupby("exit_reason"):
        print(f"  {reason}: {len(group)} trades, ${group['pnl'].sum():,.2f}")

    print("\n" + "=" * 60)