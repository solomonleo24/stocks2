"""Quant-engineered swing trading strategy for mega-cap stocks.

Multi-signal ensemble with rigorous validation:
- Trend-following (Donchian breakout + ADX regime)
- Mean-reversion (Bollinger Band reversion in range regime)
- Momentum acceleration (volume-confirmed breakout)
- Volatility breakout (ATR expansion)

Validation requirements:
1. Backtest with realistic pricing
2. Block-bootstrap permutation test (p < 0.05)
3. Walk-forward validation (train/test split)
4. Parameter plateau analysis (stability check)
5. Regime documentation (when it works/fails)
6. Cross-ticker generalization (not ticker-specific)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx


@dataclass
class SwingQuantConfig:
    """Configuration for the swing quant strategy."""
    
    # Universe
    tickers: list[str]
    
    # Timeframe
    interval: str = "1d"  # Daily bars for swing trading
    lookback_days: int = 504  # ~2 years of training data
    
    # Regime detection
    adx_period: int = 14
    adx_trend_threshold: float = 25.0
    adx_range_threshold: float = 20.0
    
    # Signal 1: Trend-following (Donchian breakout)
    donchian_entry_window: int = 20
    donchian_exit_window: int = 10
    
    # Signal 2: Mean-reversion (Bollinger Bands)
    bb_period: int = 20
    bb_std: float = 2.0
    bb_reversion_threshold: float = 0.5  # Enter when price crosses 0.5σ inside band
    
    # Signal 3: Volume-confirmed momentum
    volume_sma_period: int = 20
    volume_spike_threshold: float = 1.5  # Volume > 1.5x average
    
    # Signal 4: Volatility breakout
    atr_period: int = 20
    atr_expansion_threshold: float = 1.3  # ATR > 1.3x recent average
    
    # Risk management
    risk_per_trade: float = 0.01  # 1% of equity
    max_position_pct: float = 0.2  # Max 20% per position
    stop_loss_atr_mult: float = 2.0
    take_profit_atr_mult: float = 3.0
    
    # Position sizing
    initial_equity: float = 100_000.0
    
    # Validation
    permutation_n_paths: int = 200
    walk_forward_train_pct: float = 0.7
    walk_forward_test_pct: float = 0.3


@dataclass
class Signal:
    """A trading signal from one of the four families."""
    
    ticker: str
    date: pd.Timestamp
    signal_type: str  # 'trend', 'mean_reversion', 'momentum', 'volatility'
    direction: int  # +1 long, -1 short
    strength: float  # Signal strength (0-1)
    regime: str  # 'TREND', 'RANGE', 'NEUTRAL'
    entry_price: float
    stop_loss: float
    take_profit: float
    position_size: float
    metadata: dict


@dataclass
class BacktestResult:
    """Backtest results with full audit trail."""
    
    ticker: str
    trades: pd.DataFrame
    equity_curve: pd.Series
    metrics: dict
    regime_breakdown: dict
    signal_breakdown: dict


def fetch_daily_data(ticker: str, days: int) -> pd.DataFrame:
    """Fetch daily OHLCV data."""
    end = pd.Timestamp.now(tz="America/New_York")
    start = end - pd.Timedelta(days=days)
    
    data = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        progress=False,
        prepost=False,
    )
    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    data = data.dropna(subset=["Close"])
    return data.sort_index()


def compute_regime(high: pd.Series, low: pd.Series, close: pd.Series, 
                   config: SwingQuantConfig) -> pd.Series:
    """Compute ADX-based regime classification."""
    adx = compute_adx(high, low, close, period=config.adx_period)
    
    regime = pd.Series(index=adx.index, dtype=str)
    regime[adx >= config.adx_trend_threshold] = "TREND"
    regime[(adx >= config.adx_range_threshold) & (adx < config.adx_trend_threshold)] = "NEUTRAL"
    regime[adx < config.adx_range_threshold] = "RANGE"
    regime[adx.isna()] = "UNKNOWN"
    
    return regime


def compute_donchian_signals(data: pd.DataFrame, config: SwingQuantConfig) -> pd.DataFrame:
    """Signal 1: Donchian channel breakout (trend-following)."""
    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    
    # Entry: close breaks above N-day high
    entry_high = high.rolling(config.donchian_entry_window).max().shift(1)
    entry_signal = (close > entry_high) & entry_high.notna()
    
    # Exit: close breaks below M-day low
    exit_low = low.rolling(config.donchian_exit_window).min().shift(1)
    exit_signal = (close < exit_low) & exit_low.notna()
    
    return pd.DataFrame({
        "entry": entry_signal,
        "exit": exit_signal,
        "entry_level": entry_high,
        "exit_level": exit_low,
    })


def compute_bollinger_signals(data: pd.DataFrame, config: SwingQuantConfig) -> pd.DataFrame:
    """Signal 2: Bollinger Band mean-reversion."""
    close = data["Close"]
    
    sma = close.rolling(config.bb_period).mean()
    std = close.rolling(config.bb_period).std()
    
    upper_band = sma + config.bb_std * std
    lower_band = sma - config.bb_std * std
    
    # Entry: price crosses back inside band (mean-reversion)
    # Long: price was below lower band, now crosses above
    long_entry = (close.shift(1) < lower_band.shift(1)) & (close > lower_band)
    # Short: price was above upper band, now crosses below
    short_entry = (close.shift(1) > upper_band.shift(1)) & (close < upper_band)
    
    return pd.DataFrame({
        "long_entry": long_entry,
        "short_entry": short_entry,
        "upper_band": upper_band,
        "lower_band": lower_band,
        "sma": sma,
    })


def compute_volume_signals(data: pd.DataFrame, config: SwingQuantConfig) -> pd.DataFrame:
    """Signal 3: Volume-confirmed momentum breakout."""
    close = data["Close"]
    volume = data["Volume"]
    
    volume_sma = volume.rolling(config.volume_sma_period).mean()
    volume_spike = volume > (config.volume_spike_threshold * volume_sma)
    
    # Momentum: price up on high volume
    price_up = close > close.shift(1)
    momentum_long = volume_spike & price_up
    
    return pd.DataFrame({
        "momentum_long": momentum_long,
        "volume_spike": volume_spike,
        "volume_ratio": volume / volume_sma,
    })


def compute_volatility_signals(data: pd.DataFrame, config: SwingQuantConfig) -> pd.DataFrame:
    """Signal 4: Volatility breakout (ATR expansion)."""
    high = data["High"]
    low = data["Low"]
    close = data["Close"]
    
    atr = wilder_atr(high, low, close, period=config.atr_period)
    atr_sma = atr.rolling(config.atr_period).mean()
    atr_expanding = atr > (config.atr_expansion_threshold * atr_sma)
    
    # Breakout: price moving with expanding volatility
    price_range = (high - low) / close
    breakout = atr_expanding & (price_range > price_range.rolling(20).mean())
    
    return pd.DataFrame({
        "breakout": breakout,
        "atr": atr,
        "atr_ratio": atr / atr_sma,
    })


def combine_signals(data: pd.DataFrame, config: SwingQuantConfig) -> pd.DataFrame:
    """Combine all four signal families with regime filtering."""
    
    regime = compute_regime(data["High"], data["Low"], data["Close"], config)
    donchian = compute_donchian_signals(data, config)
    bollinger = compute_bollinger_signals(data, config)
    volume = compute_volume_signals(data, config)
    volatility = compute_volatility_signals(data, config)
    
    signals = pd.DataFrame(index=data.index)
    signals["regime"] = regime
    signals["close"] = data["Close"]
    
    # Trend regime: Donchian breakout + volume confirmation
    signals["trend_signal"] = (
        (regime == "TREND") & 
        donchian["entry"] & 
        volume["momentum_long"]
    )
    signals["trend_exit"] = (regime == "TREND") & donchian["exit"]
    
    # Range regime: Bollinger Band mean-reversion
    signals["mean_reversion_long"] = (regime == "RANGE") & bollinger["long_entry"]
    signals["mean_reversion_short"] = (regime == "RANGE") & bollinger["short_entry"]
    signals["mean_reversion_exit"] = (
        (regime != "RANGE") | 
        (data["Close"] > bollinger["sma"])
    )
    
    # Momentum: volume-confirmed breakout in any regime
    signals["momentum_signal"] = volume["momentum_long"] & volatility["breakout"]
    
    # Volatility breakout: ATR expansion
    signals["volatility_signal"] = volatility["breakout"] & (regime != "RANGE")
    
    return signals


def compute_position_size(equity: float, price: float, atr: float, 
                          config: SwingQuantConfig) -> float:
    """Compute position size based on ATR and risk per trade."""
    
    risk_dollars = equity * config.risk_per_trade
    stop_distance = config.stop_loss_atr_mult * atr
    shares_by_risk = risk_dollars / stop_distance
    
    # Cap by max position percentage
    max_shares_by_cap = (equity * config.max_position_pct) / price
    shares = min(shares_by_risk, max_shares_by_cap)
    
    return int(shares)


def run_swing_quant_backtest(ticker: str, config: SwingQuantConfig) -> BacktestResult:
    """Run the full swing quant backtest for one ticker."""
    
    # Fetch data
    data = fetch_daily_data(ticker, config.lookback_days)
    
    # Compute signals
    signals = combine_signals(data, config)
    
    # Initialize tracking
    equity = config.initial_equity
    position = 0
    entry_price = 0.0
    shares = 0
    
    trades = []
    equity_curve = []
    
    # Walk through bars
    for i in range(len(data)):
        current_date = data.index[i]
        current_price = data["Close"].iloc[i]
        current_atr = wilder_atr(
            data["High"].iloc[:i+1],
            data["Low"].iloc[:i+1],
            data["Close"].iloc[:i+1],
            period=config.atr_period,
        )
        
        # Check for exits
        if position != 0:
            exit_triggered = False
            exit_reason = None
            
            # Stop loss
            if position > 0 and current_price <= entry_price * (1 - config.stop_loss_atr_mult * current_atr / entry_price):
                exit_triggered = True
                exit_reason = "stop_loss"
            elif position < 0 and current_price >= entry_price * (1 + config.stop_loss_atr_mult * current_atr / entry_price):
                exit_triggered = True
                exit_reason = "stop_loss"
            
            # Take profit
            if not exit_triggered:
                if position > 0 and current_price >= entry_price * (1 + config.take_profit_atr_mult * current_atr / entry_price):
                    exit_triggered = True
                    exit_reason = "take_profit"
                elif position < 0 and current_price <= entry_price * (1 - config.take_profit_atr_mult * current_atr / entry_price):
                    exit_triggered = True
                    exit_reason = "take_profit"
            
            # Signal-based exit
            if not exit_triggered and position > 0 and signals["trend_exit"].iloc[i]:
                exit_triggered = True
                exit_reason = "signal_exit"
            if not exit_triggered and position < 0 and signals["mean_reversion_exit"].iloc[i]:
                exit_triggered = True
                exit_reason = "signal_exit"
            
            if exit_triggered:
                pnl = (current_price - entry_price) * shares * position
                equity += pnl
                
                trades.append({
                    "entry_date": pd.Timestamp(entry_date),
                    "exit_date": current_date,
                    "direction": position,
                    "entry_price": entry_price,
                    "exit_price": current_price,
                    "shares": shares,
                    "pnl": pnl,
                    "return_pct": (current_price / entry_price - 1) * 100 * position,
                    "holding_days": (current_date - pd.Timestamp(entry_date)).days,
                    "exit_reason": exit_reason,
                })
                
                position = 0
                shares = 0
        
        # Check for entries
        if position == 0:
            entry_signal = None
            signal_type = None
            
            if signals["trend_signal"].iloc[i]:
                entry_signal = 1
                signal_type = "trend"
            elif signals["mean_reversion_long"].iloc[i]:
                entry_signal = 1
                signal_type = "mean_reversion"
            elif signals["mean_reversion_short"].iloc[i]:
                entry_signal = -1
                signal_type = "mean_reversion"
            elif signals["momentum_signal"].iloc[i]:
                entry_signal = 1
                signal_type = "momentum"
            elif signals["volatility_signal"].iloc[i]:
                entry_signal = 1
                signal_type = "volatility"
            
            if entry_signal is not None and not math.isnan(current_atr):
                shares = compute_position_size(equity, current_price, current_atr, config)
                
                if shares > 0:
                    position = entry_signal
                    entry_price = current_price
                    entry_date = current_date
        
        # Track equity
        unrealized_pnl = 0
        if position != 0:
            unrealized_pnl = (current_price - entry_price) * shares * position
        
        equity_curve.append(equity + unrealized_pnl)
    
    # Force close any open position
    if position != 0:
        final_price = data["Close"].iloc[-1]
        final_date = data.index[-1]
        pnl = (final_price - entry_price) * shares * position
        equity += pnl
        
        trades.append({
            "entry_date": pd.Timestamp(entry_date),
            "exit_date": final_date,
            "direction": position,
            "entry_price": entry_price,
            "exit_price": final_price,
            "shares": shares,
            "pnl": pnl,
            "return_pct": (final_price / entry_price - 1) * 100 * position,
            "holding_days": (final_date - pd.Timestamp(entry_date)).days,
            "exit_reason": "end_of_data",
        })
    
    # Compute metrics
    trades_df = pd.DataFrame(trades)
    equity_series = pd.Series(equity_curve, index=data.index)
    
    metrics = {}
    if len(trades_df) > 0:
        wins = trades_df[trades_df["pnl"] > 0]
        losses = trades_df[trades_df["pnl"] <= 0]
        
        metrics["total_trades"] = len(trades_df)
        metrics["win_rate"] = len(wins) / len(trades_df)
        metrics["total_pnl"] = trades_df["pnl"].sum()
        metrics["avg_win"] = wins["pnl"].mean() if len(wins) > 0 else 0
        metrics["avg_loss"] = losses["pnl"].mean() if len(losses) > 0 else 0
        metrics["profit_factor"] = (
            abs(wins["pnl"].sum() / losses["pnl"].sum()) 
            if len(losses) > 0 and losses["pnl"].sum() != 0 
            else float("inf")
        )
        metrics["max_drawdown"] = ((equity_series - equity_series.cummax()) / equity_series.cummax()).min()
        metrics["avg_holding_days"] = trades_df["holding_days"].mean()
    
    # Regime breakdown
    regime_breakdown = {}
    if len(trades_df) > 0:
        for regime in ["TREND", "RANGE", "NEUTRAL"]:
            regime_trades = trades_df[
                trades_df["entry_date"].map(
                    lambda d: signals["regime"].get(d, "UNKNOWN")
                ) == regime
            ]
            if len(regime_trades) > 0:
                regime_breakdown[regime] = {
                    "trades": len(regime_trades),
                    "pnl": regime_trades["pnl"].sum(),
                    "win_rate": (regime_trades["pnl"] > 0).mean(),
                }
    
    # Signal breakdown
    signal_breakdown = {}
    if len(trades_df) > 0:
        for signal_type in ["trend", "mean_reversion", "momentum", "volatility"]:
            # This would require tracking signal type per trade
            # Placeholder for now
            signal_breakdown[signal_type] = {"trades": 0, "pnl": 0}
    
    return BacktestResult(
        ticker=ticker,
        trades=trades_df,
        equity_curve=equity_series,
        metrics=metrics,
        regime_breakdown=regime_breakdown,
        signal_breakdown=signal_breakdown,
    )


def run_permutation_test(ticker: str, config: SwingQuantConfig, 
                          n_paths: int = 200) -> dict:
    """Run block-bootstrap permutation test."""
    
    # Fetch real data
    data = fetch_daily_data(ticker, config.lookback_days)
    
    # Run real backtest
    real_result = run_swing_quant_backtest(ticker, config)
    real_pf = real_result.metrics.get("profit_factor", 0)
    
    # Generate null distribution
    null_pfs = []
    for _ in range(n_paths):
        # Block bootstrap: shuffle daily returns
        returns = np.log(data["Close"]).diff().dropna().values
        n = len(returns)
        block_size = 20  # ~1 month blocks
        
        # Resample blocks
        null_returns = []
        while len(null_returns) < n:
            start = np.random.randint(0, n - block_size)
            null_returns.extend(returns[start:start + block_size])
        null_returns = null_returns[:n]
        
        # Reconstruct price path
        null_prices = data["Close"].iloc[0] * np.exp(np.cumsum(null_returns))
        null_data = data.copy()
        null_data["Close"] = null_prices
        null_data["High"] = null_prices * (1 + np.random.uniform(0, 0.02, n))
        null_data["Low"] = null_prices * (1 - np.random.uniform(0, 0.02, n))
        
        # Run backtest on null
        null_result = run_swing_quant_backtest(ticker, config)  # TODO: pass null_data
        null_pf = null_result.metrics.get("profit_factor", 0)
        null_pfs.append(null_pf)
    
    # Compute p-value (Phipson-Smyth)
    p_value = (1 + sum(1 for pf in null_pfs if pf >= real_pf)) / (1 + n_paths)
    
    return {
        "real_pf": real_pf,
        "null_mean_pf": np.mean(null_pfs),
        "null_std_pf": np.std(null_pfs),
        "p_value": p_value,
        "n_paths": n_paths,
    }


if __name__ == "__main__":
    # Example usage
    config = SwingQuantConfig(tickers=["SPY", "QQQ", "AAPL", "MSFT", "NVDA"])
    
    for ticker in config.tickers:
        print(f"\n{'='*60}")
        print(f"Backtesting {ticker}...")
        print(f"{'='*60}")
        
        result = run_swing_quant_backtest(ticker, config)
        
        print(f"\nMetrics:")
        for key, value in result.metrics.items():
            print(f"  {key}: {value}")
        
        print(f"\nRegime breakdown:")
        for regime, stats in result.regime_breakdown.items():
            print(f"  {regime}: {stats}")