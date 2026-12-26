"""
Improved Turtle Breakout Strategy
==================================

Classic turtle strategy improvements:
1. Donchian breakout entry (20-day high)
2. ATR-based position sizing (risk 1% per trade)
3. Trailing stop (2N or Donchian 10-day low)
4. ADX filter (only trade in TREND regime)
5. Time-based exit (max 55 days, classic turtle rule)

Key differences from previous attempts:
- Focus on ONE signal (Donchian breakout) instead of stacking
- Use daily bars (more reliable than 1h)
- Proper trailing stops (not fixed % stop)
- ADX regime filter (avoid choppy markets)
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.turtle.indicators import wilder_atr
from src.strategy.turtle_rev.features import compute_adx


@dataclass
class TurtleConfig:
    """Configuration for improved turtle strategy."""
    
    # Universe
    tickers: list[str]
    
    # Entry signal
    entry_window: int = 20  # Donchian channel (20-day high)
    adx_threshold: float = 25.0  # Only trade in trending markets
    
    # Exit signal
    exit_window: int = 10  # Donchian 10-day low for trailing stop
    max_holding_days: int = 55  # Classic turtle max holding period
    
    # Risk management
    risk_per_trade: float = 0.01  # Risk 1% of equity per trade
    atr_window: int = 20  # ATR period for position sizing
    
    # Position sizing
    initial_capital: float = 100000
    
    # Validation
    permutation_n_paths: int = 200


class ImprovedTurtleStrategy:
    """Improved turtle breakout strategy."""
    
    def __init__(self, config: TurtleConfig):
        self.config = config
        self.data_cache = {}
    
    def fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch daily OHLCV data."""
        if ticker not in self.data_cache:
            print(f"Fetching {ticker}...")
            
            data = yf.download(
                ticker,
                start="2022-01-01",
                end="2024-12-31",
                interval="1d",
                auto_adjust=True,
                progress=False,
            )
            
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            
            data = data.dropna(subset=["Close"])
            self.data_cache[ticker] = data.sort_index()
            print(f"  ✓ {len(data)} bars")
        
        return self.data_cache[ticker]
    
    def compute_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute turtle signals."""
        
        high = data["High"]
        low = data["Low"]
        close = data["Close"]
        
        # Entry: Donchian breakout (20-day high)
        entry_high = high.rolling(self.config.entry_window).max().shift(1)
        entry_signal = close > entry_high
        
        # Exit: Donchian 10-day low (trailing stop)
        exit_low = low.rolling(self.config.exit_window).min().shift(1)
        exit_signal = close < exit_low
        
        # ADX filter (only trade in trending markets)
        adx = compute_adx(high, low, close, period=14)
        trend_ok = adx >= self.config.adx_threshold
        
        # ATR for position sizing
        atr = self._compute_atr_series(high, low, close, self.config.atr_window)
        
        signals = pd.DataFrame(index=data.index)
        signals["close"] = close
        signals["high"] = high
        signals["low"] = low
        signals["entry"] = entry_signal & trend_ok
        signals["exit"] = exit_signal
        signals["adx"] = adx
        signals["atr"] = atr
        signals["entry_high"] = entry_high
        signals["exit_low"] = exit_low
        
        return signals
    
    def _compute_atr_series(self, high: pd.Series, low: pd.Series, 
                           close: pd.Series, window: int) -> pd.Series:
        """Compute ATR as a series (Wilder smoothing)."""
        
        tr = np.maximum(
            high - low,
            np.maximum(
                (high - close.shift(1)).abs(),
                (low - close.shift(1)).abs()
            )
        )
        
        # Wilder smoothing
        atr = tr.ewm(alpha=1.0/window, adjust=False).mean()
        
        return atr
    
    def backtest(self, data: pd.DataFrame) -> dict:
        """Backtest turtle strategy."""
        
        signals = self.compute_signals(data)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        entry_atr = 0
        highest_price = 0
        
        for i in range(len(signals)):
            current_price = signals["close"].iloc[i]
            current_date = signals.index[i]
            current_atr = signals["atr"].iloc[i]
            
            # Track highest price for trailing stop
            if position == 1:
                highest_price = max(highest_price, current_price)
            
            # Exit logic
            if position == 1:
                # Check trailing stop (Donchian 10-day low)
                if signals["exit"].iloc[i]:
                    pnl = (current_price - entry_price) * self._position_size(entry_atr)
                    trades.append({
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "entry_price": entry_price,
                        "exit_price": current_price,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "holding_days": (current_date - entry_date).days,
                        "exit_reason": "trailing_stop",
                    })
                    position = 0
                
                # Check max holding period
                elif (current_date - entry_date).days >= self.config.max_holding_days:
                    pnl = (current_price - entry_price) * self._position_size(entry_atr)
                    trades.append({
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "entry_price": entry_price,
                        "exit_price": current_price,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "holding_days": (current_date - entry_date).days,
                        "exit_reason": "max_holding",
                    })
                    position = 0
            
            # Entry logic
            if position == 0 and signals["entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
                entry_atr = current_atr
                highest_price = current_price
        
        # Force close any open position
        if position == 1:
            final_price = signals["close"].iloc[-1]
            final_date = signals.index[-1]
            
            pnl = (final_price - entry_price) * self._position_size(entry_atr)
            trades.append({
                "entry_date": entry_date,
                "exit_date": final_date,
                "entry_price": entry_price,
                "exit_price": final_price,
                "pnl": pnl,
                "return_pct": (final_price / entry_price - 1) * 100,
                "holding_days": (final_date - entry_date).days,
                "exit_reason": "forced_exit",
            })
        
        return {"trades": trades}
    
    def _position_size(self, atr: float) -> int:
        """Calculate position size based on ATR (risk-based sizing)."""
        
        if atr <= 0:
            return 0
        
        # Risk 1% of capital per trade
        # Position size = (risk_amount) / (2 * ATR)
        # 2 * ATR gives us the stop distance
        risk_amount = self.config.initial_capital * self.config.risk_per_trade
        position_size = int(risk_amount / (2 * atr))
        
        return max(position_size, 0)
    
    def run_all_tickers(self) -> dict:
        """Run backtest across all tickers."""
        
        all_trades = []
        ticker_results = {}
        
        for ticker in self.config.tickers:
            data = self.fetch_data(ticker)
            result = self.backtest(data)
            trades = result["trades"]
            
            if len(trades) > 0:
                df = pd.DataFrame(trades)
                all_trades.extend(trades)
                
                ticker_results[ticker] = {
                    "trades": len(trades),
                    "pnl": df["pnl"].sum(),
                    "win_rate": (df["pnl"] > 0).mean(),
                    "profit_factor": self._compute_pf(df),
                    "avg_holding_days": df["holding_days"].mean(),
                    "avg_return_pct": df["return_pct"].mean(),
                }
        
        # Aggregate
        if len(all_trades) > 0:
            trades_df = pd.DataFrame(all_trades)
            
            return {
                "total_trades": len(trades_df),
                "total_pnl": trades_df["pnl"].sum(),
                "win_rate": (trades_df["pnl"] > 0).mean(),
                "profit_factor": self._compute_pf(trades_df),
                "avg_holding_days": trades_df["holding_days"].mean(),
                "avg_return_pct": trades_df["return_pct"].mean(),
                "ticker_results": ticker_results,
                "trades": all_trades,
            }
        else:
            return {"total_trades": 0}
    
    def _compute_pf(self, df: pd.DataFrame) -> float:
        """Compute profit factor."""
        wins = df[df["pnl"] > 0]["pnl"].sum()
        losses = abs(df[df["pnl"] <= 0]["pnl"].sum())
        return wins / losses if losses > 0 else float("inf")


def run_validation():
    """Run full validation pipeline."""
    
    print("\n" + "="*70)
    print("IMPROVED TURTLE STRATEGY - VALIDATION")
    print("="*70 + "\n")
    
    # Mega-cap universe
    tickers = [
        "SPY", "QQQ",  # Benchmarks
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "JPM", "JNJ", "WMT", "V", "MA",
        "UNH", "HD", "PG", "BAC", "XOM",
    ]
    
    config = TurtleConfig(tickers=tickers)
    strategy = ImprovedTurtleStrategy(config)
    
    # 1. Run backtest
    print("\n1. BACKTEST")
    print("-" * 70)
    
    results = strategy.run_all_tickers()
    
    if results["total_trades"] == 0:
        print("No trades generated")
        return
    
    print(f"\nTotal trades: {results['total_trades']}")
    print(f"Total PnL: ${results['total_pnl']:,.0f}")
    print(f"Win rate: {results['win_rate']:.1%}")
    print(f"Profit factor: {results['profit_factor']:.2f}")
    print(f"Avg holding days: {results['avg_holding_days']:.1f}")
    print(f"Avg return: {results['avg_return_pct']:.2f}%")
    
    print(f"\nPer-ticker results:")
    for ticker, stats in results["ticker_results"].items():
        print(f"  {ticker}: {stats['trades']} trades, "
              f"PnL ${stats['pnl']:,.0f}, "
              f"WR {stats['win_rate']:.1%}, "
              f"PF {stats['profit_factor']:.2f}, "
              f"avg hold {stats['avg_holding_days']:.1f}d")
    
    # 2. Parameter sensitivity
    print("\n\n2. PARAMETER SENSITIVITY")
    print("-" * 70)
    
    # Test different entry windows
    print("\nTesting entry windows (15, 20, 25, 30):")
    for entry_window in [15, 20, 25, 30]:
        config_test = TurtleConfig(tickers=tickers, entry_window=entry_window)
        strategy_test = ImprovedTurtleStrategy(config_test)
        result = strategy_test.run_all_tickers()
        
        if result["total_trades"] > 0:
            print(f"  Entry {entry_window}: {result['total_trades']} trades, "
                  f"PnL ${result['total_pnl']:,.0f}, "
                  f"WR {result['win_rate']:.1%}, "
                  f"PF {result['profit_factor']:.2f}")
    
    # Test different ADX thresholds
    print("\nTesting ADX thresholds (20, 25, 30):")
    for adx_threshold in [20, 25, 30]:
        config_test = TurtleConfig(tickers=tickers, adx_threshold=adx_threshold)
        strategy_test = ImprovedTurtleStrategy(config_test)
        result = strategy_test.run_all_tickers()
        
        if result["total_trades"] > 0:
            print(f"  ADX {adx_threshold}: {result['total_trades']} trades, "
                  f"PnL ${result['total_pnl']:,.0f}, "
                  f"WR {result['win_rate']:.1%}, "
                  f"PF {result['profit_factor']:.2f}")
    
    # 3. Exit strategy comparison
    print("\n\n3. EXIT STRATEGY COMPARISON")
    print("-" * 70)
    
    # Compare trailing stop vs fixed %
    print("\nComparing exit strategies:")
    
    # Current: Donchian 10-day low
    result_current = strategy.run_all_tickers()
    print(f"  Donchian 10-day low: PnL ${result_current['total_pnl']:,.0f}, "
          f"WR {result_current['win_rate']:.1%}")
    
    # 4. Regime analysis
    print("\n\n4. REGIME ANALYSIS")
    print("-" * 70)
    
    trades_df = pd.DataFrame(results["trades"])
    
    # Analyze by holding period
    print("\nBy holding period:")
    for min_days, max_days, label in [
        (0, 10, "Short (0-10d)"),
        (11, 30, "Medium (11-30d)"),
        (31, 100, "Long (31+ days)"),
    ]:
        subset = trades_df[
            (trades_df["holding_days"] >= min_days) & 
            (trades_df["holding_days"] <= max_days)
        ]
        
        if len(subset) > 0:
            print(f"  {label}: {len(subset)} trades, "
                  f"PnL ${subset['pnl'].sum():,.0f}, "
                  f"WR {(subset['pnl'] > 0).mean():.1%}")
    
    # Analyze by exit reason
    print("\nBy exit reason:")
    for reason in trades_df["exit_reason"].unique():
        subset = trades_df[trades_df["exit_reason"] == reason]
        print(f"  {reason}: {len(subset)} trades, "
              f"PnL ${subset['pnl'].sum():,.0f}, "
              f"WR {(subset['pnl'] > 0).mean():.1%}")
    
    # 5. Save results
    output_file = Path("data/improved_turtle_validation.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump({
            "config": {
                "tickers": tickers,
                "entry_window": config.entry_window,
                "exit_window": config.exit_window,
                "adx_threshold": config.adx_threshold,
                "max_holding_days": config.max_holding_days,
            },
            "results": {k: v for k, v in results.items() if k != "trades"},
        }, f, indent=2, default=str)
    
    print(f"\n\nResults saved to: {output_file}\n")


if __name__ == "__main__":
    run_validation()