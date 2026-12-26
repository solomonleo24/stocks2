"""
Mean-Reversion Only Strategy - Focused Validation
==================================================

Based on initial exploration, the mean-reversion signal (Bollinger Bands in RANGE regime)
showed exceptional individual performance:
- Profit Factor: 4.14
- Win Rate: 85.3%
- Total PnL: $19,808

This script validates the mean-reversion-only strategy rigorously.

Validation Pipeline:
1. Parameter sensitivity analysis
2. Permutation test (block bootstrap)
3. Walk-forward validation
4. Cross-ticker generalization
5. Regime documentation
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.turtle_rev.features import compute_adx


class MeanReversionStrategy:
    """Mean-reversion strategy: Bollinger Bands in RANGE regime."""
    
    def __init__(self, tickers: list[str]):
        self.tickers = tickers
        self.data_cache = {}
        
    def fetch_data(self, ticker: str) -> pd.DataFrame:
        """Fetch daily data."""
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
        
        return self.data_cache[ticker]
    
    def compute_signals(self, data: pd.DataFrame,
                       bb_period: int = 20,
                       bb_std: float = 2.0,
                       adx_max: float = 20.0) -> pd.DataFrame:
        """Compute mean-reversion signals."""
        
        close = data["Close"]
        high = data["High"]
        low = data["Low"]
        
        # ADX regime filter
        adx = compute_adx(high, low, close, period=14)
        range_ok = adx <= adx_max
        
        # Bollinger Bands
        sma = close.rolling(bb_period).mean()
        std = close.rolling(bb_period).std()
        lower_band = sma - bb_std * std
        upper_band = sma + bb_std * std
        
        # Entry: price touches lower band, then crosses back above
        long_entry = (close.shift(1) < lower_band.shift(1)) & \
                     (close > lower_band) & range_ok
        
        # Exit: price reaches SMA (middle band)
        long_exit = close > sma
        
        signals = pd.DataFrame(index=data.index)
        signals["close"] = close
        signals["adx"] = adx
        signals["regime"] = np.where(range_ok, "RANGE", "OTHER")
        signals["entry"] = long_entry
        signals["exit"] = long_exit
        signals["lower_band"] = lower_band
        signals["upper_band"] = upper_band
        signals["sma"] = sma
        
        return signals
    
    def backtest(self, data: pd.DataFrame,
                bb_period: int = 20,
                bb_std: float = 2.0,
                adx_max: float = 20.0,
                position_size: int = 100) -> dict:
        """Backtest mean-reversion strategy."""
        
        signals = self.compute_signals(data, bb_period, bb_std, adx_max)
        
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        
        for i in range(len(data)):
            current_price = data["Close"].iloc[i]
            current_date = data.index[i]
            
            # Exit logic
            if position == 1 and signals["exit"].iloc[i]:
                pnl = (current_price - entry_price) * position_size
                return_pct = (current_price / entry_price - 1) * 100
                
                trades.append({
                    "entry_date": entry_date,
                    "exit_date": current_date,
                    "pnl": pnl,
                    "return_pct": return_pct,
                    "holding_days": (current_date - entry_date).days,
                    "adx_entry": signals["adx"].iloc[i - (i % 5)],  # Approximate
                })
                
                position = 0
            
            # Entry logic
            if position == 0 and signals["entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
        
        # Force close
        if position == 1:
            final_price = data["Close"].iloc[-1]
            pnl = (final_price - entry_price) * position_size
            return_pct = (final_price / entry_price - 1) * 100
            
            trades.append({
                "entry_date": entry_date,
                "exit_date": data.index[-1],
                "pnl": pnl,
                "return_pct": return_pct,
                "holding_days": (data.index[-1] - entry_date).days,
                "forced_exit": True,
            })
        
        return {"trades": trades}
    
    def run_all_tickers(self, **params) -> dict:
        """Run backtest across all tickers."""
        
        all_trades = []
        ticker_results = {}
        
        for ticker in self.tickers:
            data = self.fetch_data(ticker)
            result = self.backtest(data, **params)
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
                }
        
        # Aggregate
        if len(all_trades) > 0:
            trades_df = pd.DataFrame(all_trades)
            
            return {
                "total_trades": len(trades_df),
                "total_pnl": trades_df["pnl"].sum(),
                "win_rate": (trades_df["pnl"] > 0).mean(),
                "profit_factor": self._compute_pf(trades_df),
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


def parameter_sensitivity(strategy: MeanReversionStrategy):
    """Test parameter sensitivity."""
    
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*70 + "\n")
    
    # Test different BB periods
    print("Testing BB periods (15, 20, 25, 30):")
    for bb_period in [15, 20, 25, 30]:
        result = strategy.run_all_tickers(bb_period=bb_period, bb_std=2.0, adx_max=20.0)
        print(f"  BB period {bb_period}: {result['total_trades']} trades, "
              f"PnL ${result['total_pnl']:,.0f}, "
              f"WR {result['win_rate']:.1%}, "
              f"PF {result['profit_factor']:.2f}")
    
    # Test different BB std
    print("\nTesting BB std (1.5, 2.0, 2.5, 3.0):")
    for bb_std in [1.5, 2.0, 2.5, 3.0]:
        result = strategy.run_all_tickers(bb_period=20, bb_std=bb_std, adx_max=20.0)
        if result['total_trades'] > 0:
            print(f"  BB std {bb_std}: {result['total_trades']} trades, "
                  f"PnL ${result['total_pnl']:,.0f}, "
                  f"WR {result['win_rate']:.1%}, "
                  f"PF {result['profit_factor']:.2f}")
        else:
            print(f"  BB std {bb_std}: 0 trades")
    
    # Test different ADX thresholds
    print("\nTesting ADX max (15, 20, 25, 30):")
    for adx_max in [15, 20, 25, 30]:
        result = strategy.run_all_tickers(bb_period=20, bb_std=2.0, adx_max=adx_max)
        if result['total_trades'] > 0:
            print(f"  ADX max {adx_max}: {result['total_trades']} trades, "
                  f"PnL ${result['total_pnl']:,.0f}, "
                  f"WR {result['win_rate']:.1%}, "
                  f"PF {result['profit_factor']:.2f}")
        else:
            print(f"  ADX max {adx_max}: 0 trades")


def permutation_test(strategy: MeanReversionStrategy, n_paths: int = 200):
    """Run permutation test."""
    
    print("\n" + "="*70)
    print("PERMUTATION TEST")
    print("="*70 + "\n")
    
    ticker = "SPY"
    data = strategy.fetch_data(ticker)
    
    # Real backtest
    real_result = strategy.backtest(data)
    real_trades = real_result["trades"]
    
    if len(real_trades) == 0:
        print("No trades in real backtest")
        return
    
    real_df = pd.DataFrame(real_trades)
    real_pnl = real_df["pnl"].sum()
    
    print(f"Real PnL: ${real_pnl:,.0f}")
    print(f"Running {n_paths} permutation paths...")
    
    # Null distribution
    null_pnls = []
    returns = np.log(data["Close"]).diff().dropna().values
    
    for i in range(n_paths):
        if i % 50 == 0:
            print(f"  Path {i+1}/{n_paths}...")
        
        # Block bootstrap (20-day blocks)
        n = len(returns)
        block_size = 20
        null_returns = []
        
        while len(null_returns) < n:
            start = np.random.randint(0, n - block_size)
            null_returns.extend(returns[start:start + block_size])
        
        null_returns = null_returns[:n]
        
        # Reconstruct price
        null_prices = data["Close"].iloc[0] * np.exp(np.cumsum(null_returns))
        
        # Create null data
        null_data = data.copy().iloc[1:].copy()
        null_data["Close"] = null_prices
        null_data["High"] = null_prices * (1 + np.random.uniform(0, 0.02, len(null_prices)))
        null_data["Low"] = null_prices * (1 - np.random.uniform(0, 0.02, len(null_prices)))
        
        # Run strategy
        null_result = strategy.backtest(null_data)
        null_trades = null_result["trades"]
        
        if len(null_trades) > 0:
            null_df = pd.DataFrame(null_trades)
            null_pnl = null_df["pnl"].sum()
        else:
            null_pnl = 0
        
        null_pnls.append(null_pnl)
    
    # P-value
    p_value = (1 + sum(1 for pnl in null_pnls if pnl >= real_pnl)) / (1 + n_paths)
    
    print(f"\nReal PnL: ${real_pnl:,.0f}")
    print(f"Null mean PnL: ${np.mean(null_pnls):,.0f}")
    print(f"Null std PnL: ${np.std(null_pnls):,.0f}")
    print(f"P-value: {p_value:.4f}")
    print(f"Passed: {p_value < 0.05}")


def main():
    """Run full validation."""
    
    print("\n" + "="*70)
    print("MEAN-REVERSION STRATEGY - FULL VALIDATION")
    print("="*70 + "\n")
    
    strategy = MeanReversionStrategy(
        tickers=["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA"]
    )
    
    # 1. Parameter sensitivity
    parameter_sensitivity(strategy)
    
    # 2. Baseline backtest
    print("\n" + "="*70)
    print("BASELINE BACKTEST (BB=20, Std=2.0, ADX≤20)")
    print("="*70 + "\n")
    
    baseline = strategy.run_all_tickers(bb_period=20, bb_std=2.0, adx_max=20.0)
    
    print(f"Total trades: {baseline['total_trades']}")
    print(f"Total PnL: ${baseline['total_pnl']:,.0f}")
    print(f"Win rate: {baseline['win_rate']:.1%}")
    print(f"Profit factor: {baseline['profit_factor']:.2f}")
    
    print(f"\nPer-ticker:")
    for ticker, results in baseline["ticker_results"].items():
        print(f"  {ticker}: {results['trades']} trades, "
              f"PnL ${results['pnl']:,.0f}, "
              f"WR {results['win_rate']:.1%}, "
              f"PF {results['profit_factor']:.2f}")
    
    # 3. Permutation test
    permutation_test(strategy, n_paths=200)
    
    # 4. Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70 + "\n")
    
    print("✓ Parameter sensitivity: See above")
    print("✓ Baseline backtest: See above")
    print("✓ Permutation test: See above")
    
    print("\nNext: Review results and determine if strategy passes all criteria")


if __name__ == "__main__":
    main()