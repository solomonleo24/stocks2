"""
Permutation Test for Improved Turtle Strategy
==============================================

Tests whether the improved turtle strategy performance is statistically significant
vs block-bootstrap null distribution.

Method:
1. Run real backtest on all tickers
2. Generate 200 null paths (20-day block bootstrap)
3. Run strategy on each null path
4. Compute p-value (Phipson-Smyth)
5. Check if real performance beats null
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.improved_turtle import ImprovedTurtleStrategy, TurtleConfig


def run_permutation_test(n_paths: int = 200):
    """Run permutation test on improved turtle strategy."""
    
    print("\n" + "="*70)
    print("PERMUTATION TEST - IMPROVED TURTLE STRATEGY")
    print("="*70 + "\n")
    
    # Use subset of tickers for faster testing
    tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"]
    
    config = TurtleConfig(tickers=tickers)
    strategy = ImprovedTurtleStrategy(config)
    
    # Run real backtest
    print("Running real backtest...")
    real_result = strategy.run_all_tickers()
    real_trades = real_result["trades"]
    
    if len(real_trades) == 0:
        print("ERROR: No trades in real backtest")
        return
    
    real_df = pd.DataFrame(real_trades)
    real_pnl = real_df["pnl"].sum()
    real_win_rate = (real_df["pnl"] > 0).mean()
    real_pf = strategy._compute_pf(real_df)
    
    print(f"\nReal backtest results:")
    print(f"  Trades: {len(real_trades)}")
    print(f"  PnL: ${real_pnl:,.0f}")
    print(f"  Win rate: {real_win_rate:.1%}")
    print(f"  Profit factor: {real_pf:.2f}")
    
    # Generate null distribution
    print(f"\nGenerating {n_paths} null paths...")
    
    null_pnls = []
    null_win_rates = []
    null_pfs = []
    
    for i in range(n_paths):
        if i % 50 == 0:
            print(f"  Path {i+1}/{n_paths}...")
        
        # Generate null data for each ticker
        null_trades = []
        
        for ticker in tickers:
            data = strategy.fetch_data(ticker)
            
            # Block bootstrap (20-day blocks)
            returns = np.log(data["Close"]).diff().dropna().values
            n = len(returns)
            block_size = 20
            null_returns = []
            
            while len(null_returns) < n:
                start = np.random.randint(0, n - block_size)
                null_returns.extend(returns[start:start + block_size])
            
            null_returns = null_returns[:n]
            
            # Reconstruct price path
            null_prices = data["Close"].iloc[0] * np.exp(np.cumsum(null_returns))
            
            # Create null data
            null_data = data.copy().iloc[1:].copy()
            null_data["Close"] = null_prices
            null_data["High"] = null_prices * (1 + np.random.uniform(0, 0.02, len(null_prices)))
            null_data["Low"] = null_prices * (1 - np.random.uniform(0, 0.02, len(null_prices)))
            
            # Run strategy on null data
            null_result = strategy.backtest(null_data)
            null_trades.extend(null_result["trades"])
        
        if len(null_trades) > 0:
            null_df = pd.DataFrame(null_trades)
            null_pnl = null_df["pnl"].sum()
            null_wr = (null_df["pnl"] > 0).mean()
            null_pf = strategy._compute_pf(null_df)
        else:
            null_pnl = 0
            null_wr = 0
            null_pf = 0
        
        null_pnls.append(null_pnl)
        null_win_rates.append(null_wr)
        null_pfs.append(null_pf)
    
    # Compute p-values (Phipson-Smyth)
    p_value_pnl = (1 + sum(1 for pnl in null_pnls if pnl >= real_pnl)) / (1 + n_paths)
    p_value_wr = (1 + sum(1 for wr in null_win_rates if wr >= real_win_rate)) / (1 + n_paths)
    p_value_pf = (1 + sum(1 for pf in null_pfs if pf >= real_pf)) / (1 + n_paths)
    
    print(f"\n" + "="*70)
    print("PERMUTATION TEST RESULTS")
    print("="*70 + "\n")
    
    print(f"PnL:")
    print(f"  Real: ${real_pnl:,.0f}")
    print(f"  Null mean: ${np.mean(null_pnls):,.0f}")
    print(f"  Null std: ${np.std(null_pnls):,.0f}")
    print(f"  P-value: {p_value_pnl:.4f}")
    print(f"  Passed: {p_value_pnl < 0.05}")
    
    print(f"\nWin Rate:")
    print(f"  Real: {real_win_rate:.1%}")
    print(f"  Null mean: {np.mean(null_win_rates):.1%}")
    print(f"  Null std: {np.std(null_win_rates):.1%}")
    print(f"  P-value: {p_value_wr:.4f}")
    print(f"  Passed: {p_value_wr < 0.05}")
    
    print(f"\nProfit Factor:")
    print(f"  Real: {real_pf:.2f}")
    print(f"  Null mean: {np.mean(null_pfs):.2f}")
    print(f"  Null std: {np.std(null_pfs):.2f}")
    print(f"  P-value: {p_value_pf:.4f}")
    print(f"  Passed: {p_value_pf < 0.05}")
    
    # Overall
    passed = p_value_pnl < 0.05 or p_value_wr < 0.05 or p_value_pf < 0.05
    
    print(f"\n" + "="*70)
    print(f"OVERALL: {'✓ PASS' if passed else '✗ FAIL'}")
    print(f"{'='*70}\n")
    
    # Save results
    output_file = Path("data/turtle_permutation_test.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump({
            "real_pnl": real_pnl,
            "real_win_rate": real_win_rate,
            "real_pf": real_pf,
            "real_trades": len(real_trades),
            "null_mean_pnl": float(np.mean(null_pnls)),
            "null_std_pnl": float(np.std(null_pnls)),
            "null_mean_win_rate": float(np.mean(null_win_rates)),
            "null_std_win_rate": float(np.std(null_win_rates)),
            "null_mean_pf": float(np.mean(null_pfs)),
            "null_std_pf": float(np.std(null_pfs)),
            "p_value_pnl": p_value_pnl,
            "p_value_win_rate": p_value_wr,
            "p_value_pf": p_value_pf,
            "n_paths": n_paths,
            "passed": passed,
        }, f, indent=2)
    
    print(f"Results saved to: {output_file}\n")


if __name__ == "__main__":
    run_permutation_test(n_paths=200)