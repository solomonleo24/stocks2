"""
Parameter Sensitivity Analysis
==============================

Test sensitivity of key parameters in the 3-signal stack strategy.

Parameters to test:
1. min_signals_required: 2, 3, 4
2. volume_surge_mult: 1.3, 1.5, 2.0
3. atr_expansion_mult: 1.2, 1.3, 1.5
4. rs_threshold: 1.01, 1.02, 1.03

Goal: Find parameter plateau (stability check)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from dataclasses import asdict

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.swing_multi_signal import MultiSignalStrategy, SignalStackConfig


def test_parameter_sensitivity():
    """Test parameter sensitivity."""
    
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY ANALYSIS")
    print("="*70 + "\n")
    
    # Base universe (subset for faster testing)
    tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN"]
    
    results = {}
    
    # Test 1: min_signals_required
    print("\n1. Testing min_signals_required (2, 3, 4)...")
    for min_signals in [2, 3, 4]:
        print(f"\n  Testing min_signals_required = {min_signals}...")
        
        config = SignalStackConfig(
            tickers=tickers,
            min_signals_required=min_signals,
        )
        strategy = MultiSignalStrategy(config)
        
        result = strategy.run_all_tickers()
        
        if result["total_trades"] > 0:
            results[f"min_signals_{min_signals}"] = {
                "param": min_signals,
                "total_trades": result["total_trades"],
                "total_pnl": result["total_pnl"],
                "win_rate": result["win_rate"],
                "profit_factor": result["profit_factor"],
            }
            print(f"    Trades: {result['total_trades']}, "
                  f"PnL: ${result['total_pnl']:,.0f}, "
                  f"WR: {result['win_rate']:.1%}, "
                  f"PF: {result['profit_factor']:.2f}")
        else:
            print(f"    No trades generated")
    
    # Test 2: volume_surge_mult
    print("\n2. Testing volume_surge_mult (1.3, 1.5, 2.0)...")
    for vol_mult in [1.3, 1.5, 2.0]:
        print(f"\n  Testing volume_surge_mult = {vol_mult}...")
        
        config = SignalStackConfig(
            tickers=tickers,
            volume_surge_mult=vol_mult,
            min_signals_required=3,
        )
        strategy = MultiSignalStrategy(config)
        
        result = strategy.run_all_tickers()
        
        if result["total_trades"] > 0:
            results[f"volume_mult_{vol_mult}"] = {
                "param": vol_mult,
                "total_trades": result["total_trades"],
                "total_pnl": result["total_pnl"],
                "win_rate": result["win_rate"],
                "profit_factor": result["profit_factor"],
            }
            print(f"    Trades: {result['total_trades']}, "
                  f"PnL: ${result['total_pnl']:,.0f}, "
                  f"WR: {result['win_rate']:.1%}, "
                  f"PF: {result['profit_factor']:.2f}")
        else:
            print(f"    No trades generated")
    
    # Test 3: atr_expansion_mult
    print("\n3. Testing atr_expansion_mult (1.2, 1.3, 1.5)...")
    for atr_mult in [1.2, 1.3, 1.5]:
        print(f"\n  Testing atr_expansion_mult = {atr_mult}...")
        
        config = SignalStackConfig(
            tickers=tickers,
            atr_expansion_mult=atr_mult,
            min_signals_required=3,
        )
        strategy = MultiSignalStrategy(config)
        
        result = strategy.run_all_tickers()
        
        if result["total_trades"] > 0:
            results[f"atr_mult_{atr_mult}"] = {
                "param": atr_mult,
                "total_trades": result["total_trades"],
                "total_pnl": result["total_pnl"],
                "win_rate": result["win_rate"],
                "profit_factor": result["profit_factor"],
            }
            print(f"    Trades: {result['total_trades']}, "
                  f"PnL: ${result['total_pnl']:,.0f}, "
                  f"WR: {result['win_rate']:.1%}, "
                  f"PF: {result['profit_factor']:.2f}")
        else:
            print(f"    No trades generated")
    
    # Test 4: rs_threshold
    print("\n4. Testing rs_threshold (1.01, 1.02, 1.03)...")
    for rs_thresh in [1.01, 1.02, 1.03]:
        print(f"\n  Testing rs_threshold = {rs_thresh}...")
        
        config = SignalStackConfig(
            tickers=tickers,
            rs_threshold=rs_thresh,
            min_signals_required=3,
        )
        strategy = MultiSignalStrategy(config)
        
        result = strategy.run_all_tickers()
        
        if result["total_trades"] > 0:
            results[f"rs_threshold_{rs_thresh}"] = {
                "param": rs_thresh,
                "total_trades": result["total_trades"],
                "total_pnl": result["total_pnl"],
                "win_rate": result["win_rate"],
                "profit_factor": result["profit_factor"],
            }
            print(f"    Trades: {result['total_trades']}, "
                  f"PnL: ${result['total_pnl']:,.0f}, "
                  f"WR: {result['win_rate']:.1%}, "
                  f"PF: {result['profit_factor']:.2f}")
        else:
            print(f"    No trades generated")
    
    # Summary
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY SUMMARY")
    print("="*70 + "\n")
    
    print(f"{'Parameter':<30} {'Value':<10} {'Trades':<10} {'PnL':<15} {'WR':<10} {'PF':<10}")
    print("-" * 85)
    
    for key, result in results.items():
        print(f"{key:<30} {result['param']:<10} {result['total_trades']:<10} "
              f"${result['total_pnl']:>12,.0f}   {result['win_rate']:>8.1%}  "
              f"{result['profit_factor']:>8.2f}")
    
    # Check for plateau
    print("\n" + "="*70)
    print("PLATEAU ANALYSIS")
    print("="*70 + "\n")
    
    # Group by parameter type
    param_types = {}
    for key in results:
        param_type = key.rsplit("_", 1)[0]
        if param_type not in param_types:
            param_types[param_type] = []
        param_types[param_type].append(key)
    
    for param_type, keys in param_types.items():
        print(f"\n{param_type}:")
        pnls = [results[k]["total_pnl"] for k in keys]
        wins = [results[k]["win_rate"] for k in keys]
        
        print(f"  PnL range: ${min(pnls):,.0f} to ${max(pnls):,.0f}")
        print(f"  WR range: {min(wins):.1%} to {max(wins):.1%}")
        
        # Check if all profitable
        all_profitable = all(pnl > 0 for pnl in pnls)
        print(f"  All profitable: {'✓ YES' if all_profitable else '✗ NO'}")
    
    # Save results
    output_file = Path("data/parameter_sensitivity.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_file}\n")


if __name__ == "__main__":
    test_parameter_sensitivity()