"""
Regime Analysis
===============

Analyze when the 3-signal stack strategy works best:
- TREND regime (ADX >= 25)
- RANGE regime (ADX <= 20)
- NEUTRAL regime (20 < ADX < 25)
- High volatility (VIX > 20)
- Low volatility (VIX < 15)

Goal: Document when the strategy works/doesn't work
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.strategy.swing_multi_signal import MultiSignalStrategy, SignalStackConfig
from src.strategy.turtle_rev.features import compute_adx


def analyze_regime_performance():
    """Analyze performance by market regime."""
    
    print("\n" + "="*70)
    print("REGIME ANALYSIS - 3-SIGNAL STACK")
    print("="*70 + "\n")
    
    # Use SPY for regime detection
    print("Fetching SPY data for regime detection...")
    
    end = pd.Timestamp.now(tz="America/New_York")
    start = end - pd.Timedelta(days=730)
    
    spy = yf.download("SPY", start=start, end=end, interval="1d", progress=False, auto_adjust=True)
    if isinstance(spy.columns, pd.MultiIndex):
        spy.columns = spy.columns.get_level_values(0)
    
    spy = spy.dropna(subset=["Close"])
    
    # Compute regime indicators
    high = spy["High"]
    low = spy["Low"]
    close = spy["Close"]
    
    adx = compute_adx(high, low, close, period=14)
    
    # Classify regimes
    regime = pd.Series(index=adx.index, dtype=str)
    regime[adx >= 25] = "TREND"
    regime[(adx > 20) & (adx < 25)] = "NEUTRAL"
    regime[adx <= 20] = "RANGE"
    regime[adx.isna()] = "UNKNOWN"
    
    # Fetch VIX for volatility regime
    print("Fetching VIX data...")
    
    vix = yf.download("^VIX", start=start, end=end, interval="1d", progress=False, auto_adjust=True)
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = vix.columns.get_level_values(0)
    
    vix = vix.dropna(subset=["Close"])
    
    # Classify volatility regimes
    vol_regime = pd.Series(index=vix.index, dtype=str)
    vol_regime[vix["Close"] > 20] = "HIGH_VOL"
    vol_regime[(vix["Close"] >= 15) & (vix["Close"] <= 20)] = "NORMAL_VOL"
    vol_regime[vix["Close"] < 15] = "LOW_VOL"
    vol_regime[vix["Close"].isna()] = "UNKNOWN"
    
    # Run strategy on tickers
    tickers = ["SPY", "QQQ", "AAPL", "MSFT", "GOOGL", "NVDA", "META", "AMZN"]
    
    config = SignalStackConfig(tickers=tickers, min_signals_required=3)
    strategy = MultiSignalStrategy(config)
    
    # Run backtest and collect trades with regime info
    all_trades = []
    
    for ticker in tickers:
        print(f"\nAnalyzing {ticker}...")
        
        signals = strategy.compute_all_signals(ticker)
        
        # Require 3 signals
        signals["stacked_entry"] = signals["signal_count"] >= 3
        
        # Add regime info (convert indices to naive datetime for comparison)
        signals.index = signals.index.tz_localize(None)
        regime.index = regime.index.tz_localize(None)
        vol_regime.index = vol_regime.index.tz_localize(None)
        
        signals["regime"] = regime.reindex(signals.index, method="ffill")
        signals["vol_regime"] = vol_regime.reindex(signals.index, method="ffill")
        
        # Run backtest
        trades = []
        position = 0
        entry_price = 0
        entry_date = None
        entry_regime = None
        entry_vol_regime = None
        
        for i in range(len(signals)):
            current_price = signals["Close"].iloc[i]
            current_date = signals.index[i]
            
            # Exit logic
            if position == 1:
                bars_held = 5
                stop_price = entry_price * 0.98
                
                if current_price < stop_price:
                    pnl = (current_price - entry_price) * 100
                    trades.append({
                        "ticker": ticker,
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "regime": entry_regime,
                        "vol_regime": entry_vol_regime,
                    })
                    position = 0
                elif bars_held >= 5:
                    pnl = (current_price - entry_price) * 100
                    trades.append({
                        "ticker": ticker,
                        "entry_date": entry_date,
                        "exit_date": current_date,
                        "pnl": pnl,
                        "return_pct": (current_price / entry_price - 1) * 100,
                        "regime": entry_regime,
                        "vol_regime": entry_vol_regime,
                    })
                    position = 0
            
            # Entry logic
            if position == 0 and signals["stacked_entry"].iloc[i]:
                position = 1
                entry_price = current_price
                entry_date = current_date
                entry_regime = signals["regime"].iloc[i]
                entry_vol_regime = signals["vol_regime"].iloc[i]
        
        all_trades.extend(trades)
        print(f"  Found {len(trades)} trades")
    
    # Analyze by regime
    if len(all_trades) == 0:
        print("\nNo trades found")
        return
    
    trades_df = pd.DataFrame(all_trades)
    
    print("\n" + "="*70)
    print("PERFORMANCE BY REGIME")
    print("="*70 + "\n")
    
    # ADX regime
    print("1. By ADX Regime:")
    print("-" * 70)
    
    for regime_name in ["TREND", "NEUTRAL", "RANGE"]:
        subset = trades_df[trades_df["regime"] == regime_name]
        
        if len(subset) > 0:
            print(f"\n{regime_name}:")
            print(f"  Trades: {len(subset)}")
            print(f"  Total PnL: ${subset['pnl'].sum():,.0f}")
            print(f"  Win rate: {(subset['pnl'] > 0).mean():.1%}")
            print(f"  Avg PnL: ${subset['pnl'].mean():,.0f}")
            print(f"  Avg return: {subset['return_pct'].mean():.2f}%")
        else:
            print(f"\n{regime_name}: No trades")
    
    # Volatility regime
    print("\n\n2. By Volatility Regime:")
    print("-" * 70)
    
    for vol_regime_name in ["HIGH_VOL", "NORMAL_VOL", "LOW_VOL"]:
        subset = trades_df[trades_df["vol_regime"] == vol_regime_name]
        
        if len(subset) > 0:
            print(f"\n{vol_regime_name}:")
            print(f"  Trades: {len(subset)}")
            print(f"  Total PnL: ${subset['pnl'].sum():,.0f}")
            print(f"  Win rate: {(subset['pnl'] > 0).mean():.1%}")
            print(f"  Avg PnL: ${subset['pnl'].mean():,.0f}")
            print(f"  Avg return: {subset['return_pct'].mean():.2f}%")
        else:
            print(f"\n{vol_regime_name}: No trades")
    
    # Combined regime
    print("\n\n3. Combined Regime (ADX + Volatility):")
    print("-" * 70)
    
    for adx_regime in ["TREND", "NEUTRAL", "RANGE"]:
        for vol_regime_name in ["HIGH_VOL", "NORMAL_VOL", "LOW_VOL"]:
            subset = trades_df[
                (trades_df["regime"] == adx_regime) & 
                (trades_df["vol_regime"] == vol_regime_name)
            ]
            
            if len(subset) > 0:
                print(f"\n{adx_regime} + {vol_regime_name}:")
                print(f"  Trades: {len(subset)}")
                print(f"  Total PnL: ${subset['pnl'].sum():,.0f}")
                print(f"  Win rate: {(subset['pnl'] > 0).mean():.1%}")
    
    # Summary
    print("\n\n" + "="*70)
    print("REGIME SUMMARY")
    print("="*70 + "\n")
    
    best_regime = None
    best_pnl = -np.inf
    
    for regime_name in ["TREND", "NEUTRAL", "RANGE"]:
        subset = trades_df[trades_df["regime"] == regime_name]
        if len(subset) > 0:
            pnl = subset["pnl"].sum()
            if pnl > best_pnl:
                best_pnl = pnl
                best_regime = regime_name
    
    print(f"Best ADX regime: {best_regime} (PnL: ${best_pnl:,.0f})")
    
    best_vol_regime = None
    best_vol_pnl = -np.inf
    
    for vol_regime_name in ["HIGH_VOL", "NORMAL_VOL", "LOW_VOL"]:
        subset = trades_df[trades_df["vol_regime"] == vol_regime_name]
        if len(subset) > 0:
            pnl = subset["pnl"].sum()
            if pnl > best_vol_pnl:
                best_vol_pnl = pnl
                best_vol_regime = vol_regime_name
    
    print(f"Best volatility regime: {best_vol_regime} (PnL: ${best_vol_pnl:,.0f})")
    
    # Save results
    output_file = Path("data/regime_analysis.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    results = {
        "total_trades": len(trades_df),
        "by_regime": {},
        "by_vol_regime": {},
        "best_regime": best_regime,
        "best_vol_regime": best_vol_regime,
    }
    
    for regime_name in ["TREND", "NEUTRAL", "RANGE"]:
        subset = trades_df[trades_df["regime"] == regime_name]
        if len(subset) > 0:
            results["by_regime"][regime_name] = {
                "trades": len(subset),
                "pnl": float(subset["pnl"].sum()),
                "win_rate": float((subset["pnl"] > 0).mean()),
            }
    
    for vol_regime_name in ["HIGH_VOL", "NORMAL_VOL", "LOW_VOL"]:
        subset = trades_df[trades_df["vol_regime"] == vol_regime_name]
        if len(subset) > 0:
            results["by_vol_regime"][vol_regime_name] = {
                "trades": len(subset),
                "pnl": float(subset["pnl"].sum()),
                "win_rate": float((subset["pnl"] > 0).mean()),
            }
    
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}\n")


if __name__ == "__main__":
    analyze_regime_performance()