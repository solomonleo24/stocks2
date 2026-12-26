#!/usr/bin/env python
"""
Test Conservative PCS Parameters

Tests the updated PCS logic:
- 10% allocation (was 50%)
- Delta < 0.25 (was 0.30)
- Min 30 DTE (was 20-30)
- TP at 50% OR 2.0× credit
- More cash for core holdings
"""

import sys
sys.path.insert(0, '.')

from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.options_backtest import run_options_backtest
from src.strategy.etf_regime.planner import RegimeConfig

print("="*80)
print("CONSERVATIVE PCS PARAMETERS TEST")
print("10% allocation, delta < 0.25, min 30 DTE, TP at 2.0× credit")
print("="*80)

# Configure with conservative PCS parameters
config = RegimeConfig(
    vrp=0.03,
    tbill_rate=0.04,
    pcs_allocation_pct=0.10,  # Reduced from 0.50
    pcs_delta_max=0.25,       # Max delta 0.25
    pcs_dte_min=30,           # Min 30 DTE
    tp_fraction=0.50,         # 50% TP on credit
    tp_multiple_max=2.0,      # Exit at 2.0× credit
    allow_cc=False,           # CC disabled
    allow_leaps=True,
)

print("\nConfiguration:")
print(f"  PCS allocation: {config.pcs_allocation_pct:.0%} (was 50%)")
print(f"  Max delta: {config.pcs_delta_max} (was 0.30)")
print(f"  Min DTE: {config.pcs_dte_min} (was 20-30)")
print(f"  TP fraction: {config.tp_fraction:.0%}")
print(f"  TP multiple: {config.tp_multiple_max}×")
print(f"  CC enabled: {config.allow_cc}")
print(f"  LEAPS enabled: {config.allow_leaps}")

# Test on multiple tickers
TICKERS = ["SPY", "AAPL", "NVDA"]

for ticker in TICKERS:
    print(f"\n{'='*80}")
    print(f"Testing {ticker}")
    print(f"{'='*80}")
    
    try:
        # Load data
        raw = load_raw(ticker, start_date="2018-01-01")
        frame = to_ohlcv_frame(raw)
        
        print(f"Data: {len(frame)} bars")
        
        # Run backtest
        result = run_options_backtest(
            frame,
            config=config,
            ticker=ticker,
            cash=1_000_000.0,
        )
        
        # Print summary
        print(result.summary())
        
        # Breakdown PCS trades
        pcs_trades = result.option_trades[result.option_trades['structure'] == 'put_credit_spread']
        print(f"\nPCS trades: {len(pcs_trades)}")
        
        if len(pcs_trades) > 0:
            print(f"  Total P&L: ${pcs_trades['pl'].sum():,.2f}")
            print(f"  Win rate: {(pcs_trades['pl'] > 0).mean():.1%}")
            print(f"  Avg P&L: ${pcs_trades['pl'].mean():,.2f}")
            
            # Breakdown by outcome
            print("\n  PCS trades by outcome:")
            for outcome, count in pcs_trades['outcome'].value_counts().items():
                subset = pcs_trades[pcs_trades['outcome'] == outcome]
                total_pl = subset['pl'].sum()
                print(f"    {outcome:20s}: {count:3d} trades, P&L: ${total_pl:>12,.2f}")
        
        # Count LEAPS trades
        leaps_trades = result.option_trades[result.option_trades['structure'] == 'leaps']
        if len(leaps_trades) > 0:
            print(f"\nLEAPS trades: {len(leaps_trades)}")
            print(f"  Total P&L: ${leaps_trades['pl'].sum():,.2f}")
            print(f"  Win rate: {(leaps_trades['pl'] > 0).mean():.1%}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("TEST COMPLETE")
print("="*80)
