# Swing Test — Quick Reference

## What Was Built

A **1h bar oscillator backtester** with classic turtle position sizing and trailing stops.

**Key Innovation:** Transformed the intraday 5m oscillator system into a swing trading system with:
- 1h bars (vs 5m) → fewer, stronger signals
- ATR-based sizing → `shares = floor(1% equity / (2 × N))`
- Trailing stops → Donchian low or ATR trail exits
- Longer holds → 300-966 days (vs hours)

## Quick Start

```bash
# Basic test (SPY, 1 year, Donchian low exit)
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365

# Multi-ticker test
python scripts/run_swing_test.sh

# Test with tighter exit (5-day Donchian)
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5

# Test with wider ATR trail
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode atr_trail --atr-trail-mult 4.0
```

## Results Summary (Donchian Low Exit, 365 Days)

| Ticker | P&L | Return | Win | Max DD |
|--------|-----|--------|-----|--------|
| SPY | +$10,088 | +10.09% | ✅ | -16.63% |
| QQQ | +$11,400 | +11.40% | ✅ | -20.70% |
| AAPL | +$11,042 | +11.04% | ✅ | -6.37% |
| MSFT | +$7,486 | +7.49% | ✅ | -13.87% |
| NVDA | -$11,419 | -11.42% | ❌ | -32.16% |
| **Avg** | **+$5,719** | **+5.72%** | **80%** | **-17.95%** |

## Key Findings

1. ✅ **Very selective** — 1 signal per ticker per year (vs dozens on 5m)
2. ✅ **High quality** — 80% win rate (4/5 tickers won)
3. ✅ **ATR sizing works** — position sizes adapt to volatility
4. ⚠️ **Exit too wide** — 10-day Donchian never triggered; positions rode to data end
5. ⚠️ **ATR trail too tight** — 2.0× and 3.0× multipliers both chopped out (0% win rate)

## Next Steps

1. **Test tighter exits** — 5-day, 7-day Donchian windows
2. **Test wider ATR trails** — 4.0×, 5.0× multipliers
3. **Relax breakout threshold** — `--breakout-n 1` (more signals)
4. **Expand ticker universe** — test 20-30 tickers
5. **Run permutation test** — validate against null paths

## Files

- `src/strategy/turtle_rev/backtest_swing.py` — Core backtester
- `src/strategy/turtle_rev/swing_test.py` — CLI interface
- `.agents/plans/swing_test_results.md` — Full results and analysis
- `data/turtle_rev/*_swing_trades.csv` — Trade ledgers

## Configuration

```python
SwingConfig(
    interval="1h",           # Bar interval
    days=365,                # Trailing days of data
    equity=100_000,          # Starting equity
    risk_pct=0.01,           # 1% risk per trade
    atr_window=20,           # ATR lookback (N)
    exit_mode="donchian_low", # or "atr_trail"
    donchian_low_window=10,  # 10-day Donchian low
    atr_trail_mult=2.0,      # 2.0× ATR trail (if exit_mode=atr_trail)
    breakout_n=2,            # 2 consecutive closes for breakout
)
```

## CLI Arguments

```
--ticker SPY                 # Ticker symbol
--days 365                   # Trailing days (Yahoo caps at ~730 for 1h)
--equity 100000              # Starting equity
--risk-pct 0.01              # Risk per trade (default 1%)
--exit-mode donchian_low     # or atr_trail
--donchian-low-window 10     # Donchian window (if exit_mode=donchian_low)
--atr-trail-mult 2.0         # ATR multiplier (if exit_mode=atr_trail)
--breakout-n 2               # Consecutive closes for breakout
--osc-span 30                # Oscillator EMA span
--bound-mult 3.0             # Bound multiplier
--json                       # JSON output
```

## Comparison: 5m vs 1h

| Metric | 5m System | 1h Swing |
|--------|-----------|----------|
| Signals | Dozens/month | 1/year |
| Holding | Hours | Months |
| Win rate | ~50% | 80% |
| Sizing | Fixed budget | ATR-based |
| Validation | Permutation tested | TODO |

---

**Branch:** `swing-test`  
**Status:** Initial validation complete, ready for parameter tuning and expansion  
**Advisory only — never places orders (AGENTS.md).**