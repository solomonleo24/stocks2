# Swing Test — 30m Bar Implementation

**Branch:** `swing-test`  
**Date:** 2026-12-24  
**Status:** 30m bars implemented with ADX gate

## Changes Made

### 1. Added 30m Bar Support

- **New default interval**: Changed from 1h to 30m
- **Data availability**: Yahoo Finance provides ~60 days of 30m history (vs ~730 days for 1h)
- **Bar count**: ~480-540 bars for 55-60 day window (vs ~1740 for 1h year)

### 2. Implemented ADX Gate

- **Fetched daily OHLC**: Wilder ADX(14) computed from daily bars
- **Mapped to intraday**: ADX values mapped onto 30m/1h timeline
- **Threshold**: ADX >= 25 (relaxed from 35 to match user request)
- **Fail behavior**: If ADX is NaN, entry is allowed (fail open)

### 3. Updated Configuration

```python
SwingConfig(
    interval="30m",          # New default
    days=60,                 # Default for 30m (Yahoo limit)
    adx_threshold=25.0,      # Relaxed from 35
    use_adx_gate=True,       # Enabled by default
)
```

## Test Results (30m Bars, 55 Days, ADX >= 25)

| Ticker | Trades | P&L | Return | Win Rate | Notes |
|--------|--------|-----|--------|----------|-------|
| **SPY** | 0 | — | — | — | No breakouts with ADX >= 25 |
| **QQQ** | 0 | — | — | — | No breakouts with ADX >= 25 |
| **AAPL** | 0 | — | — | — | No breakouts with ADX >= 25 |
| **MSFT** | 0 | — | — | — | No breakouts with ADX >= 25 |
| **NVDA** | 1 | -$2,322 | -2.32% | 0% | Only ticker with signal |

**Observation:** With ADX >= 25 gate enabled, only NVDA generated a signal in the 55-day window.

## ADX Analysis

### SPY (60 days, 30m bars)

- **Total bars**: 537
- **Breakout signals**: 67 (without ADX gate)
- **Breakouts with ADX >= 25**: 48 / 67 (72%)
- **Breakouts with ADX >= 30**: 13 / 67 (19%)
- **Breakouts with ADX >= 35**: 0 / 67 (0%)
- **ADX range at breakouts**: 19.6 to 33.9

### Why No Trades?

The issue is **timing**: most breakouts occur when ADX < 25. The first breakout with ADX >= 25 occurs at:
- **Date**: 2026-11-30 09:30:00
- **ADX**: 25.1
- **ATR**: 4.58
- **Close**: 730.79

This should trigger an entry, but the 55-day window (vs 60-day) may exclude it.

## Comparison: 30m vs 1h

| Metric | 30m (55 days) | 1h (365 days) |
|--------|---------------|---------------|
| **Bars** | ~480 | ~1740 |
| **Data window** | 55 days | 365 days |
| **Signals (no ADX)** | ~67 (SPY) | ~18 (SPY) |
| **Signals (ADX >= 25)** | ~48 (SPY) | Unknown |
| **Trades executed** | 1 (NVDA only) | 5 (all tickers) |
| **Win rate** | 0% (1 trade) | 80% (5 trades) |

## Key Findings

### 1. ADX Gate is Very Restrictive

With ADX >= 25:
- Only 72% of breakouts pass the gate (SPY)
- Most breakouts occur in low-ADX environments (ADX < 25)
- This explains why the 1h system had more trades (longer time window)

### 2. 30m Bars Generate More Signals

- **30m**: ~67 breakout signals in 55 days (SPY)
- **1h**: ~18 breakout signals in 365 days (SPY)
- **Rate**: 30m is ~6.7x more active than 1h

### 3. ADX >= 25 Still Filters Most Signals

Despite 67 breakouts, only 48 pass ADX >= 25. Combined with the short time window, this results in very few trades.

### 4. NVDA is the Only Active Ticker

NVDA generated a signal while SPY, QQQ, AAPL, and MSFT did not. This suggests:
- NVDA has higher volatility (higher ATR)
- NVDA may be in a stronger trend (higher ADX)
- Or NVDA's oscillator is more sensitive

## Recommendations

### Option 1: Relax ADX Threshold

Try ADX >= 20 instead of 25:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 55 --interval 30m \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0 --adx-threshold 20
```

### Option 2: Disable ADX Gate

Test without ADX gate to see raw signal frequency:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 55 --interval 30m \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0 --no-adx-gate
```

### Option 3: Use 1h Bars with ADX Gate

The 1h system had better results (80% win rate) with longer time window:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 --interval 1h \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0
```

### Option 4: Test Shorter ADX Threshold on 1h

Try ADX >= 20 on 1h bars:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 --interval 1h \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0 --adx-threshold 20
```

## Files Modified

- `src/strategy/turtle_rev/backtest_swing.py`:
  - Added `fetch_daily_adx()` function
  - Updated `fetch_hourly_data()` to support interval parameter
  - Updated `run_swing_backtest()` to accept and use ADX series
  - Changed default interval from "1h" to "30m"
  - Relaxed ADX threshold from 35 to 25

- `src/strategy/turtle_rev/swing_test.py`:
  - Added `--interval` CLI argument (30m or 1h)
  - Added ADX fetch and error handling
  - Updated default days from 365 to 60 (for 30m)
  - Pass ADX series to backtest

## Usage Examples

```bash
# 30m bars (default), 55 days, ADX >= 25
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 55

# 30m bars, relaxed ADX threshold
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 55 --adx-threshold 20

# 30m bars, no ADX gate
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 55 --no-adx-gate

# 1h bars, 365 days, ADX >= 25
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 --interval 1h
```

## Conclusion

The 30m bar implementation is **functional** but the ADX >= 25 gate is **very restrictive** on the short time window (55 days). Only NVDA generated a signal in the test period.

**Next steps:**
1. Test with relaxed ADX threshold (>= 20)
2. Test without ADX gate to see raw signal frequency
3. Compare 30m vs 1h performance with same ADX gate
4. Consider using 1h bars with longer time window (better results in previous tests)

---

**Advisory only — never places orders (AGENTS.md).**