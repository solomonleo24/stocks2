# Swing Test — Relaxed Parameters Results

**Branch:** `swing-test`  
**Date:** 2026-12-24  
**Configuration:** Relaxed thresholds to increase signal frequency

## Parameter Changes

Based on feedback, I've relaxed the oscillator thresholds:

| Parameter | Original | Relaxed | Change |
|-----------|----------|---------|--------|
| **Position threshold** (`bound_mult`) | 3.0 | 2.0 | -33% (more sensitive) |
| **Velocity threshold** | N/A (not used) | 1.0 | Added |
| **Breakout threshold** (`breakout_n`) | 2 | 1 | -50% (faster entry) |
| **Exit window** (Donchian low) | 10 days | 5 days | -50% (tighter exit) |

### Rationale

1. **Position threshold 3.0 → 2.0**: Lower the bound multiplier to make the oscillator more sensitive to displacement from the mean
2. **Velocity threshold 1.0**: Require |v| > 1.0 × σ_v to confirm momentum (added as new filter)
3. **Breakout threshold 2 → 1**: Enter on first close outside the bound instead of waiting for 2 consecutive closes
4. **Donchian low 10 → 5 days**: Tighter exit to capture profits sooner

## Results (Relaxed Parameters, 365 Days, 5-Day Donchian Exit)

| Ticker | Trades | P&L | Return % | Win Rate | Max DD | Change vs Original |
|--------|--------|-----|----------|----------|--------|-------------------|
| **SPY** | 1 | +$8,631 | +8.63% | 100% | -12.36% | -$1,457 (-1.46%) |
| **QQQ** | 1 | +$10,598 | +10.60% | 100% | -16.81% | -$802 (-0.80%) |
| **AAPL** | 1 | +$17,212 | +17.21% | 100% | -7.51% | +$6,170 (+6.17%) |
| **MSFT** | 1 | +$13,628 | +13.63% | 100% | -21.59% | +$6,142 (+6.14%) |
| **NVDA** | 1 | -$14,147 | -14.15% | 0% | -30.77% | -$2,728 (-2.73%) |

**Aggregate:** 5 trades, +$35,922 (+7.18% avg), 80% win rate

### Comparison: Original vs Relaxed

| Metric | Original (3.0, 2, 10-day) | Relaxed (2.0, 1, 5-day, v>1σ) |
|--------|---------------------------|--------------------------------|
| **Avg return** | +5.72% | +7.18% (+1.46%) |
| **Total P&L** | +$28,597 | +$35,922 (+$7,325) |
| **Win rate** | 80% | 80% (unchanged) |
| **Signals per ticker** | 1/year | 1/year (unchanged) |
| **Max drawdown (avg)** | -17.95% | -17.81% (slightly better) |

## Key Observations

### 1. Still Very Selective

Despite relaxing all thresholds, we still only get **1 signal per ticker per year**. This suggests:
- The oscillator is fundamentally conservative on 1h bars
- The velocity threshold (|v| > 1.0 × σ_v) may be filtering out most signals
- The 2σ bound (bound_mult=2.0) is still quite wide

### 2. Mixed Results by Ticker

- **Winners improved**: AAPL (+6.17%), MSFT (+6.14%) — tighter exit captured more profit
- **Losers got worse**: NVDA (-2.73%), SPY (-1.46%) — earlier entry on false breakouts
- **QQQ**: Slight degradation (-0.80%)

### 3. AAPL and MSFT Benefited Most

The relaxed parameters worked best for:
- **AAPL**: +17.21% (vs +11.04% original) — best risk-adjusted return
- **MSFT**: +13.63% (vs +7.49% original) — significant improvement

These are lower-volatility stocks where the tighter exit (5-day Donchian) captured profits before giving them back.

### 4. NVDA Still the Problem Child

NVDA remains the only loser, and the relaxed parameters made it worse:
- Original: -$11,419 (-11.42%)
- Relaxed: -$14,147 (-14.15%)
- **Insight**: High-volatility stocks need either:
  - Tighter stops (but ATR trail didn't work)
  - Additional filters (ADX gate? RVOL?)
  - Or should be excluded from this strategy

### 5. No Increase in Signal Frequency

Unexpected: relaxing all thresholds didn't increase the number of signals. Possible reasons:
- The velocity threshold (|v| > 1.0 × σ_v) is too restrictive
- The 1h bar frequency is inherently low-signal
- The breakout condition (close outside 2σ bound) is still rare on 1h bars

## Recommendations

### Option 1: Remove Velocity Threshold

Test without the velocity filter to see if it increases signal frequency:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0
```

### Option 2: Even More Relaxed Bound

Try bound_mult=1.5 or 1.0 to make the oscillator even more sensitive:

```bash
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 1.5 --velocity-threshold 0
```

### Option 3: Add ADX Gate

Currently the ADX gate is disabled (adx_value = None). Implementing it could filter out false breakouts in ranging markets:

```bash
# TODO: Implement ADX computation and mapping
# Would require fetching daily OHLC and computing Wilder ADX(14)
```

### Option 4: Test Shorter Timeframes

The 1h bars may be too slow for this oscillator. Consider:
- **30-minute bars**: More signals, still swing-like
- **15-minute bars**: Closer to the original 5m system but more filtered

### Option 5: Exclude High-Volatility Stocks

Add a volatility filter to exclude NVDA-like names:

```bash
# Use RV floor gate (already exists in the codebase)
python -m src.strategy.turtle.rv_floor --tickers SPY,QQQ,AAPL,MSFT
```

## Next Steps

1. **Test without velocity threshold** — See if it increases signal frequency
2. **Try even more relaxed bound** (1.5 or 1.0) — Get more signals
3. **Implement ADX gate** — Filter out false breakouts in ranging markets
4. **Add RVOL filter** — Only trade on high relative volume days
5. **Test 30-minute bars** — More signals while staying swing-like

## Files Modified

- `src/strategy/turtle_rev/backtest_swing.py` — Added velocity_threshold parameter
- `src/strategy/turtle_rev/swing_test.py` — Added --velocity-threshold CLI argument
- `data/turtle_rev/*_swing_trades.csv` — Updated trade ledgers

## Usage Example

```bash
# Relaxed parameters (current test)
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 1

# Without velocity filter
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 2 --velocity-threshold 0

# More relaxed bound
python -m src.strategy.turtle_rev.swing_test --ticker SPY --days 365 \
  --exit-mode donchian_low --donchian-low-window 5 --breakout-n 1 \
  --bound-mult 1.5 --velocity-threshold 0
```

---

**Conclusion:** The relaxed parameters improved aggregate returns (+1.46%) but didn't increase signal frequency. The system remains very selective on 1h bars. Next step is to test without the velocity filter and try even more relaxed bounds to see if we can get more signals.

**Advisory only — never places orders (AGENTS.md).**