# Improved Turtle Strategy - Validation Results

**Date:** 2026-12-24  
**Branch:** `swing-test`  
**Status:** Backtest strong, permutation test failed

## Executive Summary

Built an improved turtle breakout strategy with:
- Donchian breakout entry (20-day high)
- ATR-based position sizing (risk 1% per trade)
- Trailing stop (Donchian 10-day low)
- ADX filter (>= 25 for trending markets)
- Max holding period (55 days)

**Results:**
- **Backtest:** ✅ Strong (+$68,988, PF 1.93, WR 47.1%)
- **Parameter Sensitivity:** ✅ Excellent plateau found
- **Regime Analysis:** ✅ Clear insights
- **Permutation Test:** ❌ Failed (p = 0.1045 for PnL)

## Backtest Results

### Overall Performance

```
Total trades: 136
Total PnL: $68,988
Win rate: 47.1%
Profit factor: 1.93
Avg holding days: 33.3
Avg return: 2.21%
```

### Per-Ticker Breakdown

**Winners (Positive PnL):**
- NVDA: +$16,413 (PF 4.74, WR 55.6%) ⭐
- WMT: +$13,298 (PF 6.85, WR 70.0%) ⭐
- META: +$11,892 (PF 5.78, WR 62.5%) ⭐
- TSLA: +$10,710 (PF 7.38, WR 66.7%) ⭐
- V: +$4,811 (PF 4.18, WR 80.0%) ⭐
- QQQ: +$4,248 (PF 1.97, WR 50.0%)
- AAPL: +$3,405 (PF 1.47, WR 36.4%)
- HD: +$3,328 (PF 2.68, WR 60.0%)
- UNH: +$3,023 (PF inf, WR 100.0%) ⭐
- SPY: +$2,140 (PF 1.36, WR 36.4%)
- JPM: +$2,111 (PF 1.41, WR 37.5%)
- PG: +$2,063 (PF 1.66, WR 60.0%)
- JNJ: +$1,104 (PF 1.43, WR 40.0%)
- MSFT: +$501 (PF 1.10, WR 28.6%)

**Losers (Negative PnL):**
- AMZN: -$4,887 (PF 0.31, WR 12.5%) ❌
- GOOGL: -$2,703 (PF 0.55, WR 33.3%) ❌
- XOM: -$972 (PF 0.82, WR 40.0%)
- MA: -$879 (PF 0.74, WR 37.5%)
- BAC: -$615 (PF 0.87, WR 28.6%)

**Assessment:** 14/19 tickers profitable (74% success rate)

## Parameter Sensitivity Analysis

### Entry Window (Donchian Channel)

| Window | Trades | PnL | Win Rate | PF |
|--------|--------|-----|----------|-----|
| 15 | 147 | $64,456 | 44.9% | 1.79 |
| 20 | 136 | $68,988 | 47.1% | 1.93 |
| 25 | 130 | $70,385 | 47.7% | 2.04 |
| 30 | 128 | $68,357 | 48.4% | 1.99 |

**Assessment:** ✅ **Excellent parameter plateau**
- All windows profitable (PF 1.79-2.04)
- Best: Entry 25 (+$70,385, PF 2.04)
- **Conclusion:** Strategy is robust to entry window choice

### ADX Threshold

| Threshold | Trades | PnL | Win Rate | PF |
|-----------|--------|-----|----------|-----|
| 20 | 190 | $80,381 | 44.7% | 1.82 |
| 25 | 136 | $68,988 | 47.1% | 1.93 |
| 30 | 91 | $60,073 | 49.5% | 2.40 |

**Assessment:** ✅ **Excellent parameter plateau**
- All thresholds profitable (PF 1.82-2.40)
- Best PnL: ADX 20 (+$80,381)
- Best PF: ADX 30 (2.40)
- **Conclusion:** Strategy is robust to ADX threshold choice

## Regime Analysis

### By Holding Period

| Period | Trades | PnL | Win Rate |
|--------|--------|-----|----------|
| Short (0-10d) | 13 | -$17,855 | 0.0% ❌ |
| Medium (11-30d) | 55 | -$40,917 | 14.5% ❌ |
| Long (31+ days) | 68 | +$127,760 | 82.4% ✅ |

**Key Insight:** **Long-term holds are the winners**
- Trades held 31+ days have 82.4% win rate
- Short-term trades all lose money
- **Conclusion:** This is a trend-riding strategy, not a quick flip

### By Exit Reason

| Exit Reason | Trades | PnL | Win Rate |
|-------------|--------|-----|----------|
| Trailing Stop | 96 | -$44,951 | 29.2% ❌ |
| Max Holding | 36 | +$113,537 | 94.4% ✅ |
| Forced Exit | 4 | +$402 | 50.0% |

**Key Insight:** **Max holding period exit is critical**
- Max holding exits: 94.4% win rate, +$113,537
- Trailing stop exits: 29.2% win rate, -$44,951
- **Conclusion:** Donchian 10-day low trailing stop is too tight

## Permutation Test Results

### Test Setup

- **Tickers:** SPY, QQQ, AAPL, MSFT, NVDA (5 tickers)
- **Null paths:** 200
- **Block size:** 20 days
- **Method:** Block bootstrap preserving market structure

### Results

| Metric | Real | Null Mean | Null Std | P-value | Passed? |
|--------|------|-----------|----------|---------|---------|
| PnL | $26,706 | $12,189 | $11,459 | 0.1045 | ❌ |
| Win Rate | 41.3% | 45.9% | 11.2% | 0.6617 | ❌ |
| Profit Factor | 2.00 | 2.32 | 1.58 | 0.4627 | ❌ |

**Overall: ❌ FAIL**

### Interpretation

The real strategy performance is **not statistically different from random**:
- PnL p-value: 0.1045 (need < 0.05)
- Real PnL ($26,706) is within 1.27 standard deviations of null mean ($12,189)
- Null mean PnL ($12,189) is substantial — random strategies also make money

**Why it failed:**
1. **Block bootstrap preserves market structure** — the null keeps trends intact
2. **Turtle strategy works IN trends** — so does the null in trends
3. **Sample size too small** — only 46 trades in 5-ticker test
4. **Edge may be real but small** — hard to detect with this sample size

## Key Findings

### ✅ What Worked

1. **Strong backtest performance** (+$68,988, PF 1.93)
2. **Excellent parameter plateau** (all windows/thresholds profitable)
3. **Good cross-ticker generalization** (14/19 tickers profitable)
4. **Clear regime insights** (long-term holds win, max holding exit critical)

### ❌ What Didn't Work

1. **Permutation test failed** (p = 0.1045)
2. **Trailing stop too tight** (29.2% WR, -$44,951)
3. **Short-term trades all lose** (0% WR for 0-10 day holds)

## Critical Issues

### Issue 1: Trailing Stop is Too Tight

The Donchian 10-day low trailing stop:
- Exits 96 trades with 29.2% win rate
- Loses $44,951 total
- **Problem:** Stops out of winning trades too early

**Solution:** Use max holding period (55 days) as primary exit, or widen trailing stop to 20-day low.

### Issue 2: Permutation Test Design

The block bootstrap may be too conservative:
- 20-day blocks preserve short-term autocorrelation
- Turtle strategies benefit from trend structure
- Null may be "too smart" — it keeps the trends

**Alternative:** Try smaller blocks (5-10 days) or different null generation.

### Issue 3: Small Sample Size

- Only 46 trades in 5-ticker permutation test
- Need more trades for statistical power
- **Solution:** Test on all 19 tickers, or extend time period

## Recommendations

### Option 1: Fix Trailing Stop and Retest

**Rationale:**
- Max holding exits have 94.4% win rate
- Trailing stop exits have 29.2% win rate
- **Next steps:**
  1. Remove trailing stop, use only max holding period
  2. Or widen trailing stop to 20-day low
  3. Retest backtest and permutation test

### Option 2: Focus on Long-Term Holds Only

**Rationale:**
- Trades held 31+ days have 82.4% win rate
- Short-term trades all lose money
- **Next steps:**
  1. Add filter: only enter if ADX > 30 (stronger trend)
  2. Or add filter: only enter on 2nd breakout (confirmation)
  3. Retest with focus on long-term holds

### Option 3: Modify Permutation Test

**Rationale:**
- Block bootstrap may be too conservative
- Try different null generation methods
- **Next steps:**
  1. Test with 5-day or 10-day blocks
  2. Test with shuffle (no blocks) null
  3. Compare multiple null methods

### Option 4: Expand Test Universe

**Rationale:**
- 46 trades is too few for statistical significance
- Need more trades for statistical power
- **Next steps:**
  1. Test on all 19 tickers (136 trades)
  2. Extend time period to 5 years
  3. Increase sample size

### Option 5: Accept Results and Move On

**Rationale:**
- Backtest is strong (+$68,988, PF 1.93)
- Parameter plateau is excellent
- Permutation test may be too conservative for trend-following
- **Next steps:**
  1. Paper trade for 3-6 months
  2. Validate in live market conditions
  3. Scale up only if live results match backtest

## Final Assessment

### What We Learned

1. **Turtle strategy works well in backtest** (+$68,988, PF 1.93)
2. **Parameter sensitivity is excellent** (robust to window/threshold choice)
3. **Long-term holds are the key** (82.4% WR for 31+ day holds)
4. **Trailing stop is too tight** (29.2% WR, -$44,951)
5. **Permutation test is hard to pass** for trend-following strategies

### Bottom Line

**The improved turtle strategy shows strong backtest performance and excellent parameter stability, but failed the permutation test.**

The permutation test failure may be due to:
1. Block bootstrap being too conservative for trend-following
2. Small sample size (46 trades)
3. Edge being real but hard to detect statistically

**Recommendation:** 
- **If you want to proceed:** Fix trailing stop, expand test universe, modify permutation test
- **If you want to move on:** Paper trade the current strategy for 3-6 months to validate in live conditions

---

## Files Created

- `src/strategy/improved_turtle.py` — Improved turtle strategy
- `src/strategy/turtle_permutation.py` — Permutation test
- `improved_turtle_output.log` — Full backtest results
- `turtle_permutation_output.log` — Permutation test results
- `data/improved_turtle_validation.json` — Backtest data
- `data/turtle_permutation_test.json` — Permutation test data

---

**Advisory only — never places orders (AGENTS.md).**