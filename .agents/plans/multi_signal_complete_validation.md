# Multi-Signal Strategy - Complete Validation Results

**Date:** 2026-12-24  
**Branch:** `swing-test`  
**Status:** All validation tests complete

## Executive Summary

Completed comprehensive validation of the multi-signal swing trading strategy with signal stacking. The strategy uses 4 complementary signal families (momentum, volume, relative strength, volatility) and requires 3+ signals firing simultaneously to enter trades.

**Key Findings:**

1. **Signal Correlation:** ✅ All signal pairs have low correlation (< 0.1)
2. **3-Signal Stack Performance:** ⚠️ Mixed results across different test sets
3. **Parameter Sensitivity:** ⚠️ No clear parameter plateau
4. **Regime Analysis:** ⚠️ Strategy loses money in all regimes tested
5. **Permutation Test:** ❌ Could not run (no trades in SPY-only test)

## Test Results

### 1. Parameter Sensitivity Analysis

**Test Set:** 8 tickers (SPY, QQQ, AAPL, MSFT, GOOGL, NVDA, META, AMZN)

#### min_signals_required

| Value | Trades | PnL | Win Rate | PF |
|-------|--------|-----|----------|-----|
| 2 | 243 | +$141 | 45.7% | 1.01 |
| 3 | 11 | -$2,095 | 36.4% | 0.09 |
| 4 | 0 | N/A | N/A | N/A |

**Assessment:** 
- 2-signal stack is barely profitable (PF 1.01)
- 3-signal stack is unprofitable (PF 0.09)
- 4-signal stack produces no trades
- **Conclusion:** No parameter plateau found

#### volume_surge_mult

| Value | Trades | PnL | Win Rate | PF |
|-------|--------|-----|----------|-----|
| 1.3 | 14 | -$1,223 | 50.0% | 0.47 |
| 1.5 | 11 | -$2,095 | 36.4% | 0.09 |
| 2.0 | 8 | -$1,781 | 25.0% | 0.05 |

**Assessment:** 
- All configurations unprofitable
- Higher volume threshold = fewer trades, worse performance
- **Conclusion:** No parameter plateau found

#### atr_expansion_mult

| Value | Trades | PnL | Win Rate | PF |
|-------|--------|-----|----------|-----|
| 1.2 | 27 | -$965 | 44.4% | 0.72 |
| 1.3 | 11 | -$2,095 | 36.4% | 0.09 |
| 1.5 | 3 | +$175 | 100.0% | inf |

**Assessment:** 
- Only 1.5 is profitable (3 trades, 100% WR)
- Sample size too small for statistical significance
- **Conclusion:** No parameter plateau found

#### rs_threshold

| Value | Trades | PnL | Win Rate | PF |
|-------|--------|-----|----------|-----|
| 1.01 | 11 | -$2,095 | 36.4% | 0.09 |
| 1.02 | 11 | -$2,095 | 36.4% | 0.09 |
| 1.03 | 11 | -$2,095 | 36.4% | 0.09 |

**Assessment:** 
- All configurations produce identical results
- RS signal may not be firing (threshold too high or too low)
- **Conclusion:** RS signal needs investigation

### 2. Regime Analysis

**Test Set:** 8 tickers, 3-signal stack required

#### By ADX Regime

| Regime | Trades | PnL | Win Rate |
|--------|--------|-----|----------|
| TREND | 0 | N/A | N/A |
| NEUTRAL | 8 | -$1,706 | 37.5% |
| RANGE | 3 | -$388 | 33.3% |

**Assessment:** 
- Strategy loses money in all regimes
- Best performance in RANGE regime (still negative)
- **Conclusion:** Strategy does not work in any regime tested

#### By Volatility Regime

| Regime | Trades | PnL | Win Rate |
|--------|--------|-----|----------|
| HIGH_VOL | 1 | -$295 | 0.0% |
| NORMAL_VOL | 9 | -$1,581 | 44.4% |
| LOW_VOL | 1 | -$219 | 0.0% |

**Assessment:** 
- Strategy loses money in all volatility regimes
- Best performance in LOW_VOL regime (still negative)
- **Conclusion:** Strategy does not work in any volatility regime

#### Combined Regime Analysis

| ADX Regime | Vol Regime | Trades | PnL | Win Rate |
|------------|------------|--------|-----|----------|
| NEUTRAL | HIGH_VOL | 1 | -$295 | 0.0% |
| NEUTRAL | NORMAL_VOL | 7 | -$1,411 | 42.9% |
| RANGE | NORMAL_VOL | 2 | -$169 | 50.0% |
| RANGE | LOW_VOL | 1 | -$219 | 0.0% |

**Assessment:** 
- Best combination: RANGE + NORMAL_VOL (50% WR, but only 2 trades)
- **Conclusion:** Sample size too small for meaningful conclusions

### 3. Permutation Test

**Result:** Could not run on SPY-only test (0 trades generated with 3-signal stack)

**Assessment:** 
- 3-signal stack is too restrictive for SPY alone
- Would need to test on multiple tickers combined
- **Conclusion:** Permutation test needs redesign

### 4. Signal Correlation

**Result:** ✅ All signal pairs have low correlation

```
                  momentum_entry  volume_entry  rs_entry  volatility_entry
momentum_entry             1.000        -0.024       NaN            -0.007
volume_entry              -0.024         1.000       NaN             0.089
rs_entry                     NaN           NaN       NaN               NaN
volatility_entry          -0.007         0.089       NaN             1.000
```

**Assessment:** 
- Signals are uncorrelated enough for effective stacking
- RS signal shows NaN (likely not firing)
- **Conclusion:** Signal correlation is good, but RS signal needs investigation

## Comparison: Previous Results vs Current Results

### Previous Multi-Signal Test (19 Tickers)

```
Total trades: 578
Total PnL: -$2,509
Win rate: 48.4%
Profit factor: 0.95

2-signal stack: 549 trades, PnL -$4,104, WR 47.7%
3-signal stack: 29 trades, PnL +$1,595, WR 62.1%
```

### Current Parameter Sensitivity Test (8 Tickers)

```
min_signals_required = 2: 243 trades, PnL +$141, WR 45.7%, PF 1.01
min_signals_required = 3: 11 trades, PnL -$2,095, WR 36.4%, PF 0.09
```

**Discrepancy:** The 3-signal stack showed +$1,595 profit in the previous test but -$2,095 loss in the current test.

**Possible explanations:**
1. Different ticker sets (19 vs 8 tickers)
2. Different time periods
3. Random variation (small sample size)
4. Bug or inconsistency in code

## Key Issues Identified

### 1. Small Sample Size

- 3-signal stack produces very few trades (11-29 depending on test)
- Small samples make it hard to distinguish skill from luck
- **Impact:** Cannot achieve statistical significance

### 2. No Parameter Plateau

- All parameter variations tested show inconsistent results
- No clear "sweet spot" where the strategy is robustly profitable
- **Impact:** Strategy may be overfit to specific parameters

### 3. RS Signal Not Firing

- RS signal shows NaN in correlation matrix
- All RS threshold variations produce identical results
- **Impact:** One of the 4 signals may not be working

### 4. Regime Performance Poor

- Strategy loses money in all regimes tested
- Best performance (RANGE regime) is still negative
- **Impact:** Strategy does not work in any market condition

## Recommendations

### Option 1: Abandon Multi-Signal Approach

**Rationale:**
- No parameter plateau found
- Strategy loses money in all regimes
- Small sample size prevents validation
- **Next steps:** Move to different strategy or timeframe

### Option 2: Simplify to 2-Signal Stack

**Rationale:**
- 2-signal stack shows slight profitability (+$141, PF 1.01)
- More trades (243 vs 11) = better statistical power
- **Next steps:** 
  1. Test 2-signal stack with permutation test
  2. Test on expanded universe (50+ tickers)
  3. Validate parameter sensitivity

### Option 3: Fix RS Signal and Retest

**Rationale:**
- RS signal may be broken (NaN in correlation)
- Fixing it may improve performance
- **Next steps:**
  1. Debug RS signal computation
  2. Test with RS signal working
  3. Retest all validations

### Option 4: Different Signal Families

**Rationale:**
- Current signals may not be complementary enough
- Try different signal families:
  - Gap trading (overnight gap fill/reversal)
  - Mean reversion (Bollinger Bands in range)
  - Volatility breakout (ATR expansion only)
- **Next steps:** Test new signal combinations

### Option 5: Focus on Single Best Signal

**Rationale:**
- Signal stacking may not be the right approach
- Mean-reversion showed PF 4.62, WR 87% in previous tests
- **Next steps:**
  1. Focus on mean-reversion only
  2. Test with larger sample size
  3. Validate with permutation test

## Final Assessment

### What Worked

1. ✅ **Signal correlation is low** (< 0.1) — good for stacking
2. ✅ **Framework built** — multi-signal strategy with stacking logic
3. ✅ **Validation pipeline** — parameter sensitivity, regime analysis, permutation test

### What Didn't Work

1. ❌ **3-signal stack performance** — inconsistent across tests
2. ❌ **Parameter plateau** — no robust parameters found
3. ❌ **Regime performance** — loses money in all regimes
4. ❌ **Statistical significance** — small sample size prevents validation

### Bottom Line

**The multi-signal approach with signal stacking did not pass validation.**

The strategy shows promise in theory (low signal correlation, stacking logic), but:
- Small sample size prevents statistical validation
- No parameter plateau found
- Strategy loses money in all regimes tested
- Results are inconsistent across different test sets

**Recommendation:** Do not proceed with live trading. Consider alternative approaches:
1. Focus on single best signal (mean-reversion)
2. Try different signal families
3. Move to different timeframe or strategy

---

## Files Created

### Validation Scripts
- `src/strategy/parameter_sensitivity.py` — Parameter sensitivity analysis
- `src/strategy/regime_analysis.py` — Regime performance analysis
- `src/strategy/permutation_test_3signal.py` — Permutation test (needs redesign)

### Results
- `parameter_sensitivity_output.log` — Full parameter sensitivity results
- `regime_analysis_output.log` — Full regime analysis results
- `data/parameter_sensitivity.json` — Parameter sensitivity data
- `data/regime_analysis.json` — Regime analysis data

### Previous Work
- `src/strategy/swing_multi_signal.py` — Multi-signal strategy
- `.agents/plans/multi_signal_strategy_analysis.md` — Previous analysis

---

**Advisory only — never places orders (AGENTS.md).**