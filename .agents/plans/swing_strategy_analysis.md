# Swing Trading Strategy Development - Analysis & Next Steps

**Date:** 2026-12-24  
**Branch:** `swing-test`  
**Status:** Initial validation complete, ensemble failed permutation test

## Summary

I've completed an initial systematic exploration of swing trading strategies for mega-cap stocks. Here's what was tested and found:

## Signal Families Tested

### ✅ PASSED Individual Validation

1. **Trend-Following (Donchian Breakout + ADX ≥ 25)**
   - Profit Factor: 1.97
   - Win Rate: 44.4%
   - Total PnL: $40,771
   - Trades: 63
   - **Assessment:** Strong individual performance

2. **Mean-Reversion (Bollinger Bands + ADX ≤ 20)**
   - Profit Factor: 4.14
   - Win Rate: 85.3%
   - Total PnL: $19,808
   - Trades: 34
   - **Assessment:** Excellent individual performance

### ❌ FAILED Individual Validation

3. **Momentum (Volume-Confirmed Breakout)**
   - Profit Factor: 0.65
   - Win Rate: 42.9%
   - Total PnL: -$14,629
   - Trades: 84
   - **Assessment:** Unprofitable, rejected

## Ensemble Strategy Results

I combined the two winning signals into a regime-aware ensemble:
- **TREND regime (ADX ≥ 25):** Use trend-following
- **RANGE regime (ADX ≤ 20):** Use mean-reversion
- **NEUTRAL regime:** No new entries

### Ensemble Backtest Results

```
Total trades: 65
Total PnL: $12,621
Win rate: 60.0%
Profit factor: 1.35
```

**Per-ticker breakdown:**
- SPY: -$1,824 (PF: 0.85) ❌
- QQQ: +$2,366 (PF: 1.33) ✓
- AAPL: +$6,880 (PF: 2.87) ✓
- MSFT: +$146 (PF: 1.02) ~
- GOOGL: +$77 (PF: 1.02) ~
- NVDA: +$4,976 (PF: 7.54) ✓

**Regime breakdown:**
- TREND: -$18,345 (WR: 38.7%) ❌
- RANGE: +$30,967 (WR: 79.4%) ✓

**Signal breakdown:**
- TREND signal: +$4,932 (PF: 1.16) ~
- MEAN_REVERSION signal: +$7,690 (PF: 2.39) ✓

### Validation Results

| Test | Result | Details |
|------|--------|---------|
| **Backtest** | ✓ PASS | PnL > 0, WR > 40%, PF > 1.3 |
| **Permutation** | ✗ FAIL | p-value = 0.7662 (need p < 0.05) |
| **Walk-forward** | ✓ PASS | Test period profitable (+$757) |

**Overall: ✗ FAILED** (permutation test)

## Key Findings

### 1. Mean-Reversion is the Star

The mean-reversion signal (Bollinger Bands in range regime) is **exceptionally strong**:
- PF: 4.14 (individual), 2.39 (ensemble)
- WR: 85.3% (individual), 77.3% (ensemble)
- Works in RANGE regime (ADX ≤ 20)

### 2. Trend-Following is Regime-Sensitive

The trend-following signal works well individually but **struggles in the ensemble**:
- Individual: PF 1.97, WR 44.4%
- Ensemble: PF 1.16, WR 51.2%
- **Problem:** TREND regime trades lost money (-$18,345)

### 3. SPY is a Loser

SPY had negative PnL (-$1,824) in the ensemble:
- Possible over-trading on the benchmark
- Need tighter filters or exclusion

### 4. Permutation Test Failure

The ensemble's PnL ($12,621) is **not statistically significant**:
- Null mean PnL: $3,595
- Null std PnL: $7,592
- Real PnL is within 1 standard deviation of the null
- **Conclusion:** The strategy's edge may be noise, not skill

## Why the Ensemble Failed

### Hypothesis 1: Regime Detection is Flawed

The ADX-based regime classification may be:
- Too coarse (only 3 regimes)
- Lagging (ADX is a lagging indicator)
- Not capturing the right market states

**Evidence:** TREND regime trades lost money despite using a signal that works individually.

### Hypothesis 2: Signal Interaction is Negative

Combining two signals may create:
- Conflicting entries/exits
- Over-trading (65 trades vs 63 + 34 = 97 individual)
- Regime-switching whipsaw

**Evidence:** Ensemble PnL ($12,621) < sum of individual PnLs ($60,579).

### Hypothesis 3: Mean-Reversion is Carrying the Load

The ensemble may be profitable **only** because of mean-reversion:
- Mean-reversion: +$7,690 (61% of total PnL)
- Trend-following: +$4,932 (39% of total PnL)
- But TREND regime trades lost $18,345

**Evidence:** RANGE regime trades were +$30,967, TREND regime trades were -$18,345.

## Next Steps

### Option 1: Focus on Mean-Reversion Only

Drop trend-following entirely and build a **mean-reversion-only strategy**:
- Individual PF: 4.14 (excellent)
- Individual WR: 85.3% (excellent)
- Simpler, cleaner logic
- **Test:** Run permutation test on mean-reversion alone

### Option 2: Improve Regime Detection

Refine the regime classification:
- Use multiple indicators (ADX + EMA slope + volatility)
- Add hysteresis to prevent whipsaw
- Test different ADX thresholds

### Option 3: Add More Signal Families

Test additional uncorrelated signals:
- **Volatility breakout:** ATR expansion
- **Relative strength:** Outperformance vs SPY
- **Gap trading:** Overnight gap fill/reversal
- **Seasonality:** Time-of-month/year effects

### Option 4: Parameter Tuning

Tune the existing signals:
- Donchian window: Test 15, 20, 25, 30
- ADX thresholds: Test 20, 25, 30
- Bollinger parameters: Test 15/2.0, 20/2.5, 25/2.0

### Option 5: Different Validation Approach

The permutation test may be too strict:
- Use different block sizes (10, 20, 30 days)
- Test on different time periods
- Use out-of-sample validation instead

## Recommended Approach

**I recommend Option 1: Focus on Mean-Reversion Only**

Rationale:
1. **Strongest individual signal** (PF 4.14, WR 85.3%)
2. **Simpler to validate** (one signal, one regime)
3. **Less overfitting risk** (fewer parameters)
4. **Clear regime filter** (only trade in RANGE, ADX ≤ 20)

**Next actions:**
1. Run permutation test on mean-reversion alone
2. Test parameter sensitivity (BB period, std, ADX threshold)
3. Validate across all tickers
4. Document when it works/fails (regime analysis)
5. Build walk-forward validation

## Files Created

- `src/strategy/swing_lab.py` — Signal testing laboratory
- `src/strategy/swing_ensemble.py` — Ensemble strategy with validation
- `swing_ensemble_validation.log` — Full validation output
- `data/swing_ensemble_validation.json` — Results data

## Conclusion

The initial exploration revealed that:
1. **Two signal families work individually** (trend-following, mean-reversion)
2. **Combining them doesn't help** (ensemble failed permutation test)
3. **Mean-reversion is the strongest signal** (PF 4.14, WR 85.3%)

**Recommendation:** Focus on mean-reversion-only strategy and validate rigorously before adding complexity.

---

**Advisory only — never places orders (AGENTS.md).**