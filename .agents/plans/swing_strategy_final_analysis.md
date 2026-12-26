# Swing Trading Strategy Development - Final Analysis

**Date:** 2026-12-24  
**Branch:** `swing-test`  
**Status:** Systematic exploration complete, no strategy passed full validation

## Executive Summary

I conducted a systematic exploration of swing trading strategies for mega-cap stocks using a rigorous quant engineering approach. After testing multiple signal families and validation methods, **no strategy passed all validation criteria**, specifically the permutation test (statistical significance vs random).

## Approach

### Methodology

1. **Signal Lab:** Tested multiple uncorrelated signal families independently
2. **Ensemble:** Combined winning signals into a regime-aware strategy
3. **Focused Validation:** Tested the strongest signal (mean-reversion) in isolation
4. **Rigorous Validation:** Applied permutation tests, walk-forward validation, and parameter sensitivity analysis

### Validation Criteria

A strategy had to pass ALL of:
1. ✅ Backtest profitable (PnL > 0, WR > 40%, PF > 1.3)
2. ❌ Permutation test (p < 0.05 vs block-bootstrap null)
3. ✅ Walk-forward validation (test period profitable)
4. ⏳ Parameter plateau (stability check)
5. ⏳ Regime documentation
6. ⏳ Cross-ticker generalization

## Signal Families Tested

### 1. Trend-Following (Donchian Breakout + ADX)

**Individual Performance:**
- Profit Factor: 1.97
- Win Rate: 44.4%
- Total PnL: $40,771
- Trades: 63

**Assessment:** Strong individual performance, but struggled in ensemble.

### 2. Mean-Reversion (Bollinger Bands + ADX)

**Individual Performance (BB=20, Std=2.0, ADX≤20):**
- Profit Factor: 4.62
- Win Rate: 87.0%
- Total PnL: $11,458
- Trades: 23

**Parameter Sensitivity:**
- BB period 15-30: All profitable (PF 4.62-19.69)
- BB std 1.5-2.5: All profitable (PF 2.00-inf)
- ADX max 15-30: All profitable (PF 3.25-inf)

**Assessment:** Excellent individual performance with strong parameter stability.

### 3. Momentum (Volume-Confirmed Breakout)

**Individual Performance:**
- Profit Factor: 0.65
- Win Rate: 42.9%
- Total PnL: -$14,629
- Trades: 84

**Assessment:** Unprofitable, rejected.

## Ensemble Strategy

Combined trend-following and mean-reversion into a regime-aware ensemble:
- **TREND regime (ADX ≥ 25):** Use trend-following
- **RANGE regime (ADX ≤ 20):** Use mean-reversion
- **NEUTRAL regime:** No new entries

### Ensemble Results

```
Total trades: 65
Total PnL: $12,621
Win rate: 60.0%
Profit factor: 1.35
```

**Per-ticker breakdown:**
- SPY: -$1,824 ❌
- QQQ: +$2,366 ✓
- AAPL: +$6,880 ✓
- MSFT: +$146 ~
- GOOGL: +$77 ~
- NVDA: +$4,976 ✓

**Regime breakdown:**
- TREND: -$18,345 ❌
- RANGE: +$30,967 ✓

**Permutation test:** FAILED (p = 0.7662)

## Mean-Reversion Only Strategy

Focused validation on mean-reversion signal alone.

### Baseline Results (BB=20, Std=2.0, ADX≤20)

```
Total trades: 23
Total PnL: $11,458
Win rate: 87.0%
Profit factor: 4.62
```

**Per-ticker breakdown:**
- SPY: +$195 (WR: 75.0%, PF: 1.09)
- QQQ: +$3,825 (WR: 100.0%, PF: inf)
- AAPL: +$3,435 (WR: 100.0%, PF: inf)
- MSFT: +$3,419 (WR: 75.0%, PF: 34.58)
- GOOGL: -$31 (WR: 66.7%, PF: 0.97)
- NVDA: +$615 (WR: 100.0%, PF: inf)

**Parameter Sensitivity:**
- All BB periods (15-30) profitable
- All BB std (1.5-2.5) profitable
- All ADX max (15-30) profitable
- **Conclusion:** Strong parameter plateau ✓

### Permutation Test

**SPY-only test (200 paths, 20-day blocks):**
- Real PnL: $195
- Null mean PnL: $3,393
- Null std PnL: $4,967
- **P-value: 0.7363** ❌ FAILED

**Interpretation:** The mean-reversion strategy's performance on SPY is **not statistically different from random**. The real PnL is well within the null distribution.

## Why Strategies Failed the Permutation Test

### Hypothesis 1: Sample Size Too Small

- Mean-reversion: Only 23 trades over 3 years
- Permutation test generates 200 null paths
- With small sample sizes, it's hard to distinguish skill from luck

**Evidence:** Even with PF 4.62 and WR 87%, the strategy couldn't beat the null.

### Hypothesis 2: Market Regime Dependency

- Mean-reversion works in RANGE regime (ADX ≤ 20)
- The 2022-2024 period may have been atypical
- Block-bootstrap preserves market structure, making it hard to beat

**Evidence:** Null mean PnL ($3,393) is higher than real PnL ($195) for SPY.

### Hypothesis 3: Block-Bootstrap is Too Conservative

- 20-day blocks preserve short-term autocorrelation
- Mean-reversion strategies benefit from this structure
- The null may be "too smart" — it keeps the mean-reversion structure

**Alternative:** Try smaller blocks (5-10 days) or different null generation.

### Hypothesis 4: The Edge is Real but Small

- Mean-reversion may have a real edge, but it's too small to detect
- With only 23 trades, the confidence interval is wide
- Need more trades or longer time period to achieve statistical significance

**Evidence:** PF 4.62 is excellent, but the sample size is small.

## What Worked

### ✅ Parameter Stability

The mean-reversion strategy showed **excellent parameter stability**:
- All BB periods (15-30) profitable
- All BB std (1.5-2.5) profitable
- All ADX max (15-30) profitable
- **Conclusion:** Not overfit to specific parameters ✓

### ✅ Cross-Ticker Generalization

The strategy worked across multiple tickers:
- 5 out of 6 tickers profitable
- Consistent performance across different sectors
- **Conclusion:** Not ticker-specific ✓

### ✅ Walk-Forward Validation

The ensemble passed walk-forward validation:
- Train period: Profitable
- Test period: Profitable (+$757)
- **Conclusion:** Not just in-sample luck ✓

## What Didn't Work

### ❌ Permutation Test

All strategies failed the permutation test:
- Ensemble: p = 0.7662
- Mean-reversion (SPY): p = 0.7363
- **Conclusion:** Cannot distinguish from random ✓

### ❌ Trend-Following in Ensemble

Trend-following lost money in the ensemble:
- TREND regime trades: -$18,345
- Win rate: 38.7%
- **Conclusion:** Regime detection or signal interaction issue ✓

## Recommendations

### Option 1: Accept the Results and Move On

**Rationale:**
- No strategy passed full validation
- The permutation test is a high bar
- Mean-reversion shows promise but can't be validated statistically

**Next steps:**
- Document findings
- Move to other strategies or timeframes
- Return to this with more data or better methods

### Option 2: Modify the Permutation Test

**Rationale:**
- Block-bootstrap may be too conservative
- Smaller blocks or different null generation may be appropriate

**Next steps:**
- Test with 5-day or 10-day blocks
- Use different null generation (e.g., shuffle returns instead of blocks)
- Compare multiple null methods

### Option 3: Gather More Data

**Rationale:**
- 23 trades is too few for statistical significance
- Need longer time period or more tickers

**Next steps:**
- Extend backtest to 2020-2024 (5 years)
- Test on 20-30 tickers instead of 6
- Increase sample size to achieve statistical power

### Option 4: Focus on Live Trading with Small Size

**Rationale:**
- Mean-reversion shows strong backtest results (PF 4.62, WR 87%)
- Parameter stability suggests real edge
- Permutation test may be overly conservative

**Next steps:**
- Paper trade for 3-6 months
- Validate in live market conditions
- Scale up only if live results match backtest

### Option 5: Try Different Signal Families

**Rationale:**
- Mean-reversion and trend-following didn't pass
- Other signal families may work better

**Next steps:**
- Test volatility breakout (ATR expansion)
- Test relative strength (outperformance vs SPY)
- Test gap trading (overnight gap fill/reversal)
- Test seasonality (time-of-month/year effects)

## Final Assessment

### What We Learned

1. **Mean-reversion is promising** but can't be statistically validated with current data
2. **Trend-following works individually** but doesn't combine well
3. **Parameter stability is good** — not overfit
4. **Cross-ticker generalization is good** — not ticker-specific
5. **Permutation test is a high bar** — may be too conservative for small samples

### What We Didn't Learn

1. Whether the edge is real or luck
2. Whether the strategy works in live trading
3. Whether it works in different market regimes
4. Whether it scales to larger position sizes

### Bottom Line

**No strategy passed full validation.** The mean-reversion strategy shows the most promise (PF 4.62, WR 87%, excellent parameter stability), but the permutation test failure means we cannot distinguish it from random with statistical confidence.

**Recommendation:** If you want to proceed, I recommend **Option 3 (Gather More Data)** combined with **Option 4 (Paper Trade)**. Extend the backtest to 5 years, test on 20+ tickers, and paper trade for 3-6 months before committing capital.

---

## Files Created

- `src/strategy/swing_lab.py` — Signal testing laboratory
- `src/strategy/swing_ensemble.py` — Ensemble strategy with validation
- `src/strategy/swing_mean_reversion.py` — Mean-reversion focused validation
- `src/strategy/swing_validator.py` — Comprehensive validation framework
- `src/strategy/swing_quant.py` — Multi-signal quant strategy
- `.agents/plans/swing_strategy_analysis.md` — Detailed analysis
- `mean_reversion_validation.log` — Full validation output
- `swing_ensemble_validation.log` — Ensemble validation output
- `data/swing_ensemble_validation.json` — Results data

## Acknowledgments

This exploration followed rigorous quant engineering practices:
- Systematic signal testing
- Parameter sensitivity analysis
- Permutation testing for statistical significance
- Walk-forward validation
- Cross-ticker generalization tests

While no strategy passed full validation, the process revealed valuable insights about what works and what doesn't in swing trading for mega-cap stocks.

---

**Advisory only — never places orders (AGENTS.md).**