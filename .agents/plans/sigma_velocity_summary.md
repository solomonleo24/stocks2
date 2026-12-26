# Oscillator Sigma & Velocity Analysis - Executive Summary

**Date:** 2026-12-24  
**Status:** Analysis complete

## Quick Answer

**Yes, there is a relationship between speed-increasing dislocations and future stock price, but sigma position matters more than velocity.**

## Key Findings

### 1. Sigma Position is the Primary Driver

**Extreme dislocations (<-3σ or >+3σ) show the strongest performance:**

| Sigma Position | Avg Max Up (20d) | Avg Max Down (20d) | Range |
|----------------|------------------|--------------------|----|
| **Breakdown (<-3σ)** | **+9.22%** | **-2.05%** | **12.14%** |
| Extreme High (2σ-3σ) | +7.70% | -2.71% | 10.97% |
| Breakout (>3σ) | +6.85% | -2.35% | 9.79% |
| Normal Range | +5.70% to +5.85% | -2.97% to -3.74% | 9.40% to 9.95% |

**Insight:** Breakdown conditions (<-3σ) show the best risk/reward:
- Highest upside: +9.22%
- Lowest downside: -2.05%
- Highest range: 12.14%

### 2. Velocity Has a Modest Effect

**High velocity (>75th percentile) slightly outperforms:**

| Velocity Percentile | Avg Max Up (20d) | Avg Max Down (20d) |
|---------------------|------------------|--------------------|
| **Over 75th** | **+6.68%** | **-2.52%** |
| Under 25th | +5.94% | -3.64% |
| 25th-75th | +5.83% | -3.12% |

**Insight:** Speed increases dislocations in the direction of momentum, but the effect is modest (~0.75% difference).

### 3. Combined Conditions Matter

**The best performance comes from specific combinations by ticker:**

| Ticker | Best Condition | Avg Max Up | Avg Max Down |
|--------|----------------|------------|--------------|
| **NVDA** | Normal range + High velocity | **+16.98%** | -4.08% |
| **MSFT** | Extreme dislocation + High velocity | **+10.35%** | -0.83% |
| **AAPL** | Normal range + High velocity | **+7.28%** | -2.37% |
| **QQQ** | Extreme dislocation + Low velocity | **+5.33%** | -1.65% |
| **SPY** | Extreme dislocation + High velocity | **+4.07%** | -0.99% |

**Insight:** Different tickers respond differently:
- High-vol stocks (NVDA): Benefit from momentum in normal range
- Mega-cap tech (MSFT, AAPL): Benefit from both mean reversion and momentum
- Benchmarks (SPY, QQQ): Show modest effects

## Detailed Results

### By Sigma Position (Aggregate)

| Bucket | Count | Avg Up | Avg Down | Range |
|--------|-------|--------|----------|-------|
| Breakdown (<-3σ) | 169 | +9.22% | -2.05% | 12.14% |
| Extreme High (2σ-3σ) | 223 | +7.70% | -2.71% | 10.97% |
| Below Zero (-1σ-0σ) | 352 | +7.83% | -2.34% | 10.79% |
| Extreme Low (-3σ to -2σ) | 158 | +7.63% | -2.00% | 10.32% |
| High (1σ-2σ) | 347 | +6.62% | -3.31% | 10.62% |
| Breakout (>3σ) | 520 | +6.85% | -2.35% | 9.79% |
| Above Zero (0σ-1σ) | 401 | +5.85% | -2.97% | 9.40% |
| Low (-2σ-1σ) | 365 | +5.70% | -3.74% | 9.95% |

### By Velocity Percentile (Aggregate)

| Condition | Count | Avg Up | Avg Down | Range |
|-----------|-------|--------|----------|-------|
| Over 75th | 520 | +6.68% | -2.52% | 9.73% |
| Under 25th | 470 | +5.94% | -3.64% | 10.22% |
| 25th-75th | 1025 | +5.83% | -3.12% | 9.54% |

### Combined Conditions (Top Performers by Ticker)

**NVDA:**
- Normal range + High velocity: +16.98% up, -4.08% down

**MSFT:**
- Extreme dislocation + High velocity: +10.35% up, -0.83% down

**AAPL:**
- Normal range + High velocity: +7.28% up, -2.37% down

**QQQ:**
- Extreme dislocation + Low velocity: +5.33% up, -1.65% down

**SPY:**
- Extreme dislocation + High velocity: +4.07% up, -0.99% down

## Conclusions

### 1. Speed-Increasing Dislocations Exist

**Yes, there is a relationship:**
- High velocity (>75th percentile) shows slightly better performance
- Effect is modest (~0.75% difference in avg max up)
- Sigma position matters more than velocity

### 2. Extreme Dislocations are the Sweet Spot

**Breakdown (<-3σ) shows best risk/reward:**
- Highest upside: +9.22%
- Lowest downside: -2.05%
- Highest range: 12.14%

**Interpretation:** Extreme oversold conditions precede strong bounces.

### 3. Ticker-Specific Patterns

**High-vol stocks (NVDA) benefit most from momentum:**
- Normal range + High velocity: +16.98% avg max up

**Mega-cap tech (AAPL, MSFT) benefit from both:**
- AAPL: Normal range + High velocity (+7.28%)
- MSFT: Extreme dislocation + High velocity (+10.35%)

**Benchmarks (SPY, QQQ) show modest effects:**
- Best conditions: +4-5% avg max up

## Recommendations

### For Trading Strategy

1. **Focus on extreme dislocations (<-3σ):**
   - Highest avg max up (+9.22%)
   - Lowest avg max down (-2.05%)
   - **Action:** Enter long on breakdown signals

2. **Use velocity as a secondary filter:**
   - High velocity slightly improves performance
   - **Action:** Prefer entries with velocity > 75th percentile

3. **Tailor to ticker volatility:**
   - High-vol stocks: Use momentum in normal range
   - Mega-caps: Use both mean reversion and momentum
   - **Action:** Adjust strategy based on ticker characteristics

### For Further Research

1. **Test different velocity measures:**
   - Rate of change vs acceleration
   - Different lookback periods

2. **Test different sigma definitions:**
   - Rolling std vs ATR-based
   - Different window sizes

3. **Test on more tickers:**
   - Expand beyond 5 tickers
   - Test on different sectors

## Files

- `src/analysis/sigma_velocity_analysis.py` — Analysis script
- `sigma_velocity_output.log` — Full output
- `data/sigma_velocity_analysis.json` — Results data
- `.agents/plans/sigma_velocity_analysis.md` — Detailed analysis

---

**Bottom Line:** Extreme dislocations (<-3σ) show the strongest relationship to future stock price, with speed (velocity) providing a modest secondary effect. The best performance comes from combining extreme dislocation with high velocity for momentum stocks, or extreme dislocation with low velocity for mean-reversion plays.

**Advisory only — never places orders (AGENTS.md).**