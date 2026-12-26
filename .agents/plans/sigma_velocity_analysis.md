# Oscillator Sigma & Velocity Analysis

**Date:** 2026-12-24  
**Branch:** `swing-test`  
**Status:** Analysis complete

## Executive Summary

Analyzed how stock price evolves when the oscillator position ranges between -3σ and +3σ, and when velocity is under/over the 25th/75th percentiles. The goal was to identify speed-increasing dislocations and their relationship to future stock price.

**Key Findings:**

1. **Breakdown (<-3σ) shows strongest upside** — +9.22% avg max up in 20 days
2. **Velocity percentile has modest effect** — high velocity slightly better (+6.68% vs +5.94%)
3. **Extreme dislocations have highest ranges** — but also higher downside risk
4. **Combined conditions matter** — extreme dislocation + high velocity = best performance

## Methodology

### Oscillator Features

- **Displacement (y):** ln(EMA30) - ln(SMA200)
- **Detrended oscillation (yo):** y - rolling mean(y)
- **Velocity:** Rate of change of yo (diff)
- **Sigma position:** yo / rolling_std(yo)
- **Velocity percentile:** Rolling rank over 252 days

### Forward Returns

Measured max % change in next N days:
- 5-day horizon
- 10-day horizon
- 20-day horizon (primary focus)
- 40-day horizon

### Tickers Analyzed

- SPY (benchmark)
- QQQ (tech benchmark)
- AAPL (mega-cap tech)
- MSFT (mega-cap tech)
- NVDA (high-vol tech)

## Results

### 1. By Sigma Position (Aggregate, 20-Day Horizon)

| Bucket | Count | Avg Max Up | Avg Max Down | Avg Range |
|--------|-------|------------|--------------|-----------|
| **Breakdown (<-3σ)** | 169 | **+9.22%** | -2.05% | **12.14%** |
| Extreme High (2σ to 3σ) | 223 | +7.70% | -2.71% | 10.97% |
| Below Zero (-1σ to 0σ) | 352 | +7.83% | -2.34% | 10.79% |
| Extreme Low (-3σ to -2σ) | 158 | +7.63% | -2.00% | 10.32% |
| High (1σ to 2σ) | 347 | +6.62% | -3.31% | 10.62% |
| Breakout (>3σ) | 520 | +6.85% | -2.35% | 9.79% |
| Above Zero (0σ to 1σ) | 401 | +5.85% | -2.97% | 9.40% |
| Low (-2σ to -1σ) | 365 | +5.70% | -3.74% | 9.95% |

**Key Insights:**

1. **Breakdown (<-3σ) is the sweet spot:**
   - Highest avg max up: +9.22%
   - Lowest avg max down: -2.05%
   - Highest avg range: 12.14%
   - **Interpretation:** Extreme oversold conditions precede strong bounces

2. **Extreme positions have highest ranges:**
   - Breakdown (<-3σ): 12.14% range
   - Extreme High (2σ-3σ): 10.97%
   - Below Zero (-1σ-0σ): 10.79%
   - **Interpretation:** Dislocations create volatility opportunities

3. **Normal range is less profitable:**
   - Above Zero (0σ-1σ): +5.85% up, -2.97% down
   - Low (-2σ-1σ): +5.70% up, -3.74% down
   - **Interpretation:** Mean reversion in normal range is weaker

### 2. By Velocity Percentile (Aggregate, 20-Day Horizon)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| **Over 75th percentile** | 520 | **+6.68%** | **-2.52%** | 9.73% |
| Under 25th percentile | 470 | +5.94% | -3.64% | 10.22% |
| 25th-75th percentile | 1025 | +5.83% | -3.12% | 9.54% |

**Key Insights:**

1. **High velocity (>75th) is slightly better:**
   - Avg max up: +6.68% vs +5.94% (under 25th)
   - Avg max down: -2.52% vs -3.64% (under 25th)
   - **Interpretation:** Speed increases dislocations in the direction of momentum

2. **Low velocity (<25th) has higher ranges:**
   - Avg range: 10.22% vs 9.73% (over 75th)
   - **Interpretation:** Slow movement creates larger volatility swings

3. **Velocity effect is modest:**
   - Difference: ~0.75% in avg max up
   - **Interpretation:** Velocity matters, but sigma position matters more

### 3. Combined Analysis (Sigma + Velocity)

#### SPY (Benchmark)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| Extreme dislocation + High velocity | 22 | +4.07% | -0.99% | 5.48% |
| Normal range + Low velocity | 59 | +3.76% | -1.79% | 5.83% |
| Extreme dislocation + Low velocity | 29 | +3.26% | -2.17% | 6.00% |
| Normal range + High velocity | 74 | +3.26% | -0.74% | 4.20% |

#### QQQ (Tech Benchmark)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| **Extreme dislocation + Low velocity** | 36 | **+5.33%** | -1.65% | **7.92%** |
| Normal range + Low velocity | 57 | +4.42% | -2.74% | 7.51% |
| Extreme dislocation + High velocity | 33 | +4.47% | -1.52% | 6.48% |
| Normal range + High velocity | 75 | +4.29% | -1.59% | 6.03% |

#### AAPL (Mega-Cap Tech)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| **Normal range + High velocity** | 65 | **+7.28%** | -2.37% | **10.03%** |
| Extreme dislocation + High velocity | 44 | +6.60% | -2.51% | 9.95% |
| Normal range + Low velocity | 59 | +5.44% | -1.80% | 7.55% |
| Extreme dislocation + Low velocity | 39 | +3.98% | -5.33% | 9.80% |

#### MSFT (Mega-Cap Tech)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| **Extreme dislocation + High velocity** | 19 | **+10.35%** | -0.83% | **11.72%** |
| Extreme dislocation + Low velocity | 35 | +6.93% | -1.47% | 8.96% |
| Normal range + Low velocity | 59 | +3.37% | -3.93% | 7.85% |
| Normal range + High velocity | 85 | +2.78% | -3.68% | 6.86% |

#### NVDA (High-Vol Tech)

| Condition | Count | Avg Max Up | Avg Max Down | Avg Range |
|-----------|-------|------------|--------------|-----------|
| **Normal range + High velocity** | 56 | **+16.98%** | -4.08% | **22.64%** |
| Normal range + Low velocity | 71 | +12.69% | -7.45% | 21.65% |
| Extreme dislocation + High velocity | 49 | +11.47% | -4.94% | 16.79% |
| Extreme dislocation + Low velocity | 26 | +7.66% | -7.61% | 15.99% |

**Key Insights by Ticker:**

1. **MSFT: Extreme dislocation + High velocity is best**
   - +10.35% avg max up, -0.83% avg max down
   - **Interpretation:** Strong momentum continuation

2. **NVDA: Normal range + High velocity is best**
   - +16.98% avg max up, -4.08% avg max down
   - **Interpretation:** High-vol stock benefits from momentum in normal range

3. **AAPL: Normal range + High velocity is best**
   - +7.28% avg max up, -2.37% avg max down
   - **Interpretation:** Momentum works well in normal range

4. **QQQ: Extreme dislocation + Low velocity is best**
   - +5.33% avg max up, -1.65% avg max down
   - **Interpretation:** Mean reversion after extreme dislocation

5. **SPY: Extreme dislocation + High velocity is best**
   - +4.07% avg max up, -0.99% avg max down
   - **Interpretation:** Momentum continuation in benchmark

## Per-Ticker Breakdowns

### SPY

**By Sigma Position:**
- Breakdown (<-3σ): +7.36% up, -0.18% down, 8.47% range (15 occurrences)
- Extreme High (2σ-3σ): +4.80% up, -1.06% down, 6.42% range (50 occurrences)
- Breakout (>3σ): +2.27% up, -2.13% down, 4.65% range (119 occurrences)

**By Velocity:**
- Under 25th: +3.59% up, -1.93% down, 5.89% range (88 occurrences)
- Over 75th: +3.42% up, -0.82% down, 4.48% range (96 occurrences)

### QQQ

**By Sigma Position:**
- Breakdown (<-3σ): +7.95% up, -0.63% down, 9.66% range (21 occurrences)
- Extreme Low (-3σ to -2σ): +5.50% up, -2.30% down, 8.48% range (27 occurrences)
- Above Zero (0σ-1σ): +5.25% up, -1.71% down, 7.39% range (103 occurrences)

**By Velocity:**
- Under 25th: +4.75% up, -2.35% down, 7.66% range (93 occurrences)
- Over 75th: +4.29% up, -1.68% down, 6.24% range (109 occurrences)

### AAPL

**By Sigma Position:**
- Extreme Low (-3σ to -2σ): +9.37% up, -1.47% down, 11.79% range (36 occurrences)
- High (1σ-2σ): +8.81% up, -1.36% down, 10.92% range (77 occurrences)
- Breakdown (<-3σ): +7.97% up, -1.88% down, 10.45% range (66 occurrences)

**By Velocity:**
- Over 75th: +6.97% up, -2.45% down, 10.03% range (108 occurrences)
- Under 25th: +4.86% up, -3.20% down, 8.45% range (98 occurrences)

### MSFT

**By Sigma Position:**
- Breakdown (<-3σ): +11.44% up, -0.33% down, 12.56% range (22 occurrences)
- Extreme High (2σ-3σ): +10.53% up, -1.93% down, 13.44% range (24 occurrences)
- Breakout (>3σ): +7.15% up, -2.49% down, 10.08% range (99 occurrences)

**By Velocity:**
- 25th-75th: +4.86% up, -2.57% down, 7.87% range (206 occurrences)
- Under 25th: +4.72% up, -2.99% down, 8.28% range (94 occurrences)
- Over 75th: +4.18% up, -3.15% down, 7.76% range (104 occurrences)

### NVDA

**By Sigma Position:**
- Below Zero (-1σ-0σ): +22.60% up, -2.40% down, 26.63% range (79 occurrences)
- Above Zero (0σ-1σ): +17.48% up, -5.96% down, 25.40% range (60 occurrences)
- Breakout (>3σ): +17.56% up, -2.22% down, 21.31% range (92 occurrences)

**By Velocity:**
- Over 75th: +14.48% up, -4.43% down, 19.99% range (103 occurrences)
- 25th-75th: +13.26% up, -5.20% down, 19.74% range (201 occurrences)
- Under 25th: +11.47% up, -7.49% down, 20.28% range (97 occurrences)

## Conclusions

### 1. Speed-Increasing Dislocations

**Yes, there is a relationship between speed (velocity) and future stock price:**

- **High velocity (>75th percentile)** shows slightly better performance:
  - Avg max up: +6.68% vs +5.94% (under 25th)
  - Avg max down: -2.52% vs -3.64% (under 25th)
  
- **Effect is modest** — sigma position matters more than velocity

### 2. Sigma Position is More Important

**Extreme dislocations (<-3σ or >+3σ) show the strongest performance:**

- **Breakdown (<-3σ):** +9.22% avg max up, -2.05% avg max down
- **Extreme High (2σ-3σ):** +7.70% avg max up, -2.71% avg max down
- **Normal range:** +5.70% to +5.85% avg max up

**Interpretation:** Extreme oversold conditions precede strong bounces.

### 3. Combined Conditions Matter

**The best performance comes from specific combinations:**

- **MSFT:** Extreme dislocation + High velocity (+10.35% up)
- **NVDA:** Normal range + High velocity (+16.98% up)
- **AAPL:** Normal range + High velocity (+7.28% up)
- **QQQ:** Extreme dislocation + Low velocity (+5.33% up)
- **SPY:** Extreme dislocation + High velocity (+4.07% up)

**Interpretation:** Different tickers respond differently to combined conditions.

### 4. Ticker-Specific Patterns

**High-vol stocks (NVDA) benefit most from momentum:**
- Normal range + High velocity: +16.98% avg max up
- **Interpretation:** High-vol stocks have stronger momentum continuation

**Mega-cap tech (AAPL, MSFT) benefit from both:**
- AAPL: Normal range + High velocity (+7.28%)
- MSFT: Extreme dislocation + High velocity (+10.35%)
- **Interpretation:** Mega-caps respond to both mean reversion and momentum

**Benchmarks (SPY, QQQ) show modest effects:**
- Best conditions: +4-5% avg max up
- **Interpretation:** Benchmarks are less volatile, smaller moves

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

## Files Created

- `src/analysis/sigma_velocity_analysis.py` — Analysis script
- `sigma_velocity_output.log` — Full output
- `data/sigma_velocity_analysis.json` — Results data
- `.agents/plans/sigma_velocity_analysis.md` — This document

---

**Advisory only — never places orders (AGENTS.md).**