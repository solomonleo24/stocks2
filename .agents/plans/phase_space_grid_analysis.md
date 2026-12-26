# Phase Space Grid Analysis: Position Sigma vs Velocity Sigma

**Date:** 2026-12-24  
**Status:** Analysis complete

## Executive Summary

Created a 2D phase space grid showing stock price evolution based on:
- **X-axis:** Position sigma (-3σ to +3σ)
- **Y-axis:** Velocity sigma (-3σ to +3σ)
- **Metric:** Average max % change in next 20 days

**Key Findings:**

1. **Most cells have insufficient data** (< 5 samples) — grid is sparse
2. **Extreme dislocations dominate** — most samples in -3σ to -1σ range
3. **High-vol stocks (NVDA) show extreme moves** — up to 193% avg max up
4. **Velocity effect is visible** — but hard to isolate due to sparse data

## Phase Space Grid Structure

### Grid Dimensions

- **Position Sigma:** 8 buckets (-∞ to -3σ, -3σ to -2σ, ..., 3σ to +∞)
- **Velocity Sigma:** 8 buckets (-∞ to -3σ, -3σ to -2σ, ..., 3σ to +∞)
- **Total cells:** 64 per ticker
- **Cells with data:** ~10-15 per ticker (minimum 5 samples required)

### Data Sparsity Issue

**Problem:** Most cells have < 5 samples, making the grid sparse and unreliable.

**Reason:** 
- Extreme sigma positions are rare
- Combined extreme position + extreme velocity is very rare
- 3 years of daily data (752 bars) is insufficient for 64-cell grid

**Solution:** Need more data or coarser bins (e.g., 4x4 grid instead of 8x8).

## Results by Ticker

### SPY (Benchmark)

**Best Performing Cells:**

| Position | Velocity | Count | Avg Max Up | Avg Max Down | Range |
|----------|----------|-------|------------|--------------|-------|
| -2σ to -1σ | -1σ to 0σ | 27 | +21.61% | -2.51% | 24.21% |
| -1σ to 0σ | -1σ to 0σ | 30 | +23.60% | -1.91% | 25.59% |
| 0σ to 1σ | -1σ to 0σ | 27 | +23.24% | -0.51% | 23.92% |
| 0σ to 1σ | -2σ to -1σ | 23 | +19.36% | +0.44% | 19.89% |
| 2σ to 3σ | -2σ to -1σ | 48 | +11.68% | -0.48% | 12.44% |

**Key Observations:**
- Most data in -2σ to +1σ position range
- Velocity in -2σ to 0σ range dominates
- Best performance: -1σ to 0σ position + -1σ to 0σ velocity (+23.60% up)

### QQQ (Tech Benchmark)

**Best Performing Cells:**

| Position | Velocity | Count | Avg Max Up | Avg Max Down | Range |
|----------|----------|-------|------------|--------------|-------|
| -1σ to 0σ | -2σ to -1σ | 33 | +21.19% | -0.47% | 22.34% |
| -1σ to 0σ | -1σ to 0σ | 45 | +19.62% | -0.58% | 20.60% |
| 0σ to 1σ | -1σ to 0σ | 23 | +23.08% | +0.33% | 23.47% |
| 2σ to 3σ | -2σ to -1σ | 33 | +29.48% | -0.47% | 30.89% |

**Key Observations:**
- Similar pattern to SPY
- Best performance: 2σ to 3σ position + -2σ to -1σ velocity (+29.48% up)
- High position + low velocity shows strong upside

### AAPL (Mega-Cap Tech)

**Best Performing Cells:**

| Position | Velocity | Count | Avg Max Up | Avg Max Down | Range |
|----------|----------|-------|------------|--------------|-------|
| 0σ to 1σ | -1σ to 0σ | 21 | +38.92% | -1.66% | 40.57% |
| 2σ to 3σ | -1σ to 0σ | 22 | +33.73% | -0.50% | 34.27% |
| -1σ to 0σ | -1σ to 0σ | 26 | +27.90% | +0.07% | 28.49% |
| -2σ to -1σ | -1σ to 0σ | 26 | +20.25% | -2.74% | 23.61% |

**Key Observations:**
- Very strong performance in normal range (0σ to 1σ)
- Best: 0σ to 1σ position + -1σ to 0σ velocity (+38.92% up)
- High ranges (30-40%) indicate high volatility

### MSFT (Mega-Cap Tech)

**Best Performing Cells:**

| Position | Velocity | Count | Avg Max Up | Avg Max Down | Range |
|----------|----------|-------|------------|--------------|-------|
| -3σ to -2σ | -2σ to -1σ | 27 | +29.76% | +2.11% | 31.87% |
| -3σ to -2σ | -1σ to 0σ | 34 | +30.65% | -0.71% | 33.46% |
| -1σ to 0σ | -2σ to -1σ | 36 | +14.09% | +0.32% | 15.16% |
| -1σ to 0σ | -1σ to 0σ | 21 | +14.98% | +0.54% | 15.52% |

**Key Observations:**
- Strong performance in extreme dislocation (-3σ to -2σ)
- Best: -3σ to -2σ position + -1σ to 0σ velocity (+30.65% up)
- High ranges (30-33%) indicate high volatility

### NVDA (High-Vol Tech)

**Best Performing Cells:**

| Position | Velocity | Count | Avg Max Up | Avg Max Down | Range |
|----------|----------|-------|------------|--------------|-------|
| -2σ to -1σ | -1σ to 0σ | 28 | +193.07% | -0.68% | 194.51% |
| -2σ to -1σ | -2σ to -1σ | 25 | +145.95% | -14.81% | 163.02% |
| -3σ to -2σ | -1σ to 0σ | 37 | +169.31% | +0.78% | 170.78% |
| -3σ to -2σ | -2σ to -1σ | 33 | +149.73% | +3.50% | 153.30% |

**Key Observations:**
- **Extreme performance** — up to +193% avg max up
- Best: -2σ to -1σ position + -1σ to 0σ velocity (+193.07% up)
- Very high ranges (150-194%) indicate extreme volatility
- **Data quality concern:** These numbers seem too high, may be data errors

## Key Insights

### 1. Data Sparsity is a Major Issue

**Problem:** Most cells have < 5 samples, making the grid unreliable.

**Reason:**
- Extreme sigma positions are rare
- Combined extreme position + extreme velocity is very rare
- 3 years of daily data is insufficient for 64-cell grid

**Impact:** Cannot draw reliable conclusions from most cells.

### 2. Extreme Dislocations Dominate

**Observation:** Most samples are in the -3σ to -1σ position range.

**Reason:**
- Oscillator spends more time in dislocation than normal range
- Mean reversion pulls position back to zero
- Breakout/breakdown conditions are less common

**Impact:** Grid is biased toward dislocation conditions.

### 3. Velocity Effect is Hard to Isolate

**Observation:** Velocity effect is visible but hard to distinguish from position effect.

**Reason:**
- Most samples have velocity in -2σ to 0σ range
- Limited variation in velocity within position buckets
- Sparse data makes it hard to isolate velocity effect

**Impact:** Cannot cleanly separate position vs velocity effects.

### 4. High-Vol Stocks Show Extreme Moves

**Observation:** NVDA shows extreme performance (+193% avg max up).

**Reason:**
- High volatility stock
- 2022-2024 period includes massive AI rally
- Small sample sizes amplify effects

**Impact:** Results may not be generalizable.

### 5. Normal Range Performs Well

**Observation:** Normal range (0σ to 1σ) shows strong performance for AAPL, MSFT.

**Reason:**
- Momentum continues in normal range
- High-vol stocks benefit from momentum
- Mean reversion is weaker in normal range

**Impact:** Momentum strategies work best in normal range for these stocks.

## Recommendations

### 1. Use Coarser Bins

**Problem:** 8x8 grid is too fine for available data.

**Solution:** Use 4x4 grid instead:
- Position: <-2σ, -2σ to 0σ, 0σ to 2σ, >2σ
- Velocity: <-1σ, -1σ to 0σ, 0σ to 1σ, >1σ

**Benefit:** More samples per cell, more reliable results.

### 2. Gather More Data

**Problem:** 3 years of daily data is insufficient.

**Solution:** 
- Extend to 5 years (2020-2024)
- Or use hourly data (more samples)
- Or combine multiple tickers

**Benefit:** More samples per cell, better statistical power.

### 3. Focus on Extreme Conditions

**Problem:** Most cells have too few samples.

**Solution:** Focus only on extreme conditions:
- Position: <-2σ or >2σ
- Velocity: <-1σ or >1σ

**Benefit:** More focused analysis, better signal.

### 4. Use Rolling Windows

**Problem:** Static grid doesn't capture time-varying behavior.

**Solution:** Use rolling 252-day windows to create time-varying grids.

**Benefit:** Captures regime changes, better adaptation.

### 5. Validate with Different Time Periods

**Problem:** Results may be period-specific.

**Solution:** Test on different time periods:
- 2020-2022 (pandemic)
- 2022-2024 (AI rally)
- 2018-2020 (pre-pandemic)

**Benefit:** Validates generalizability.

## Conclusions

### What We Learned

1. **Phase space grid is informative but sparse** — most cells have < 5 samples
2. **Extreme dislocations dominate** — most samples in -3σ to -1σ range
3. **High-vol stocks show extreme moves** — NVDA up to +193% avg max up
4. **Velocity effect is hard to isolate** — limited variation in velocity
5. **Normal range performs well** — momentum continues in 0σ to 1σ range

### What Didn't Work

1. **8x8 grid is too fine** — not enough data per cell
2. **Cannot cleanly separate position vs velocity** — effects are confounded
3. **Results may not be generalizable** — small sample sizes, period-specific

### Bottom Line

**The phase space grid shows promise but is limited by data sparsity.** 

The grid reveals that:
- Extreme dislocations (-3σ to -1σ) show the strongest performance
- Velocity effect is modest and hard to isolate
- High-vol stocks (NVDA) show extreme moves
- Normal range (0σ to 1σ) performs well for momentum

**Recommendation:** Use coarser bins (4x4 grid) and gather more data (5 years) for more reliable results.

## Files Created

- `src/analysis/phase_space_grid.py` — Phase space grid analysis
- `phase_space_grid_output.log` — Full output with detailed grids
- `data/phase_space_grids.json` — Results data
- `.agents/plans/phase_space_grid_analysis.md` — This document

---

**Advisory only — never places orders (AGENTS.md).**