# Strategy v2 + Total-Capital Backtest Plan

## Problem Statement

The regression bands strategy only fires during crashes and holds for years
(AAPL: 1 trade in 19 years). We revise the model — log-price regression with a
trend gate — and upgrade the backtester from a 1-share toy model to a
total-capital model where entries deploy a fraction of available equity and
exits close the whole position.

## Decisions (agreed with design owner)

| # | Topic | Decision |
|---|-------|----------|
| 1 | Regression space | **Log prices.** Fit OLS on `log(close)`; σ is std of log residuals (ddof=1). Band levels converted back to price space via `exp()`. |
| 2 | Trend gate | **Slope < 0 → no entry AND force full exit.** Log-space slope is the daily growth rate; a negative 10y slope means structural decline (falling knife), not dislocation. Gate applies at signal time: slope < 0 emits SELL (engine no-ops when flat). |
| 3 | Stop loss | **Deferred.** Strategy targets mega/large caps with strong balance sheets and upward drift; −3σ stop revisit later. |
| 4 | Items 4–6 (EWMA σ, multi-window vote, sweep harness) | **Deferred** per design owner. |
| 5 | Sizing model | **Total capital.** Entry deploys `position_fraction` of current equity (default 1.0, clamped to 0.9999 for backtesting.py's assertion); fractional shares allowed. Exit closes the entire position. Still **one position at a time** (no add-ons — that arrives with partial sells in phase 2). |
| 6 | Strategy versioning | **New class `LogRegressionBandsStrategy`**; current `RegressionBandsStrategy` stays untouched as the A/B control. |
| 7 | Exit band | **Keep `sell_above_sigma=1.5`** (consistent with upward-drift philosophy — ride the drift to the far band). Mean-based / partial exits are phase 2. |

## Unit Operations

### New: `src/signals/log_regression_bands.py`

| Block | Input | Output | Transform |
|-------|-------|--------|-----------|
| `LogRegressionBandsStrategy.fit()` | `Technical` (raw closes) | fitted state on instance | Window closes → `y = log(close)`; OLS slope/intercept; σ = sample std of log residuals; band levels in **price space**: `exp(line ± kσ)` |
| `LogRegressionBandsStrategy.predict()` | current price | `Action` | Priority: (1) slope < 0 → SELL (trend gate); (2) price ≤ line − buy·σ → BUY; (3) price ≥ line + sell·σ → SELL; (4) else HOLD |
| `bands_snapshot()` | — | dict | line, sigma (log-space), lower/upper bands in price space |

Constructor kwargs mirror v1 (`window_years`, `buy_below_sigma`, `sell_above_sigma`)
plus `trend_gate: bool = True` so A/B runs can disable the gate.
`strategy_id = "log_regression_bands"`.

### Modified: `src/backtest/strategy.py` (execution)

| Block | Input | Output | Transform |
|-------|-------|--------|-----------|
| `WalkForwardSignalStrategy._execute()` | `Action`, `position_fraction` | orders | BUY (flat) → `buy(size=fraction)`; BUY (long) → no-op; SELL → `position.close()` (full); pending-order guards unchanged |
| new `position_fraction` param | float, default 1.0 | — | clamped to (0, 0.9999] |

### Modified: `src/backtest/engine.py`

| Block | Input | Output | Transform |
|-------|-------|--------|-----------|
| `run_backtest()` | strategy, df, `cash=10_000` default, `position_fraction=1.0` | `BacktestResult` | passes fraction through to strategy wrapper; cash default replaces "2× max close" |

### Modified: notebook backtest section

- `STRATEGY = LogRegressionBandsStrategy(window_years=10.0, buy_below_sigma=2.0, sell_above_sigma=1.5)`
- `BACKTEST_CASH = 10_000` config knob; `backtest_ticker()` passes cash + fraction
- Equity plot: strategy vs buy-&-hold with identical starting cash

## Flowchart

```
┌──────────────────────────────┐
│ TechnicalStorage (SQLite)     │
│ daily OHLCV, start 2007       │
└──────────────┬───────────────┘
               │ TechnicalRaw
               ▼
┌──────────────────────────────┐
│ WalkForwardSignalStrategy     │  (engine loop, refit per bar
│  refit on data ≤ t−1          │   on data through t−1)
│         │                     │
│         ▼                     │
│ ┌───────────────────────────┐ │
│ │ LogRegressionBandsStrategy │ │
│ │  fit:  OLS on log(close)   │ │
│ │        σ = std(log resid)  │ │
│ │        bands = exp(line±kσ)│ │
│ │  predict(price):           │ │
│ │   slope<0 ─────────► SELL  │ │ ← trend gate (no entry + exit)
│ │   ≤ line−buyσ ─────► BUY   │ │
│ │   ≥ line+sellσ ────► SELL  │ │
│ │   else ────────────► HOLD  │ │
│ └─────────────┬─────────────┘ │
│               │ Action (1/0/−1)
│               ▼               │
│ execution (total capital):    │
│  BUY flat → deploy fraction   │
│             of equity (1.0)   │
│  BUY long → no-op (1 position)│
│  SELL     → close all         │
│  fills: next open, $0 costs   │
└──────┬───────────────────────┘
       │ trades + equity curve
       ▼
┌──────────────────────────────┐
│ BacktestResult (in memory)    │
│ + notebook summary/plots      │
└──────────────────────────────┘
```

## Tests

`tests/test_signals/test_log_regression_bands.py` (new):

1. **Log-space math**: hand-computed OLS on log closes matches fitted
   slope/intercept/σ; price-space bands equal `exp(log_line ± kσ)`.
2. **Trend gate — no entry**: synthetic persistent downtrend with price far
   below band → SELL (never BUY) despite cheapness.
3. **Trend gate — exit**: price in position, then slope flips negative → SELL.
4. **Gate disabled**: `trend_gate=False` → band logic only (v1-like behavior).
5. **Band thresholds**: prices at/just below/above thresholds map to
   BUY/HOLD/SELL correctly.

`tests/test_backtest/test_engine.py` (updated):

6. **Fractional sizing**: trade value ≈ `position_fraction` × equity at entry;
   size is fractional (not integer shares).
7. **One position at a time**: repeated BUYs still produce a single open
   position (cap moves from 1 share → 1 position).
8. **Full exit**: SELL closes the entire position (position flat after fill).
9. Existing no-lookahead / warmup / fill-price tests unchanged (strategy-
   agnostic; keep passing with a spy).

## Amendment (post-implementation)

- backtesting.py **floors relative order sizes to whole units**
  (`units = equity * fraction // price`), so entries are not truly
  fractional; docs/tests reflect floor behavior.
- Notebook equity benchmark updated for the total-capital model:
  buy-&-hold = `cash0 * close / first_open` (was a 1-share formula).

## Out of scope (deferred)

- Stop losses (−3σ), time stops, partial sells / add-ons, EWMA-scaled σ,
  multi-window ensemble, parameter sweep harness.