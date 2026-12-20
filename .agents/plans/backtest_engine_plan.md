# Backtest Engine Plan — Paper Trading Simulator for Signal Strategies

## Problem Statement

We have signal strategies (`BaseStrategy` subclasses emitting `Action` = +1 / 0 / −1)
but no way to turn them into paper-trading performance. We need a backtester that
walks forward over daily OHLCV bars, refits the strategy daily without lookahead,
and executes long-only, one-share-at-a-time trades driven directly by the signal
value (position += action, clamped at zero).

## Decisions (agreed)

| # | Question | Decision |
|---|----------|----------|
| 1 | Shorting | **No.** Position clamped ≥ 0. SELL with 0 shares held = no-op. |
| 2 | Refit cadence | **Every bar.** Data is daily bars (1 bar/trading day), so refit once per trading day. |
| 3 | Costs | **$0 commission, 0 slippage** ($0-commission brokerage). |
| 4 | Persistence | **In memory only** (`BacktestResult` object). No SQLite/parquet writes. |
| 5 | Scope | **Single ticker** per run. Module boundaries leave portfolio mode open. |
| 6 | Execution model | Signal = Δshares, **position capped at 1 share (long-only, no accumulation)**. BUY when flat → +1 share; BUY while holding 1 → no-op. SELL when holding 1 → −1 share; SELL when flat → no-op. HOLD does nothing. |
| 8 | Fill semantics | Signal computed from **previous day's close**, executed at **next day's open** (backtesting.py default bar ordering). |
| 7 | Package | **`backtesting` (backtesting.py)** — event-driven loop, fixed-share orders, built-in metrics. New dependency: `backtesting>=0.3.3` in `pyproject.toml`. |

## Unit Operations

| Block | Module | Input | Output | Transform |
|-------|--------|-------|--------|-----------|
| DataProvider | `src/backtest/data.py` | ticker: `str` | `TechnicalRaw`, pandas OHLCV DataFrame | Loads from `TechnicalStorage.query_range()`; validates non-empty; builds the DataFrame backtesting.py requires (`open/high/low/close`, DatetimeIndex). |
| WalkForwardStrategy | `src/backtest/strategy.py` | wrapped `BaseStrategy`, bar index `t` | `Action` for bar `t` | At each bar: refit inner strategy on data **through t−1** (no lookahead), predict on `close[t]`. Skips warmup (< MIN_OBSERVATIONS) by emitting HOLD. Guards fit errors (ValueError) → HOLD. |
| ExecutionEngine | `src/backtest/engine.py` | `WalkForwardStrategy`, OHLCV DataFrame | backtesting.py `Backtesting` result | Strategy.next(): BUY → `enter_order(size=1)` if flat else no-op (cap 1); SELL → `close_position(size=1)` if long else no-op; HOLD → nothing. `cashflow_init` sized so first fill is affordable. Commission 0, slippage 0, long-only (`broadcast_order` default). |
| Report | `src/backtest/report.py` | backtesting result + trade log | `BacktestResult` (pydantic/dataclass, in memory) | Wraps equity curve (DataFrame), trade log, stats (total return, Sharpe, max drawdown, # trades, win rate), buy-&-hold benchmark comparison. Human-readable `summary()` string. |
| CLI | `src/backtest/__main__.py` | ticker + strategy kwargs | printed `BacktestResult.summary()` | `python -m src.backtest AAPL` — thin wrapper: DataProvider → run_backtest → print summary. |

### Execution rules table (source of truth)

| Position state | Signal | Action taken | Resulting shares |
|----------------|--------|--------------|------------------|
| 0 | BUY  | `enter_order(size=1)` | 1 |
| 1 | BUY  | **no-op** (capped at 1 share) | 1 |
| 1 | SELL | `close_position(size=1)` | 0 |
| 0 | SELL | **no-op** (no shorting) | 0 |
| any | HOLD | nothing | unchanged |

### No-lookahead contract

- Signal at bar `t` uses the **previous day's close** (bands fitted on data
  **through t−1 only**, predicted against `close[t]` as the reference price).
- Fill price: **next day's open** — backtesting.py's default bar ordering
  (signal on bar `t`, order filled at `open[t+1]`). Confirmed by design owner.

## Flowchart

```
┌──────────────────────────────┐
│ TechnicalStorage (SQLite)     │
│ data/stocks.db — OHLCV rows   │
└──────────────┬───────────────┘
               │ list[dict] rows
               ▼
┌──────────────────────────────┐
│ DataProvider                  │  src/backtest/data.py
│ (loads + validates + frames)  │
└──────┬──────────────────┬────┘
       │ TechnicalRaw     │ OHLCV DataFrame
       │ (for fit logic)  │ (open/high/low/close, DatetimeIndex)
       ▼                  │
┌─────────────────────────┴────┐
│ backtesting.py Engine        │  src/backtest/engine.py
│ ┌──────────────────────────┐ │
│ │ WalkForwardStrategy      │ │  src/backtest/strategy.py
│ │ next() per bar t:        │ │
│ │  inner.fit(raw[:t])      │ │ ← data THROUGH t−1 (no lookahead)
│ │  action = inner.predict( │ │
│ │      close[t])           │ │
│ └────────────┬─────────────┘ │
│              │ Action (1/0/−1)
│              ▼               │
│ execution (long-only, cap 1):│
│  BUY flat → +1 share         │
│  SELL long → −1 share        │
│  (opposite at limit = no-op) │
│  $0 comm, 0 slip             │
└──────┬───────────────────────┘
       │ trades + equity curve
       ▼
┌──────────────────────────────┐
│ Report                       │  src/backtest/report.py
│ BacktestResult (in memory):  │
│  equity curve, trade log,    │
│  return/Sharpe/maxDD,        │
│  vs buy-&-hold benchmark     │
└──────┬───────────────────────┘
       │ summary() str
       ▼
┌──────────────────────────────┐
│ CLI output                   │  src/backtest/__main__.py
│ python -m src.backtest AAPL  │
└──────────────────────────────┘
```

## Tests

`tests/test_backtest.py`:

1. **No-lookahead**: spy on inner strategy — `fit()` is never called with data
   including the bar being predicted.
2. **Position clamping**: SELL sequence from flat position produces zero trades.
3. **Cap at 1 share**: repeated BUYs never exceed 1 share held; P&L matches
   hand-computed values (one round trip per BUY/SELL pair).
4. **Synthetic data**: constant-price series → zero P&L, zero trades; upward
   trend + BUY signals → positive P&L.
5. **Fill price**: trade entry price equals the bar **after** the signal bar's open.
6. **Warmup**: fewer than MIN_OBSERVATIONS bars → all HOLD, no trades.

## Amendment (post-implementation)

- **CLI removed.** `src/backtest/__main__.py` was deleted at the design owner's
  request; backtests are now run interactively from
  `src/signals/notebooks/regression_bands.ipynb` ("Paper-trading backtest"
  section) so parameters can be iterated without CLI reruns.
- **Data window.** `load_raw()` / `TechnicalRaw.from_storage()` accept a
  `start_date`; the notebook defaults to `2007-01-01`.
- **Future execution modes.** Add-to-position / partial-sell sizing will live in
  `src/backtest/strategy.py::_execute` (plus a sizing layer if needed); signal
  generation stays untouched.

## Out of scope (deferred)

- Multi-ticker / portfolio runs.
- Persisting results to SQLite.
- Fractional shares, stop-losses, position sizing beyond ±1 share.
- Combining multiple strategies' signals (averaging/thresholding) — the `Action`
  IntEnum already supports it later.