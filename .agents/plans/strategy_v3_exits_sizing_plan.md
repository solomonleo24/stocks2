# Strategy v3 Plan — EMA Gate, Partial Take-Profit Ladder, Vol-Target Sizing

## Problem Statement

Strategy v2 (log bands + trend gate + full-capital execution) works but holds
positions for years and deploys full size into high-volatility crises. This
batch adds three structurally-motivated upgrades — an EMA-10 stabilization
gate on entries, a partial take-profit ladder (sell half at +1.5σ, rest at
+2σ), and volatility-targeted position sizing — while keeping the total knob
count small to avoid overfitting. **Time stops were proposed and explicitly
dropped by the design owner.**

## Decisions (agreed)

| # | Topic | Decision |
|---|-------|----------|
| 1 | Entry stabilization | **EMA-10 reclaim gate.** BUY additionally requires `close > EMA10`, where EMA10 is computed from closes **through t−1 only** (no lookahead). Rationale: buy dislocations only after the acute crash has paused. Kwarg `require_ema_reclaim: bool = True`, `ema_span: int = 10` (fixed, not swept). |
| 2 | Take profit | **Partial ladder, band-based (Option A).** Price ≥ line + 1.5σ → sell **half** the units; price ≥ line + 2.0σ → sell **the rest**. Zero new knobs — both levels already exist (`sell_above_sigma`, and v1's plot-only +2σ band). Activates the dead +2σ band. Since entries occur near −2σ, the +1.5σ trigger ≈ +50%+ above entry at typical σ, matching the design owner's example. |
| 3 | Remainder behavior | Post-TP remainder exits via: +2σ completion, trend gate (slope < 0), or **rides indefinitely** (no time stop). |
| 4 | Time stop | **Dropped entirely** per design owner. |
| 5 | Position sizing | **Vol-target sizing.** Entry fraction = `min(position_fraction, target_vol / realized_vol)`, `realized_vol` = annualized std of daily returns computed on closes **through t−1**. Default `target_vol=None` → current full-capital behavior (backward compatible). One new knob; structurally shrinks crisis entries without stops. |
| 6 | Risk-free rate | **`risk_free_rate` passthrough** (default 0) so reported Sharpe is excess-return Sharpe. If backtesting.py's API doesn't expose it at `run()`, compute an adjusted Sharpe in `BacktestResult` instead (verify during implementation). |
| 7 | Knob budget | ≤ 2 new active knobs (`target_vol`, and nothing else — EMA span fixed at 10, ladder levels reuse existing σ params). Sweeping holding-period-like or per-ticker params is prohibited by this plan. |

## Architecture: where each piece lives

- **Strategy (`LogRegressionBandsStrategy`)** — gains only the EMA-10 reclaim
  gate. `predict()` otherwise unchanged (still emits SELL at the +1.5σ upper
  band and from the trend gate). Strategy stays a pure signal generator.
- **Engine (`WalkForwardSignalStrategy` + `run_backtest`)** — gains position
  management: the TP ladder and vol-target sizing. Rationale: these are
  execution/sizing concerns (per `base.py` philosophy), and the ladder needs
  position state (which half was already taken) that strategies don't hold.

### TP ladder interpretation (engine-side, no strategy interface change)

The strategy's SELL signal is ambiguous (trend gate vs upper band). The engine
disambiguates using the strategy's `bands_snapshot()` (empty dict → ladder
inactive, v2 behavior):

| Condition on SELL signal | Engine action |
|---|---|
| Ladder inactive (no bands / ladder params None) | close all (v2 behavior) |
| price < line + 1.5σ (trend gate) | close all |
| price ≥ line + 1.5σ, TP not yet taken | **close half** (`position.close(portion=0.5)`), mark TP taken |
| price ≥ line + 2.0σ, TP taken | close rest |
| price ∈ [1.5σ, 2.0σ), TP taken | hold remainder (wait for +2σ or trend gate) |

TP-taken flag resets when the position goes flat. Partial closes split trades
in backtesting.py's log (FIFO ordering falls out naturally).

### Vol-target sizing (engine-side)

`_entry_size()` composes: `fraction = min(position_fraction, target_vol /
realized_vol)` when `target_vol` is set; realized vol from `self.data.Close[:n-1]`
(annualized, √252), floored to avoid divide-by-zero (if realized_vol <
target_vol → full `position_fraction`).

## Unit Operations

| Block | Input | Output | Transform |
|-------|-------|--------|-----------|
| `LogRegressionBandsStrategy.fit/predict` | Technical (closes ≤ t−1), price | Action | + EMA10 from window closes; BUY requires price > EMA10 when `require_ema_reclaim` |
| `WalkForwardSignalStrategy._signal` | bars ≤ t−1 | realized_vol | annualized std of log returns |
| `WalkForwardSignalStrategy._entry_size` | position_fraction, target_vol, realized_vol | order size | min-composition above |
| `WalkForwardSignalStrategy._execute` | Action, bands snapshot, TP state | orders | ladder table above |
| `run_backtest` | + `target_vol=None`, `tp_half_sigma=None`, `tp_full_sigma=None`, `risk_free_rate=0.0` | BacktestResult | passthrough wiring; defaults preserve v2 behavior |
| `BacktestResult` | stats | summary | (if needed) rf-adjusted Sharpe line |
| Notebook | STRATEGY object + knobs | A/B results | staged A/B matrix, 2007–2018 / 2019–2026 split |

## Flowchart

```
┌──────────────────────────────┐
│ TechnicalStorage (SQLite)     │
│ daily OHLCV, start 2007       │
└──────────────┬───────────────┘
               │ closes ≤ t−1
               ▼
┌────────────────────────────────────────┐
│ LogRegressionBandsStrategy (per bar)    │
│  fit: log-OLS, σ, EMA10(≤ t−1)         │
│  predict(price):                        │
│   slope<0 ──────────────► SELL (gate)  │
│   ≤ line−2σ AND >EMA10 ─► BUY  ← NEW   │
│   ≥ line+1.5σ ──────────► SELL (band)  │
│   else ─────────────────► HOLD         │
└──────────────┬─────────────────────────┘
               │ Action + bands_snapshot()
               ▼
┌────────────────────────────────────────┐
│ Execution layer (engine)               │
│  entry: fraction = min(pos_frac,       │
│         target_vol / realized_vol)     │
│  exits (ladder):                       │
│   SELL < 1.5σ ────────► close all      │
│   SELL ≥ 1.5σ, 1st ───► close HALF     │
│   SELL ≥ 2.0σ, 2nd ───► close REST     │
│   trend gate always full-out           │
└──────────────┬─────────────────────────┘
               │ trades (2-leg on TP) + equity
               ▼
┌────────────────────────────────────────┐
│ BacktestResult + notebook A/B          │
│  rf-adjusted Sharpe, split reporting   │
└────────────────────────────────────────┘
```

## Validation protocol (overfitting guard)

- **Staged A/B in the notebook**, one change at a time, recorded per step:
  1. v2 baseline (current, recorded)
  2. + EMA-10 reclaim gate
  3. + TP ladder
  4. + vol-target sizing (`target_vol=0.15` first try)
- **Sample split:** tune/report on **2007–2018**, validate untouched on
  **2019–2026**; report both columns.
- **Cross-ticker:** all 4 notebook tickers; improvements must help ≥3.
- Judge on max DD, exposure-adjusted return, and per-trade expectancy —
  not raw return alone.

## Tests

`tests/test_signals/test_log_regression_bands.py` (updated):

1. **EMA gate blocks entry mid-crash**: price below band but below EMA10 →
   HOLD (not BUY).
2. **EMA gate allows reclaim entry**: price below band but above EMA10 → BUY.
3. **Gate disabled**: `require_ema_reclaim=False` → v2 behavior.
4. Existing trend-gate / threshold / math tests updated for the new BUY
   condition.

`tests/test_backtest/test_engine.py` (updated + new):

5. **Ladder half leg**: SELL ≥ 1.5σ closes half; position still open with
   ~half units; trade log shows partial close.
6. **Ladder completion**: later SELL ≥ 2.0σ closes the remainder.
7. **Trend gate full-out**: SELL below 1.5σ closes everything even if TP
   logic exists.
8. **TP flag resets** after position goes flat (next entry can ladder again).
9. **Ladder off by default**: `tp_half_sigma=None` → v2 full-close behavior
   (existing tests keep passing unchanged).
10. **Vol sizing**: high-vol synthetic series → smaller entry than low-vol
    series at same `target_vol`; `target_vol=None` → full fraction.
11. **rf passthrough**: reported Sharpe matches manual
    (ann_return − rf) / ann_vol.

## Out of scope (deferred)

- Time stops (dropped), trailing stops, fixed-% TP, multi-position rotation
  across tickers, add-on/pyramiding, EWMA σ, multi-window ensemble, per-ticker
  parameter tuning.