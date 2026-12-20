# Regression Bands Signals Module — Plan

## Problem Statement

Build a new `src/signals/` module that generates trading signals from price history, starting with one strategy suited to large, well-established stocks: a 10-year linear regression of close prices with standard-deviation channel bands. The signal fires BUY when price is at/below the -2σ band and SELL when at/above the +1.5σ band. The module pairs a strategy class hierarchy (`BaseStrategy` with `fit`/`predict`) with a generic walk-forward backtester, plus Jupyter notebooks for exploratory permutation testing (σ levels, window size, sell fraction).

## Design Decisions (resolved during planning)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Input/storage dataclass | Existing `Technical` (`src/technical/dataclass.py`) | Reuse; strategies fit against `technical.raw.close` / `technical.raw.dates` |
| Strategy interface | `BaseStrategy` ABC with `fit()` + `predict()` | Each strategy implements its own fit (indicator calc) and predict (price → action) |
| Std definition | Std of **regression residuals**, `length − 1` denominator (sample std, ddof=1) (revised 2026-12-19; originally raw-price std) | Mirrors the Pine Script "Standard Deviation Channel" indicator (`sqrt(stdDevAcc / (length - 1))`); measures dispersion around the fitted trend |
| Action encoding | `IntEnum`: `BUY = 1`, `HOLD = 0`, `SELL = -1` | Simple signed ints; serializable; future strategies' signals can be combined numerically |
| Execution rules | BUY at ≤ line−2σ; SELL at ≥ line+1.5σ (sell ¼ of position) | Sizing lives in the backtester, not the strategy — strategies are pure signal generators |
| -3σ / +2σ bands | Computed and stored, **plot-only** — no execution rules | Reserved for future rules |
| Re-buying after sells | **Not implemented** — buy/hold/sell only for now | Keep first version simple |
| Tunable params | Constructor kwargs with defaults (`window_years=10`, `buy_below=-2.0`, `sell_above=+1.5`, `sell_fraction=0.25`) | Notebooks sweep params by constructing strategies with different values |
| Backtest scope | Walk-forward, no lookahead: refit on trailing 10y per simulated day | Only honest evaluation for a regression-line strategy |
| Test tickers | TBD — user provides list when backtester is set up | Likely large-cap / DJIA constituents |

## Unit Operations

| # | Block Name | Input Type | Output Type | Description |
|---|-----------|-----------|------------|-------------|
| 1 | `get_technical_or_fetch` *(existing)* | `str` ticker | `list[dict]` OHLCV rows | SQLite `technical_data` cache with Yahoo Finance fallback (`src/ingest/technical_storage.py`) |
| 2 | `TechnicalRaw.from_storage` *(existing)* | `TechnicalStorage`, ticker | `TechnicalRaw` | Builds numpy date/close/volume arrays |
| 3 | `Technical.from_raw` *(existing)* | `TechnicalRaw` | `Technical` | Full indicator computation — **only used for live/one-shot fits** |
| 4 | `Action` (new, `base.py`) | — | `IntEnum` BUY=1, HOLD=0, SELL=-1 | Shared action vocabulary for all strategies |
| 5 | `BaseStrategy` (new, `base.py`) | — | ABC | Abstract interface: `strategy_id: str`, `fit(technical: Technical) -> None`, `predict(price: float) -> Action`. Holds fitted state on `self` |
| 6 | `RegressionBandsStrategy.fit` (new, `regression_bands.py`) | `Technical` | `None` (stores state on self) | Take last `window_years` of `raw.close`; `numpy.polyfit` → regression line; residual std with `n − 1` denominator (ddof=1, per Pine Script reference) → σ; store on self: line fn, σ, band levels `{line−3σ, line−2σ, line+1.5σ, line+2σ}` evaluated at latest date |
| 7 | `RegressionBandsStrategy.predict` (new, `regression_bands.py`) | `float` price | `Action` | price ≤ line−2σ → BUY; price ≥ line+1.5σ → SELL; else HOLD |
| 8 | `run_signal` (new, `cli.py`) | `str` ticker | `Signal` dataclass (ticker, date, price, action, bands snapshot) | Live path: fetch → `Technical.from_raw` → fit → predict latest close; pretty-print |
| 9 | `walk_forward_backtest` (new, `backtest.py`) | `BaseStrategy` instance, `TechnicalRaw` (full history), position sizing config | `BacktestResult` | Loop over trading days (after first 10y warmup): slice trailing-10y close/dates → lightweight `Technical` view (close/dates only — **no** full indicator recompute) → `fit` → `predict(close_t)` → apply sizing rule (BUY → enter position; SELL → sell ¼ of current position, no re-entry) → record trade + equity mark |
| 10 | `BacktestResult` (new, `backtest.py`) | — | dataclass | trades list `(date, action, price, shares, cash)`, daily position/equity timeline, total return, max drawdown, buy-and-hold baseline |
| 11 | Exploration notebook (new, `notebooks/regression_bands.ipynb`) | ticker list, param grids | plots + metrics tables | Plot price + bands + trades; sweep σ thresholds, window size, sell fraction; compare vs buy-and-hold |

## Flowchart Block Diagram

```
                 ┌────────────────────────────┐
                 │  Input: ticker (str)       │
                 └─────────────┬──────────────┘
                               │
                 ┌─────────────▼──────────────┐
                 │ get_technical_or_fetch     │  (existing)
                 │ SQLite technical_data ──── │
                 │ or Yahoo Finance fallback  │
                 └─────────────┬──────────────┘
                               │ list[dict] OHLCV rows
                 ┌─────────────▼──────────────┐
                 │ TechnicalRaw.from_storage  │  (existing)
                 │ → numpy close/dates arrays │
                 └──────┬───────────────┬─────┘
                        │               │
        LIVE PATH       │               │  BACKTEST PATH
                        ▼               ▼
             ┌────────────────┐   ┌──────────────────────────┐
             │ Technical.     │   │ walk_forward_backtest    │
             │ from_raw       │   │ (generic over            │
             │ (all indicators│   │  BaseStrategy)           │
             │  computed once)│   │                          │
             └───────┬────────┘   │ per day t (after 10y     │
                     │            │  warmup):                │
                     │            │  slice close[t−10y, t)   │
                     │            │  → lightweight Technical │
                     │            │    (raw only, no         │
                     │            │    indicator recompute)  │
                     │            └───────────┬──────────────┘
                     │                        │ Technical (windowed)
                     ▼                        ▼
             ┌─────────────────────────────────────────┐
             │  BaseStrategy (ABC)          src/signals/│
             │  ├── fit(technical)                      │
             │  │     RegressionBandsStrategy:          │
             │  │       polyfit line on 10y close       │
             │  │       σ = std(raw prices, 10y)        │
             │  │       bands: line−3σ, line−2σ,        │
             │  │              line+1.5σ, line+2σ       │
             │  └── predict(price) → Action             │
             │        ≤ line−2σ   → BUY   (+1)          │
             │        ≥ line+1.5σ → SELL  (−1)          │
             │        else        → HOLD ( 0)           │
             └───────┬────────────────────┬────────────┘
                     │                    │ Action per day
                     ▼                    ▼
        ┌────────────────────┐  ┌──────────────────────────┐
        │ run_signal (cli)   │  │ position sizing (in      │
        │ → Signal dataclass │  │  backtester, not the     │
        │   (ticker, date,   │  │  strategy):              │
        │   price, action,   │  │  BUY  → enter position   │
        │   bands snapshot)  │  │  SELL → sell ¼ position  │
        └─────────┬──────────┘  │  (no re-entry yet)       │
                  │             └───────────┬──────────────┘
                  ▼                         ▼
        ┌────────────────────┐  ┌──────────────────────────┐
        │ stdout / future    │  │ BacktestResult           │
        │ agent tool         │  │  trades, position +      │
        │ consumption        │  │  equity timeline, max    │
        └────────────────────┘  │  drawdown, buy&hold base │
                                └───────────┬──────────────┘
                                            ▼
                                ┌──────────────────────────┐
                                │ notebooks/               │
                                │  regression_bands.ipynb  │
                                │  price+bands+trades plot │
                                │  σ / window / fraction   │
                                │  parameter sweeps        │
                                └──────────────────────────┘
```

## File Layout

```
src/signals/
├── __init__.py           # exports BaseStrategy, Action, RegressionBandsStrategy
├── base.py               # Action IntEnum, BaseStrategy ABC, Signal dataclass
├── regression_bands.py   # RegressionBandsStrategy(BaseStrategy)
├── backtest.py           # walk_forward_backtest(), BacktestResult
└── cli.py                # python -m signals.cli TICKER

notebooks/
└── regression_bands.ipynb    # exploratory backtests (new top-level dir)

tests/
└── test_signals.py           # unit tests: fit correctness on synthetic data,
                              # predict thresholds, backtest accounting invariants
```

## Open Items

- **Test ticker list**: user provides when backtester is set up.
- **Future strategy slots**: `BaseStrategy` interface is deliberately minimal so momentum / mean-reversion / multi-strategy composites can plug into the same backtester without changes.