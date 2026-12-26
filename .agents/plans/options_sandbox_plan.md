# Options Backtesting Sandbox — Plan

Branch: `options-sandbox` · Status: approved 2026-12 · Scope: all 7 build steps in this branch

## Problem statement

Options strategies today require a bespoke engine per strategy:
`src/backtest/options_backtest.py` (1286 lines) hardcodes PCS + covered
calls + LEAPS inside one monolith coupled to `etf_regime`, and every new
options idea means writing a new harness. Build `src/sandbox/` — a
general options backtesting sandbox with atomic pieces (data, pricing,
engine, strategy interface, analysis) so strategies are developed as
composable `Strategy.on_bar()` order emitters, backtested on synthetic
BS prices, then deployed — without rebuilding the engine each time.

Synthetic results test strategy logic and relative behavior only; they
are not evidence of real profitability (no real skew, term structure,
liquidity, or vol spikes).

## Decisions (approved)

1. Package lives at `src/sandbox/` (not top-level `sandbox/`).
2. Parquet cache at `data/sandbox_cache/` (git-ignored, under `data/`).
3. **Delete** `src/backtest/options_backtest.py` in this branch, plus its
   dependents: `tests/test_backtest/test_options_backtest.py`,
   `scripts/run_etf_regime_full_permutation.py`, and the
   `run_options_backtest` sleeve wiring in
   `src/strategy/etf_regime/production.py` (equity core sleeve stays).
   Keep `src/backtest/bs.py` — still imported by `etf_regime/planner.py`
   and `turtle_rev/`; the sandbox ports it rather than moving it.
   Keep `src/backtest/engine.py` — still used by `src/validation/`.
4. All 7 build steps land in this branch, each gated by its acceptance
   test and the no-lookahead test.

## Layout and dependency rule

```
src/sandbox/
  core/        types.py, calendar.py
  data/        yahoo.py, cache.py, market.py
  pricing/     black_scholes.py, vol.py, chain.py
  engine/      harness.py, broker.py, portfolio.py, lifecycle.py, margin.py
  strategies/  base.py, builders.py, pcs.py, pmcc.py
  analysis/    metrics.py, report.py, sweep.py
  tests/
  run.py
```

Everything may import `core`. Strategies see only `core`, builders, and a
read-only context. Only the engine changes cash or positions.

## Core types (`core/types.py`)

- `Instrument`: `Stock(symbol)` or `Option(symbol, expiry, strike, right)` — frozen, hashable.
- `Leg(instrument, qty)`: signed quantity; option multiplier 100.
- `Order(legs, tag, limit=None)`: all legs fill or none do.
- `Trade(group_id, tag)`: groups legs so P&L is reported per spread, including rolls.
- `Quote(bid, ask, mid, iv, delta, theta)`.

## Unit operations

| Block | Input | Output | Transform |
|---|---|---|---|
| `core/types.py` | — | `Instrument`, `Leg`, `Order`, `Trade`, `Quote` | frozen dataclasses; the shared vocabulary |
| `core/calendar.py` | bar date index | trading days | date arithmetic, DTE, expiry scheduling |
| `data/yahoo.py` | symbol, date range | raw OHLCV frames | yfinance `auto_adjust=False` + dividends + splits; `^IRX` (percent→decimal), `^VIX` for SPY |
| `data/cache.py` | raw frames | `data/sandbox_cache/*.parquet` | one file per symbol; offline re-use; records data version |
| `data/market.py` | date | `Bar` view | `history(date)` never returns rows after `date`; loads ≥1y warmup before start; `Close` (split-adjusted) not `Adj Close`; dividends credited as cash |
| `pricing/black_scholes.py` | spot, strike, tau, sigma, r, q | price + Greeks | port of `src/backtest/bs.py`; European BS with continuous dividend yield |
| `pricing/vol.py` | spot path, date | sigma per expiry | swappable `VolModel`: rv30 × premium (default), `^VIX/100` ATM proxy for SPY; skew stub (moneyness fn) |
| `pricing/chain.py` | spot, date, dte range | `Option` instruments + `Quote`s | weekly/monthly expiries on trading days; fixed strike grid; listed contracts stay priceable to expiry; never quote below intrinsic (American floor on European BS); bid/ask = mid ± max($0.02, 2% mid) |
| `engine/harness.py` | Strategy, MarketData, chain | `Result` | the bar loop below; T+1 fill discipline |
| `engine/broker.py` | `Order` list, today's quotes | fills or `RejectedOrder` | buy@ask / sell@bid + commission + slippage; atomic multi-leg; reject over buying power, log why |
| `engine/lifecycle.py` | date, positions | cash/position changes | dividends→cash; ITM expiry exercise/assignment; short calls assigned early pre-ex-div when div > remaining time value |
| `engine/portfolio.py` | fills, marks | positions, equity curve | marks at date; PCS collateral = width×100/contract (max loss = width×100 − credit); PMCC short calls covered only by long call with equal/later expiry; assignment → buy shares to deliver, keep long call; groups fills into `Trade(group_id, tag)` |
| `engine/margin.py` | portfolio, date | buying power, flags | buying-power check; peak collateral tracking |
| `strategies/base.py` | params | `Strategy` ABC | `__init__(params)` + `on_bar(ctx) -> list[Order]` |
| `strategies/builders.py` | delta targets, dte | `Order`s | `put_credit_spread()`, `pmcc_entry()` pick strikes by delta |
| `strategies/pcs.py`, `pmcc.py` | params, ctx | `Order`s | reference strategies; roll and exit rules live here |
| `analysis/metrics.py` | `Result` | metrics dict | CAGR, max DD, Sharpe, win rate, avg win/loss, peak collateral, buy-and-hold comparison |
| `analysis/report.py` | `Result`, metrics | markdown/JSON | equity curve, grouped trades, rejects, config, data version |
| `analysis/sweep.py` | strategy, param grid, periods | `Result`s | tune on one period, test on held-out; rerun with higher/lower vol and wider spreads |
| `run.py` | CLI args | report files | symbol, date range, strategy name, params, sweep mode |

## Harness loop

```python
for date in trading_days:
    broker.fill(pending, date)         # yesterday's orders, today's prices
    lifecycle.dividends(date)
    lifecycle.early_assignment(date)
    lifecycle.expirations(date)
    portfolio.mark(date)
    margin.check(date)
    pending = strategy.on_bar(context(date))
```

Orders decided at one close fill at the next close — conservative, no
lookahead.

`ctx` offers: `date`, `history`, `chain(min_dte, max_dte)`,
`quote(instrument)`, read-only portfolio.

## Flowchart

```
                yfinance (auto_adjust=False) + div/splits + ^IRX + ^VIX
                                    │ raw OHLCV frames
                                    ▼
   ┌──────────┐  OHLCV   ┌─────────────────┐  Bar(date)   ┌───────────────────┐
   │data/yahoo│─────────▶│  data/cache     │─────────────▶│  data/market      │
   │ download │  .parquet│  per-symbol,    │  ≤ date only │  history() +      │
   └──────────┘  ≥1y warm│  offline reuse  │  + warmup    │  warmup, Spot, q  │
                up loaded└─────────────────┘              └─────────┬─────────┘
                                                                    │ Spot, q (trailing div),
                                                                    │ rv30 / ^VIX proxy
                                                                    ▼
   ┌────────────────────────────────────────────────────────────────────────────┐
   │ pricing/                                                                   │
   │  black_scholes.py  port of src/backtest/bs.py (+Greeks)                    │
   │  vol.py            swappable VolModel (rv30×prem · VIX/100 · skew stub)    │
   │  chain.py          weekly/monthly expiries, strike grid, stable listings,  │
   │                    intrinsic floor, bid/ask = mid ± max($0.02, 2%·mid)     │
   └──────────────────────────────┬─────────────────────────────────────────────┘
                                  │ Quote(bid,ask,mid,iv,delta,theta)
                                  ▼
   ┌────────────────────────────────────────────────────────────────────────────┐
   │ engine/ — only writer of cash/positions                                    │
   │  harness.py    bar loop (above); T+1 fill                                  │
   │  broker.py     fills/rejects → Fills, RejectedOrder                        │
   │  lifecycle.py  dividends · assignment · expirations                        │
   │  portfolio.py  marks, collateral, Trade grouping → EquityCurve, Trades     │
   │  margin.py     buying power, peak collateral                               │
   └────────┬─────────────────────────────────────────────────┬─────────────────┘
            │ ctx(date): date, history, chain(), quote(),     │ Result(equity_curve,
            │ read-only portfolio                             │  fills, trades, rejects,
            ▼                                                 │  config, data_version)
   ┌─────────────────────────────────┐                        │
   │ strategies/                     │                        │
   │  base.py   Strategy ABC         │                        │
   │  builders.py pcs/pmcc builders  │                        │
   │  pcs.py, pmcc.py reference      │                        │
   └────────┬────────────────────────┘                        ▼
            │        Order lists              ┌────────────────────────────────┐
            └────────────────────────────────▶│ analysis/                      │
                                              │  metrics.py  CAGR, MDD, Sharpe │
                                              │  report.py   md/JSON           │
                                              │  sweep.py    tune/hold-out,    │
                                              │              vol± spread±      │
                                              └────────────────────────────────┘
                                                 ▲
                              run.py (CLI: symbol, range, strategy, sweep)
```

## Build order and acceptance tests

Every step adds the standing test: **changing future prices does not
change past orders.**

1. **Data + cache** (`core/`, `data/`) — acceptance: second run works offline.
2. **BS pricing** (`pricing/black_scholes.py`, `vol.py`) — acceptance:
   put-call parity holds; known values match.
3. **Harness, stock only** (`engine/` minus option lifecycle) —
   acceptance: buy-and-hold matches a hand calculation.
4. **Single options** (`pricing/chain.py`, `engine/lifecycle.py`) —
   acceptance: fills, expiry, assignment reconcile to the cent.
5. **PCS** (`strategies/builders.py`, `pcs.py`) — acceptance: loss never
   exceeds max loss + costs in expiry scenarios.
6. **PMCC** (`strategies/pmcc.py`) — acceptance: rolls and short-call
   assignment are correct.
7. **Sweeps + reports** (`analysis/`) — acceptance: tune on one period,
   test on held-out one; rerun with higher and lower volatility and wider
   spreads.

Plus (from decision 3): delete `src/backtest/options_backtest.py`,
`tests/test_backtest/test_options_backtest.py`,
`scripts/run_etf_regime_full_permutation.py`; strip the
`run_options_backtest` wiring from `src/strategy/etf_regime/production.py`.
Do this last, after the sandbox's PCS/PMCC reference strategies prove
parity, and verify `etf_regime` equity-sleeve tests still pass.

## Conventions

- Python 3.11+ typing, Google-style docstrings, pydantic for config where
  it earns its keep (dataclasses for the hot-path core types).
- No hardcoded keys; yfinance is unauthenticated.
- `data/sandbox_cache/` git-ignored (already under `data/`).
- Tests under `src/sandbox/tests/`, runnable via `pytest`.
## Migration status: etf-regime-unified → Drift (2026, branch `options-sandbox`)

`DriftRevEngine` (`src/sandbox/strategies/drift_rev.py`, CLI
`--strategy drift`) is the etf-regime-unified strategy migrated onto the
sandbox. Four sleeves gated by the 5y log-regression z-score: core hold,
regime-banded PCS (−1.5σ/−2.0σ normal, −2.0σ/−2.5σ tier-1, paused in
extreme), deep-ITM LEAPS (z ≤ −1.0 + re-entry + IV/RV + IV-rank gates,
ATR sizing), dip-cash staging. Run: `python -m src.sandbox.run --symbol SPY
--start ... --end ... --strategy drift` (5y warmup is automatic).

Ported with tests: `indicators/regime.py` (parity vs legacy `RegimeEngine`
to the decimal), `indicators/atr.py` (ATR/IBS), builders `strike_by_band`,
`spread_from_bands`, `atr_contracts`. 87 sandbox tests pass.

Issues the migration surfaced and fixed along the way:

1. **PCS OTM-only rule was inverted** — it paused the sleeve exactly when
   it should fire (calm bull markets have bands below spot → OTM puts).
2. **Per-tag P&L split across entry/exit tags** — liquidation now
   attributes to the opening tag (`Portfolio.dominant_tag`), and
   lifecycle orders (roll/close) reuse the entry tag in pcs/pmcc/drift,
   so each tag is one true round trip.
3. **`.gitignore` `data/` rule silently untracked `src/sandbox/data/`** —
   the whole data layer was missing from the first sandbox commit; the
   rule is now root-anchored (`/data/`).
4. **Cache coverage** — a cached frame that doesn't span the requested
   window (e.g. a longer warmup) now re-downloads instead of no-oping.
5. **PCS credit estimate** uses achievable bid/ask, not mids, so the
   take-profit comparison is apples-to-apples for deep-OTM spreads.

Synthetic-pricing caveats are documented in the strategy docstring: IV
filters prove gate logic only (no real IV history), IV rank is an RV30
percentile proxy, and deep-OTM PCS friction (~$6-7/contract lifecycle)
is an artifact of the spread floor — PCS sleeve P&L in synthetic runs is
a logic check, not an edge estimate. Live trigger tables stay RH-driven;
multi-ticker orchestration and news/valuation stay with the skill.
