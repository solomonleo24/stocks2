# Backtest Strategy Findings — Regression Bands Evolution (v1 → v5)

**Date:** 2026-12-19
**Status:** Working configuration established; validation split pending
**Related plans:** `backtest_engine_plan.md`, `strategy_v2_log_bands_plan.md`, `strategy_v3_exits_sizing_plan.md`

---

## 1. Objective

Turn the regression bands signal strategy into a measurable paper-trading
system, then evolve the model toward real-world viability for
**large/mega-cap stocks with strong balance sheets and a general upward
drift** — while explicitly guarding against overfitting.

## 2. Model Evolution

| Version | Signal | Execution | Status |
|---|---|---|---|
| **v1** | Raw-price 10y regression, ±σ bands (buy −2σ, sell +1.5σ) | 1 share, long-only | Control |
| **v2** | **Log-price** regression + **trend gate** (slope < 0 → no entry + full exit) | Full capital ($10k), one position | Control |
| **v3** | v2 + **EMA-10 reclaim gate** on entries | + half TP @1.5σ, rest @2σ, vol-target 15% | Superseded |
| **v4** | Wide bands: buy −3σ, TP half @2σ, no upper bound | vol-target 15% | **Rejected** (see §5.1) |
| **v5 (current)** | Log bands, **5y window**, buy **−2.5σ**, EMA gate, trend gate | **Half TP @+2σ, no upper bound**, vol-target 15%, $0 costs | **Working config** |

### Current signal logic (`LogRegressionBandsStrategy`)

Evaluation order per bar (fit on data through t−1 only, no lookahead):

1. `slope < 0` → **SELL** (trend gate: blocks entry, forces full exit)
2. `price ≤ line − 2.5σ` **and** `price > EMA10` → **BUY** (deep dislocation + crash pause confirmed)
3. `price ≥ line + 2σ` → **SELL** (take-profit trigger)
4. otherwise → **HOLD**

### Current execution rules (engine layer)

- BUY (flat) → deploy `min(1.0, 0.15 / realized_vol)` of equity; fills next day's open
- BUY (long) → no-op (one position at a time; no add-ons yet)
- SELL ≥ +2σ, first time → **sell half** (bank profit)
- Remainder → **no upper-bound exit**; rides until trend gate forces it out
- SELL below +2σ (trend gate) → close everything
- No shorting, no time stops (dropped by design decision), $0 commission/spread

## 3. Infrastructure Built

| Component | Location | Notes |
|---|---|---|
| Backtest engine | `src/backtest/` | Walk-forward, refit per bar on prior data; total-capital model; TP ladder; vol-target sizing; rf-adjusted Sharpe |
| Strategies | `src/signals/` | v1 + v5 classes; v1 kept as A/B control |
| Iteration runner | `scripts/backtest_matrix.py` | Editable CONFIG/VARIANTS; background invocation; CSVs to `results/` |
| Interactive lab | `src/signals/notebooks/regression_bands.ipynb` | Intraday sim + paper-trading backtest + A/B sections |
| Tests | `tests/test_backtest/`, `tests/test_signals/` | 55 tests: no-lookahead, ladder legs, sizing, gates, warmup |

## 4. Key Results

### 4.1 Version comparison (4 legacy tickers, 2007→2026, $10k, rf-adj Sharpe @2%)

| | AAPL | AMD | MCD | ADBE |
|---|---|---|---|---|
| v1 ret / maxDD / Sharpe | +62% / −59% / 0.03 | −41% / −81% / −0.20 | +401% / −20% / 0.45 | −12% / −69% / −0.12 |
| v2 ret / maxDD / Sharpe | +1418% / −59% / 0.53 | +318% / −39% / 0.29 | +531% / −31% / 0.42 | −59% / −68% / −0.37 |
| v3 ret / maxDD / Sharpe | +520% / −28% / 0.61 | +81% / −14% / 0.13 | +187% / −25% / 0.31 | −25% / −35% / −0.48 |

**Takeaway:** log-space + trend gate (v1→v2) was the largest single
improvement. v3's upgrades traded upside for drawdown control — cleaner
risk but not clearly better risk-adjusted return (Calmar favored v2 on 3
of 4).

### 4.2 Survivor-bias check — current top 5 by market cap

Universe: AAPL, GOOGL, NVDA, MSFT, AMZN (fresh sync, 2007→2026).

| Config | Trades (5 tickers) | Result |
|---|---|---|
| **−3σ + EMA gate (v4)** | **0, 0, 0**, 1, 1 | Dead on arrival — 3 of 5 never trade in 19 years |
| −2.5σ + EMA gate | 2, 2, 2, 1, 2 | Fires consistently; AAPL +1946%, AMZN +2042%, NVDA +251%, GOOGL +125%, MSFT +49% |

### 4.3 Window sensitivity (10y vs 5y, −2.5σ, 8 tickers)

| Ticker | 10y ret / DD / Sharpe | 5y ret / DD / Sharpe |
|---|---|---|
| AAPL | +1946% / −34% / 0.66 | +1919% / −34% / 0.66 |
| GOOGL | +125% / −23% / 0.24 | +116% / −24% / 0.21 |
| NVDA | +251% / −45% / 0.23 | **+474% / −42% / 0.36** |
| MSFT | +49% / −25% / 0.00 | +34% / −24% / −0.06 |
| AMZN | +2042% / −38% / 0.61 | +1719% / **−47%** / 0.53 |
| AMD | +111% / −26% / 0.16 | +75% / −26% / 0.09 |
| MCD | +237% / −23% / 0.39 | +237% / −23% / 0.39 |
| ADBE | −21% / −34% / −0.47 | −9% / −23% / −0.38 |

**Takeaway:** a parameter **plateau** — Sharpe better on 2, worse on 3,
flat on 3. The strategy is insensitive to window choice (robust), and
window tuning is not a source of edge. 5y kept for responsiveness.
Full CSV: `results/backtest_20261219_215355.csv`.

## 5. Findings

### 5.1 −3σ entries and the EMA-reclaim gate are mutually exclusive

At 3σ below the trend line, price is always far below EMA10; by the time
EMA reclaims, price has bounced back above −3σ. The gates cancel. AAPL,
GOOGL, NVDA produced **zero trades in 19 years** under −3σ + gate. At
−2.5σ the gates coexist and every ticker trades. Noise filtering was the
right instinct; −3σ overshot past the signal entirely.

### 5.2 The model's edge is drawdown avoidance, not return capture

Every configuration loses massively to buy-&-hold on raw return (e.g.
AAPL +1946% vs +13,386%) because these are the greatest compounders ever
and the strategy spends most time in cash. The value proposition is
crisis entries with bounded damage — judge on max DD, exposure-adjusted
return, and per-trade expectancy, never raw return alone.

### 5.3 Deep entries + no upper bound = high exposure winners

The "bank half at +2σ, let the rest ride" design produces the big numbers
exactly where a deep −2.5σ entry preceded a multi-year re-rating (AAPL
2009, AMZN 2009/2020): ~90%+ exposure, +1700–2000%. This is the design
intent working — but it means portfolio-level drawdowns will be
v2-like; the safety comes from *which* trades happen, not their size.

### 5.4 Trade volume is capped by the entry gate, not the exits

1–3 trades per ticker per 19 years across all configs. The TP ladder
splits exits, but re-entry requires a fresh −2.5σ + EMA-reclaim +
positive-slope setup. Any volume ambition must come from entry-side
changes (multi-window ensemble, regime-conditional thresholds) — not
exit tuning.

### 5.5 ADBE is the structural loser

Negative in every variant tested (−9% to −59%). Band mean-reversion
appears structurally wrong for it across regimes (high-multiple software
with valuation regime breaks). Candidate for universe exclusion or a
regime filter — not parameter tuning.

### 5.6 NVDA is the stress case

The only ticker with losing trades (50–67% win rate) and the deepest
drawdowns (−42% to −45%): it caught the 2022 regime break. The trend
gate eventually bailed, but exit quality under violent regime shifts is
the model's weakest flank. Trade-level inspection pending.

### 5.7 Methodology notes (carried forward)

- **rf-adjusted Sharpe** is computed in our layer (backtesting.py
  hardcodes rf=0). Near-cash portfolios get *penalized* by the rf
  subtraction — interpret low-exposure Sharpes carefully.
- **Parameter plateaus, not spikes:** window 5y↔10y moved little (good).
  Future sweeps should demand flat ridges + the validation split.
- **Small samples:** 1–3 trades/ticker means most metric differences
  between variants are noise. Treat single-run deltas < ~0.1 Sharpe as
  indistinguishable.

## 6. Decision Log

| Decision | Choice | Rationale |
|---|---|---|
| Shorting | Never | Long-only equity model |
| Position cap | One position; half-TP splits it | Add-ons/partial sells deferred to phase 2 |
| Time stops | **Dropped** | Remainder rides until trend gate; "sold later or held forever" |
| TP trigger | Band-based (+2σ), not fixed % | Scale-free, no per-ticker tuning; ≈ +50% above −2.5σ entry at typical σ |
| Sizing | Vol-target 15% | One knob; shrinks crisis entries without stops |
| Costs | $0 commission, 0 spread, next-open fills | $0-commission brokerage assumption |
| Data window | Start 2007 | Avoid 1980s micro-price noise |
| Tuning discipline | ≤ ~5 knobs; plateau + split validation required | Overfitting guard |

## 7. Open Questions / Next Steps

1. **Validation split:** run current config untouched on 2019–2026
   (tuning history is 2007–2018). Highest priority before trusting any
   of these numbers.
2. **Trade-level forensics:** NVDA 2022 loss + AMZN −47% DD under 5y —
   verify the trend gate exits for cause.
3. **Staged ablation** of v3's bundle (EMA gate / ladder / vol-sizing
   individually) — currently confounded.
4. **Entry-side volume:** multi-window ensemble (2y/5y/10y vote) is the
   leading candidate to raise trade count without loosening thresholds.
5. **Universe policy:** decide on ADBE-style structural losers (exclude
   vs regime filter).
6. **Phase 2 execution:** partial sells / add-to-position in
   `src/backtest/strategy.py::_execute`; strategy interface unchanged.