# ETF Regime Plan — Regime-Based ETF Income Strategy (SPY-first)

**Skill:** `.agents/skills/etf-regime/`
**Related:** `strategy_validation_plan.md`, `backtest_engine_plan.md`,
`strategy_v3_exits_sizing_plan.md`

## Problem Statement

Existing signals hunt value in beaten-down single stocks. This strategy is the
opposite shape: hold a long-term-upward-drift ETF (SPY primary) and monetize the
expected reversion to the mean drift via a regime-dependent options program —
CSPs for premium and staged dip entry, covered calls in extended regimes, deep
ITM LEAPS at extreme dislocation, and T-bill yield on reserve cash. The regime
is a z-score of log-price vs. a **5-year log-regression line, in units of the
long-range regression residual σ** (per design decision, not IV or RV).

We need: (1) volatility/IV/IBS extraction built into the technical object,
(2) a regime engine + sleeve planner with a CLI, (3) a backtester that can
handle option positions (CSPs, covered calls, LEAPS) alongside the equity core,
and (4) the `etf-regime` skill playbook.

## Decisions (agreed)

| # | Question | Decision |
|---|----------|----------|
| 1 | Regime z estimator | **Long-range log-regression residual σ** (5y window). IV and RV are inputs to option pricing/strike selection and sleeve rules — never to the regime z. |
| 2 | IV source | Extracted from the stored yfinance option chains (`option_chains` table) and **attached to the Technical object** as an options snapshot. |
| 3 | RV | Built into the technical object: `realized_vol(lookback=n)` — annualized std of log returns over the last **n ticks**. |
| 4 | IBS | Built into the technical calculations: `(close − low) / (high − low)` at the latest bar. Used for the "fast exhaustion" trigger (IBS < 0.20). |
| 5 | Options backtest data | yfinance has **no historical chains** → two-track: **(A)** synthetic pricing (Black-Scholes off the historical RV path + per-ETF variance-risk premium) for the mechanics backtest; **(B)** forward corpus — every CLI run stores a chain snapshot, building real chain history for future real-data validation / paper trading. |
| 6 | VRP | **Defined per ETF** (config, e.g. SPY 0.03 vol pts) — a tunable, not a global constant. |
| 7 | LEAPS in backtest | **Yes.** Mark-to-market via BS off the spot path with rolling RV (no historical term structure); −40%/−50% hard stop and 180-DTE time stop enforced. |
| 8 | Universe | **Configurable ETF list; primary = SPY** (not SPYM). Regression window = **5 years**. |
| 9 | Scope | Playbook + CLI (not playbook-only). Options sleeves are backtestable via the new options-aware layer; live suggestions are **advisory only** (AGENTS.md — no auto-trading). |

## Regime table (source of truth for the planner)

| Regime | z (residual-σ units) | Core SPY shares | Short options sleeve | Long options sleeve | Extra dip cash |
|--------|---------------------|-----------------|----------------------|---------------------|----------------|
| Extended | z ≥ +1.5 | Hold 100% | CSP: 15–20Δ at −1.5σ; CC optional: 10–15Δ on 25% of shares | None (wait) | T-bill yield |
| Normal | −1.0 < z < +1.5 | Hold 100% | CSP: 30–45 DTE at −1.5σ (50% TP / 21-DTE roll) | None (wait) | T-bill yield |
| Tier 1 Dip | −2.0 < z ≤ −1.5 | Hold + take CSP assignment | CSP: 20–30 DTE at −2.0σ | None (wait) | Deploy 30% on fast exhaustion (IBS < 0.20) |
| Extreme Dislocation | z ≤ −2.0 | Hold + take CSP assignment | Compress DTE (7–14) or pause new CSPs if over-allocated | 2+ yr ITM LEAPS (0.80Δ), capped 15–20%; diagonalize at 0σ; −40/−50% hard stop, 180-DTE time stop | Deploy remaining 70% on staged −2.0σ / −2.5σ touches |

## Unit Operations

| Block | Module | Input | Output | Transform |
|-------|--------|-------|--------|-----------|
| `calc_realized_vol` | `src/technical/calculations.py` | `TechnicalRaw`, `n: int` | `float` (annualized) | Std (ddof=1) of log returns over last n closes × √252. |
| `calc_ibs` | `src/technical/calculations.py` | `TechnicalRaw` | `float` ∈ [0,1] | `(close − low) / (high − low)` at latest bar. |
| `OptionsSnapshot` | `src/technical/options_stats.py` (new) | `OptionsStorage`, ticker | dataclass: `atm_iv`, `iv30`, `spot`, `chains` (per-expiry frames), `as_of` | Latest stored chain snapshot → ATM IV (strikes bracketing spot), ~30-DTE IV (nearest expiry bracket, else interpolated), expiry list. Advisory-grade; no pricing model. |
| `Technical` extension | `src/technical/dataclass.py` | `TechnicalRaw` (+ optional snapshot) | `Technical` + `realized_vol: RealizedVol`, `ibs: float`, `options: OptionsSnapshot \| None` | New dataclass fields populated by `from_raw` (RV default lookbacks 20/60; IBS; options=None unless supplied). **Backward-compatible: all existing callers unaffected.** |
| `RegimeEngine` | `src/strategy/etf_regime/regime.py` (new) | closes (or `Technical`), `window_years=5` | `z`, `regime: Regime` enum, band levels `exp(line + k·σ)` for k ∈ {+1.5, −1.5, −2.0, −2.5} | OLS on log(close) over 5y; σ = residual std (ddof=1); z = (log P − log line)/σ. Reuses the fitting math from `LogRegressionBandsStrategy` (factor out or import — no duplication). |
| `EtfRegimeStrategy` | `src/strategy/etf_regime/strategy.py` (new) | `Technical` (engine-built) | `Action` | `BaseStrategy` subclass for the **core equity sleeve**: BUY at −1.5σ touch **only with IBS exhaustion context**, staged adds at −2.0σ / −2.5σ touches; SELL only on trend gate (negative slope) or stop. Picklable constructor kwargs; `required_lookback_years = 5`. |
| `SleevePlanner` | `src/strategy/etf_regime/planner.py` (new) | `RegimeEngine` output + `OptionsSnapshot` + RV | `SleeveProposal` list (structure, strike, DTE/expiry, target Δ, est. premium, POP, size %, rationale) | Maps regime → sleeve rules; picks strikes from the **live stored chain** nearest target delta (CSP 15–20Δ/30–45Δ; CC 10–15Δ; LEAPS 0.80Δ 2+ yr); computes 50%-TP / 21-DTE-roll plan; dip-cash 30/70 staging. |
| `OptionsBacktester` | `src/backtest/options_backtest.py` (new) | OHLCV frame, `EtfRegimeStrategy`, per-ETF config (`vrp`, `tbill_rate`, sleeve rules) | `OptionsBacktestResult` (equity curve, sleeve position ledgers, trade log, stats) | Wraps the bar loop of `run_backtest` (or refactors its loop): equity core via `EtfRegimeStrategy`; **option positions ledger** — CSP short puts priced at open via BS(S, K, RV_t + VRP_etf, τ) + credit received; at expiry: ITM → assignment (shares at K − premium, feeds core position), OTM → premium kept; CC on held shares (10–15Δ, 25% of shares); LEAPS: BS MTM each bar, −40/−50% stop vs. cost, 180-DTE time stop, diagonalize-at-0σ rule as a re-strike event; idle cash accrues `tbill_rate`. Forward-only, no lookahead: RV_t from closes through t−1, fills at evaluated bar price (same contract as `run_backtest`). |
| BS pricer | `src/backtest/options_backtest.py` | S, K, r, σ, τ | premium (put/call) | Standard Black-Scholes; European exercise approximation at expiry for shorts (assignment logic handles the rest); documented simplification. |
| CLI | `src/strategy/etf_regime/__main__.py` (new) | `--tickers SPY[,QQQ,...]`, `--window-years 5`, `--sqlite-path`, `--json` | printed regime table + sleeve proposals; **stores chain snapshot as side effect** (builds forward corpus, decision #5B) | `python -m src.strategy.etf_regime --tickers SPY`. Flow: fetch/store chains → `TechnicalRaw` from storage → `OptionsSnapshot` + RV + IBS → `RegimeEngine` → `SleevePlanner` → report. |
| Skill | `.agents/skills/etf-regime/SKILL.md` | — | playbook | Daily cadence: run CLI → read regime + proposals → present to human (advisory only) → log decisions. Backtest entry points + tunables table. Watchlist-style state (current regime, open CSPs, dip-cash staging level) in `.agents/skills/etf-regime/state.json`. |

### Tunables (all constructor kwargs — picklable, per-ETF overridable)

```
window_years=5            # regression window
extended_z=1.5            # regime boundaries
normal_lo_z=-1.0
tier1_z=-2.0              # dislocation boundary at −2.0
csp_dte_normal=(30, 45)   # DTE window, normal regime
csp_dte_tier1=(20, 30)
csp_dte_dislocation=(7, 14)
csp_delta_normal=0.30     # ~−1.5σ strike target
csp_delta_extended=0.175  # 15–20Δ at −1.5σ
cc_delta=(0.10, 0.15)     # covered call, on 25% of shares
cc_share_fraction=0.25
leaps_delta=0.80
leaps_min_years=2
leaps_cap_pct=0.20        # 15–20% cap
leaps_stop_pct=0.45       # −40% to −50% hard stop (midpoint default)
leaps_time_stop_dte=180
dip_deploy_tier1=0.30     # deploy 30% on fast exhaustion
dip_strikes=[-2.0, -2.5]  # staged −2.0σ / −2.5σ touches for remaining 70%
ibs_exhaust=0.20
tp_fraction=0.50          # 50% TP on CSPs
roll_dte=21
vrp=0.03                  # variance-risk premium — PER ETF
tbill_rate=0.04           # idle-cash yield — per config
```

## Flowchart

```
 yfinance                SQLite                     in-memory
 ────────                ──────                     ─────────

 ticker ──► fetch_chains ──► option_chains ──► OptionsSnapshot
              │  (side         table              {atm_iv, iv30,
              │   effect:      (snapshots          spot, chains,
              │   forward      accumulate          as_of}
              │   corpus)      over time)              │
              ▼                                        │
        live spot ──────────────────────────────┐      │
                                                ▼      ▼
 technical_data ──► TechnicalRaw ──► calc_realized_vol(n) ─► RV_20 / RV_60
    (OHLCV)             │            calc_ibs() ──────────► IBS
                        │                                        │
                        ▼                                        ▼
                  ┌──────────────┐                      ┌─────────────────┐
                  │ RegimeEngine │  5y OLS log(line),   │  SleevePlanner  │
                  │  σ resid     │◄── residual σ ──────►│  regime rules + │
                  │  z = Δlog/σ  │   (z NEVER uses      │  live chain     │
                  └──────┬───────┘    IV or RV)         └────────┬────────┘
                         │                                       │
                         ▼                                       ▼
                  ┌──────────────────┐                 SleeveProposal[]
                  │ EtfRegimeStrategy│                 {structure, strike,
                  │ (BaseStrategy)   │                  expiry, Δ, premium,
                  │  core sleeve     │                  POP, size, rationale}
                  │  Actions         │                          │
                  └──────┬───────────┘                          │
                         │            ADVISORY PATH (daily)     │
                         │        CLI prints report; human      │
                         │        approves; state.json logged ◄─┘
                         │
                         │            BACKTEST PATH
                         ▼
                  ┌──────────────────────────────────────────────┐
                  │ OptionsBacktester                            │
                  │  · equity core: run_backtest contract        │
                  │    (open/close evals, refit at close,        │
                  │     no lookahead — RV_t through t−1)         │
                  │  · CSP ledger: BS premium (RV_t + VRP_etf),  │
                  │    50% TP, 21-DTE roll, expiry assignment    │
                  │    → ITM becomes core shares @ K − premium   │
                  │  · CC on 25% of held shares                  │
                  │  · LEAPS: BS MTM, stop/time-stop,            │
                  │    diagonalize-at-0σ re-strike               │
                  │  · idle cash × tbill_rate                    │
                  └──────────────────┬───────────────────────────┘
                                     ▼
                  OptionsBacktestResult {equity, ledgers, trades, stats}
                                     │
                                     ▼
                  step1–step4 validation flow (profit-factor gate,
                  permutation null) — same protocol as signal strategies
```

## Test plan

- `calc_realized_vol`: hand-computed fixture (n ticks, known returns); n > len → ValueError.
- `calc_ibs`: boundary cases (close=high → 1.0, close=low → 0.0).
- `OptionsSnapshot`: against a seeded `option_chains` table; ATM/IV30 selection correctness.
- `RegimeEngine`: z sign/thresholds fire exactly at ±1.5/−1.0/−2.0 boundaries; 5y window
  cutoff; warmup ValueError < MIN_OBSERVATIONS; no-lookahead (fit on closes[:t], z(t) uses
  nothing from bar t onward).
- `EtfRegimeStrategy`: warmup/predict contracts; staged-add logic at −1.5/−2.0/−2.5σ;
  picklability (StrategySpec round-trip).
- `OptionsBacktester`: BS pricer against reference values; assignment math (K − premium
  basis); 50% TP / roll fires once per position; LEAPS stop and time stop; idle-cash
  accrual; determinism.
- CLI smoke test on stored SPY data (no network in CI: seed the DB fixture).

## Sequencing (for the implement phase)

1. Technical layer: `calc_realized_vol`, `calc_ibs`, `OptionsSnapshot`, `Technical`
   extension + tests. (Independent, low risk.)
2. `RegimeEngine` + `EtfRegimeStrategy` + tests.
3. CLI + skill (usable end-to-end for advisory even before step 4).
4. `OptionsBacktester` + BS pricer + tests. (Largest piece.)
5. Wire into step1–step4 validation; run the permutation gate before trusting any
   parameter choice. Tuning after seeing permutation results = separate cycle
   (`strategy_validation_plan.md`).
---

## Addendum (2026-12-22): CSPs replaced by put credit spreads

**Decision:** the short-premium sleeve now sells **put credit spreads**
(short put at the regime's σ-band strike, long put `pcs_width_sigma` = 0.5
below) instead of cash-secured puts. Implemented per
`.agents/plans/etf_regime_pcs_plan.md`; evidence in
`src/strategy/notebooks/spy_exploration.ipynb` §5 (SPY $100k, 2021→2026:
premium sleeve +$41.2k vs +$1.9k; ITM tail capped at width − credit).

**Rationale:**
1. *Contract size:* at $100k on SPY, one −2.0σ CSP needs ~$67k strike
   collateral (one contract, no scaling); a −2.0σ/−2.5σ spread margins at
   ~$1.5–2.1k (max loss) → ~10 contracts per sleeve allocation.
2. *Capped tail:* ITM expiry settles in cash at width − credit instead of
   assigning into full-notional shares during dislocations.

**Consequences (approved 2026-12-22):**
- The regime table's "hold + **take assignment**" rows are removed: spreads
  never assign, so **dip-cash staging (30/70) is the only share-
  accumulation mechanism**.
- Config vocabulary renamed `csp_*` → `pcs_*`; new `pcs_width_sigma`;
  structure tag `"put_credit_spread"`; outcome tags add `expired_itm` /
  `expired_itm_capped` (remove `assigned` for the short-put sleeve).
- Backtester: max-loss margin reserved at entry (pre-funds settlement),
  OTM-only entries, trade ledger gains `long_strike`/`width`/`margin`
  columns (invariant `pl >= -margin`).
- Known interaction: default `roll_dte=21` exceeds every DTE window, so
  spreads roll before expiry; capped settlements are exercised with
  `roll_dte=0` (deep-crash tests).
- `src/strategy/drift/` (separate SPYM advisory engine, own CSP sleeve) is
  explicitly out of scope — follow-up.
