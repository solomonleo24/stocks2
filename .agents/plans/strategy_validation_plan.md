# Strategy Validation Plan — Permutation Testing + Out-of-Sample Split

## Problem Statement

The regression bands config (v5: log bands, −2.5σ entry, EMA + trend gates,
half-TP @ +2σ) was tuned on 2007–2024 data, and every historical comparison
rests on 1–3 trades per ticker — statistically meaningless. Build a validation
harness that (1) permutation-tests the training era against block-bootstrap
nulls to determine whether the indicator picks up signal or noise, and
(2) runs the config **frozen** on 2025→present with per-step walk-forward
refits to test generalization / overfitting. Primary metric is **profit
factor**, not Sharpe (which is distorted by the strategy's high cash
exposure, per findings §5.7).

## Related

- `.agents/plans/backtest_strategy_findings.md` — v1→v5 evolution; open item
  §7.1 (validation split) is what this plan implements.
- `.agents/plans/trade_desk_agent_plan.md` — consumes validation verdicts;
  forward-projection outputs feed its `quant_node` probability estimates.
- Engine: `src/backtest/engine.py::run_backtest(strategy, data) →
  BacktestResult` — consumed as-is; **no changes to `src/signals/` or
  `src/backtest/` strategy/engine internals** (one eval-window slicing
  option noted below).

## Design Decisions (resolved during planning)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Primary metric | **Profit factor** `gross profit / gross abs(loss)`; Sharpe demoted to secondary | Design owner direction; PF is exposure-invariant and reads as dollars-back-per-dollar-lost. Undefined at 1–3 trades → **pool trades across the universe** for hypothesis tests |
| Secondary metrics | max drawdown, per-trade expectancy, trade count | PF alone can be gamed by one outlier winner; require PF p-value confirmed by non-worse DD/expectancy |
| Training set | **2007-01-01 → 2024-12-31**, all 8 DB tickers (AAPL, ADBE, AMD, AMZN, GOOGL, MCD, MSFT, NVDA) | σ values were set on this era → the permutation test directly answers "did we fit noise?" |
| Validation set | **2025-01-01 → present** (~1 year), same tickers, frozen training config | Generalization test: thresholds frozen from training; only the walk-forward refit (regression/σ/EMA on data ≤ t−1) continues per step, per existing engine contract |
| Null construction | **Block bootstrap of daily log returns**, block size 20 trading days, resampled from the 2007–2024 pool (contains 2008 GFC + 2020 crash — null must contain real crisis structure) | Preserves vol-clustering and short-term autocorrelation; a calm-regime-only null would strawman the test |
| Null variants | (1) **drift-preserving** (resample as-is); (2) **zero-drift** (mean-subtracted returns) | Variant 1: "beats random paths with same drift?" Variant 2 (the honest one): "is there timing/selection skill beyond riding everyone's drift?" Both reported |
| Permutation runs | N = 300 paths per ticker per variant (reduce to 100 for exploratory sweeps; full N only for verdicts); fixed seeds; multiprocessing | Findings §5.7 discipline; measured single-run cost first (v5 refits ~2,500 bars) |
| Synthetic OHLC | `Open = prev close` (no gap); `High/Low = close × (1 ± ε·σ_intraday)` bracketing the close | Fills use next-day open — sloppy synthesis leaks fake edge. Unit-tested invariants (High ≥ max(Open,Close), Low ≤ min(Open,Close)) |
| Validation eval window | Trades counted only from 2025-01-01; regression windows may (and must) use pre-2025 history for warmup | Standard OOS protocol: the strategy sees history it was trained on the *shape* of, but no 2025+ information influenced thresholds |
| Validation permutation | Same block-bootstrap nulls (training pool), but metric measured on a **random 1-year segment** of each null path vs. the real 2025→present segment | Establishes whether recent-regime performance is distinguishable from any 1-year window of noise |
| Validation sample caveat | ~1 year will likely yield 0–3 trades: report **every trade individually** (forensics), treat as sanity check, never as confirmation | Honesty per findings §5.7; a no-trade validation window is "inconclusive," not "pass" |
| Generalization criteria (pre-registered) | PASS: validation PF ≥ 1.0 AND no validation trade worse than training-era MAE AND max DD within 1.2× training max DD. INCONCLUSIVE: zero validation trades. FAIL: PF < 1.0 or DD breach | Decided before seeing results — the overfitting guard |
| Compute | Benchmark one backtest first; run permutations as background job (`nohup`, log to /tmp) per `scripts/backtest_matrix.py` pattern | Multi-hour budget acceptable |

## Unit Operations

| # | Block | Input Type | Output Type | Description |
|---|-------|-----------|-------------|-------------|
| 1 | `load_ohlcv` *(existing data layer)* | ticker, start, end | `pd.DataFrame` OHLCV | Via `src/backtest/data.py` / `technical_storage`; slices: training 2007–2024, validation 2007→present (eval from 2025) |
| 2 | `block_bootstrap_paths` *(new, `src/validation/permutation.py`)* | returns array, N, block_size, seed, drift_mode | `list[np.ndarray]` synthetic close paths | Block resample of daily log returns; drift-preserving or zero-drift; cumulative-sum back to prices |
| 3 | `synthesize_ohlcv` *(new)* | synthetic close path, intraday vol estimate | `pd.DataFrame` OHLCV | Open=prev close; High/Low bracket with ε noise; invariant-tested |
| 4 | `run_observed` *(new, `src/validation/permutation.py`)* | strategy config, OHLCV frame, eval window | `ObservedMetrics` (pooled PF, per-ticker PF, DD, expectancy, trades) | Identical engine + frozen v5 config on real data; single source of the "observed" numbers |
| 5 | `run_null_batch` *(new)* | strategy factory, N synthetic frames, ticker | `NullMetrics` distribution | N × `run_backtest` on synthetic frames via multiprocessing; per-path PF/DD/expectancy; seeded & resumable |
| 6 | `permutation_pvalue` *(new)* | observed metric, null distribution | p-value + percentile rank | One-sided: fraction of null paths with PF ≥ observed; same for DD/expectancy as guards |
| 7 | `segment_metrics` *(new)* | null path equity/trades, segment length (1y) | segment-level PF | Random 1-year segments of null paths → null distribution for validation-window comparison |
| 8 | `validation_run` *(new, `src/validation/forward.py`)* | frozen config, OHLCV 2007→present | `ValidationReport` | Walk-forward with frozen σ thresholds; trades filtered to eval_start=2025-01-01; **per-trade forensics table** (entry date/price, exit, P&L, holding period, gate states) |
| 9 | `generalization_verdict` *(new)* | training metrics, validation report | PASS / INCONCLUSIVE / FAIL + reasons | Applies pre-registered criteria above; writes rationale |
| 10 | `validate_strategy` CLI *(new, `scripts/validate_strategy.py`)* | `--mode train-permutation \| validate \| all`, `--tickers`, `--n-paths` | results CSV in `results/` + console report | Mirrors `backtest_matrix.py` UX; background-friendly (TQDM_DISABLE, nohup pattern) |
| 11 | Results artifacts *(new)* | — | `results/validation_<ts>.csv`, notebook section | Null histograms + observed-vs-null plots; p-value table; verdict block. Notebook section in `src/signals/notebooks/regression_bands.ipynb` |

## Flowchart Block Diagram

```
        ┌───────────────────────────────────────────────────────┐
        │ technical_data (SQLite)                                │
        │  TRAIN: 2007-01-01 → 2024-12-31   (σ tuning era)      │
        │  VALID: 2007 → present, eval from 2025-01-01          │
        └──────────────┬────────────────────────┬───────────────┘
                       │ OHLCV frames           │ frozen v5 config
                       ▼                        │ (−2.5σ, +2σ TP,
        ┌──────────────────────────┐            │  EMA+trend gates,
        │ 4 run_observed           │            │  vol-target 15%)
        │  real backtest, train era│            ▼
        │  → ObservedMetrics       │  ┌────────────────────────┐
        │  (pooled PF primary)     │  │ strategy factory       │
        └──────────────┬───────────┘  └───────────┬────────────┘
                       │                          │
   ┌───────────────────▼──────────────────────────▼──────────────┐
   │ A. TRAIN-PERIOD PERMUTATION TEST                            │
   │                                                             │
   │  2 block_bootstrap_paths (from 2007–2024 pool, 20d blocks): │
   │    · drift-preserving        · zero-drift (μ=0)             │
   │            │ N=300 each, seeded          │                   │
   │            ▼                                            │   │
   │  3 synthesize_ohlcv (Open=prev close, High/Low bracket)     │
   │            │                                                    │
   │            ▼  N synthetic OHLCV frames                          │
   │  5 run_null_batch ── run_backtest (existing, untouched)        │
   │            │ multiprocessing, per-path PF / DD / expectancy    │
   │            ▼                                                    │
   │  6 permutation_pvalue: P(null PF ≥ observed PF)               │
   │    guards: DD non-worse, expectancy non-negative              │
   └──────────────┬──────────────────────────────────────────────┘
                  │ verdict: signal vs. noise (p-value, histograms)
                  ▼
   ┌──────────────────────────────────────────────────────────────┐
   │ B. OUT-OF-SAMPLE VALIDATION (2025 → present)                 │
   │                                                              │
   │  8 validation_run: frozen thresholds, per-step walk-forward  │
   │    refit on data ≤ t−1 (engine contract, unchanged);         │
   │    trades counted only from 2025-01-01;                      │
   │    per-trade forensics table (every trade listed)            │
   │            │                                                  │
   │            ▼                                                  │
   │  7 segment_metrics: random 1y segments of null paths ──►     │
   │    null distribution for a 1-year window; observed validation│
   │    segment compared against it                                │
   │            │                                                  │
   │            ▼                                                  │
   │  9 generalization_verdict (pre-registered):                   │
   │    PASS  = PF ≥ 1.0 AND no trade worse than training MAE     │
   │            AND DD ≤ 1.2× training max DD                     │
   │    INCONCLUSIVE = zero validation trades                     │
   │    FAIL  = PF < 1.0 or DD breach                             │
   └──────────────┬───────────────────────────────────────────────┘
                  ▼
   ┌──────────────────────────────────────────────────────────────┐
   │ 10/11 artifacts: results/validation_<ts>.csv, null           │
   │ histograms, p-value table, verdict block                     │
   │   → informs σ config acceptance / re-tuning                  │
   │   → forward-projection probabilities feed trade_desk         │
   │     quant_node (cross-check vs. setup_library base rates)    │
   └──────────────────────────────────────────────────────────────┘
```

## File Layout

```
src/validation/
├── __init__.py
├── permutation.py    # blocks 2–7: bootstrap, OHLC synthesis, null batches,
│                     #   p-values, segment metrics
├── forward.py        # block 8–9: validation run + forensics + verdict
└── report.py         # artifact assembly (CSV, tables, plot data)

scripts/
└── validate_strategy.py   # block 10: CLI (--mode, --tickers, --n-paths,
                           #   --seed, --block-size)

results/
└── validation_<ts>.csv    # block 11 (+ notebook section for plots)

tests/test_validation/
├── test_bootstrap.py      # block marginals preserved; zero-drift mean≈0;
│                          #   seed reproducibility
├── test_ohlcv_synth.py    # High/Low invariants; Open=prev close; no NaN
├── test_metrics.py        # PF/expectancy/DD math on hand-computed fixtures
└── test_verdict.py        # PASS/INCONCLUSIVE/FAIL logic incl. zero-trade case
```

## Execution Protocol

1. **Benchmark** one v5 backtest (time it) → choose N and worker count.
2. **Train-permutation** (A): observed on 2007–2024 vs. both null variants,
   both eras' tickers pooled. Background job; log to `/tmp/validate.log`.
3. **Inspect** before proceeding: if train-era p-value is already ≥ 0.10 on
   the zero-drift null, **stop and re-think the config** — running OOS
   validation on a noise-fit config wastes the window.
4. **Validation** (B): frozen config, 2025→present, full trade forensics.
5. **Verdict + artifacts**; record outcome in the findings doc's decision
   log. Only a PASS config gets wired into `trade_desk`.

## Out of Scope

- Re-tuning σ values (this plan *tests* the current σ set; re-tuning follows
  from the verdict, as a separate step with its own permutation gate).
- The Monte-Carlo forward *projection* generator (future paths from today) —
  deferred; block 7's segment-null is the validation-window permutation.
  The projection itself remains a trade_desk feeder when built.
- New strategy variants / window sweeps (window sensitivity already covered
  in findings §4.3 as a plateau).
- Changes to `src/signals/` or `src/backtest/` internals (harness consumes
  public APIs only; eval-window filtering is post-processing of trades).

## Open Items

- Block size 20d: confirm or sweep 10/20/40 as robustness check (cheap once
  harness exists).
- Whether zero-drift or drift-preserving null is the *gating* null for the
  PASS criterion (proposal: zero-drift gates, drift-preserving informs).
- Universe: keep the 8 DB tickers, or add the survivorship-corrected names
  from the earlier discussion (would also strengthen pooled PF sample size).
- Eval-window filtering: post-process `BacktestResult.trades` by date
  (zero engine change) vs. add `eval_start` kwarg to `run_backtest`
  (cleaner, small change) — decide at implementation.