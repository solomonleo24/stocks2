# Regime-Routed Signal Backtest Plan

## Problem statement

Two ML signal predictors exist — the dip track (frozen artifact
`data/models/barrier_logreg_v1.pkl`) and the momentum-continuation track
(phase-9 winner hyperparameters frozen but no fitted model persisted) — plus a
ready daily-close regime classifier (`src/sandbox/regime/`, four regimes). This
plan routes both predictors' signals through the regime classifier and backtests
each on **SPY daily closes over the TEST window only (signal dates
2024-01-01 → 2025-12-31)**, answering: *in which regime does each predictor's
daily exposure earn its Sharpe?* Buy-and-hold SPY is the baseline in every
bucket. The first question is specifically "what regime does momentum work in
best."

Locked decisions with the user:
- Mean-reversion predictor = `barrier_logreg_v1` as-is; ENTER rule q60 (locked,
  from `scripts/backtest_ml_verdict.py`). No refit.
- Momentum scorer must be **frozen before any test read**: refit phase-9 winner
  params on panel TRAIN rows only (see Freeze stage), persist to disk + manifest.
- Metrics reported **per day (daily-exposure level)**, all **four** regimes
  reported including sparse ones.
- Evaluation set = SPY outside both models' training data; **2026 rows dropped
  at frame level everywhere** — panels, replay legs, regime walk, closes.

## Unit operations

| # | Block | Location | Input | Output | Transform |
|---|-------|----------|-------|--------|-----------|
| 1 | **FreezeStage — momentum scorer fit** | `experiments/regime_signal_read.py --stage freeze` (new) or dedicated script under `scripts/` | Phase-9 panel cache (`.agents/cache/panel_phase9_mom.pkl`) frame+splits; winner params from `.agents/scratch/phase9_mom_grid_results.json`; `src.ml_momentum.build_momentum_dataset` feature recipe | `data/models/momentum_clf_v1.pkl` + `data/models/momentum_clf_v1_manifest.json` | Rebuild the identical clf+reg heads as phase-9 grid with winner hyperparameters, fit on panel TRAIN rows ONLY (purged ≤ 2023-12-31); assert zero SPY rows and no row whose t_exit crosses into TEST; persist artifact + manifest (params, fit span, n_rows, universe tickers). Deterministic seed recorded. |
| 2 | **DipScorer** | reuse of `scripts/backtest_ml_verdict.py` scoring path (import, not copy) | `barrier_logreg_v1.pkl`, q60 quantile threshold, SPY feature pipeline (`spy_feature_frame` cache / `feature_frame`) | dated BUY list for SPY: `{date, weight}` for signal dates in 2024–25 | Score each candidate day with the frozen artifact; ENTER when raw score ≥ TRAIN-OOF q60; drop every row outside [TEST_START, TEST_END]; keep only days after warmup. |
| 3 | **MomentumScorer** | new thin wrapper next to FreezeStage module | `momentum_clf_v1.pkl`; SPY daily bars (offline cache); `src.ml_momentum.build_momentum_dataset("SPY")` | dated BUY list for SPY, same schema as DipScorer | Build momentum candidate rows from SPY bars via the shared selection rules, score with the frozen clf/reg heads, apply the track's locked firing rule as selected during phase-9 freeze (recorded in manifest), window-filter to 2024–25. |
| 4 | **ReplayEngine** | new function reusing direct-return-replay conventions of `backtest_ml_verdict.py` | BUY lists from #2/#3 + SPY close series; inverse-vol sizing constants (RV_WINDOW=63, TARGET_VOL=0.20) per existing convention | Daily exposure return legs: `dip`, `momentum`, `combined` — pandas Series aligned on trading dates | Fractional-share direct returns; position held through end per iter-23 hold-through-end finding; entry at signal-day close semantics EXCEPT no same-bar fill within a bucket join (exposure applies from the bar after decision where sizing requires it — follow replay script exactly, noted in output manifest). Legs are flat (no exposure) outside BUY spans. |
| 5 | **RegimeWalk** | `src/sandbox/regime/` (existing package) | Full-history SPY daily closes (`benchmarks.pkl`) | `Series[date → Regime]` for all bars ≥ 200-bar warmup, read only through 2025-12-31 | Per-bar features via `features.py` → `RegimeClassifier.decide` rule table (BEAR / PULLBACK / DRIFT_UP / SIDEWAYS); default config thresholds untouched. |
| 6 | **BucketJoiner + Metrics** | same new module as #4/#5 glue | Legs (#4) joined with regime map (#5) on date index; buy-and-hold leg = raw SPY returns over identical dates | Per-regime metrics table: n_days, annualized Sharpe, total return, max drawdown, hit rate — one row-set per leg × regime (all four regimes always reported), plus an "ALL" row set and the B&H comparator rows | Groupby regime bucket: strategy daily-return stream restricted to that bucket, annualize Sharpe √252; compute the SAME stats for B&H on those exact days so each bucket carries a matched baseline. Sparse buckets flagged by `n_days` (no suppression). |
| 7 | **ReportWriter** | same module | Metrics frame + run manifest (frozen model hashes, windows, seeds, ENTER rules) | `data/sandbox_reports/regime_signal_read_<stamp>/{summary.csv, summary.md, equity_curves.png}` | Markdown tables per signal track (dip / momentum / combined): all 4 regimes + ALL, vs B&H per bucket; explicit statement of evaluation window and frozen-artifact provenance. Single frozen read — this script runs once after freeze stage is logged. |

## Flowchart

```mermaid
flowchart TB
    A[("SPY daily closes<br/>benchmarks.pkl cache")]

    subgraph FREEZE ["Stage 1 — Freeze (TRAIN-only ≤ 2023-12-31)"]
        M1[("barrier_logreg_v1.pkl<br/>already frozen — untouched")]
        W[".agents/scratch/phase9_mom_grid_results.json<br/>winner_clf / winner_reg params"]
        P[".agents/cache/panel_phase9_mom.pkl<br/>frame + splits (27-ticker panel)"]
        RF["Refit clf+reg heads,<br/>src.ml_momentum feature recipe,<br/>TRAIN rows only · seed recorded"]
        M3[/"momentum_clf_v1.pkl<br/>+ manifest json"/]
        W --> RF
        P --> RF
        RF --> M3
    end

    subgraph SCORE ["Stage 2 — Score SPY over TEST only (2024-01-01..2025-12-31)"]
        D1["DipScorer:<br/>feature_frame(SPY bars)<br/>→ logreg score ≥ q60 ENTER"]
        D2["MomentumScorer:<br/>build_momentum_dataset('SPY')<br/>→ frozen momentum_clf_v1 fires"]
    end
    A --> D1
    M1 --> D1
    A --> D2
    M3 --> D2
    D1 & D2 --> |"BUY lists {date, weight}"| R

    R["ReplayEngine:<br/>direct-return legs, inverse-vol sizing,<br/>flat outside BUY spans,<br/>2026 dropped at frame level"]
    A --> R
    R --> E[("daily return legs:<br/>dip · momentum · combined")]

    FW["RegimeWalk:<br/>features.py + RegimeClassifier<br/>on full SPY history,<br/>read through 2025-12-31"]
    A --> FW
    FW --> G[("Series[date → regime]<br/>(all four regimes kept)")]

    E & G & BH["Buy-and-hold SPY leg<br/>same window/dates"] --> J["BucketJoiner + Metrics:<br/>per regime: n_days · Sharpe √252 ·<br/>total ret · maxDD · hit rate,<br/>B&H matched per bucket, sparse flagged"]
    J --> K(["data/sandbox_reports/regime_signal_read_&lt;stamp&gt;/<br/>summary.csv · summary.md · equity_curves.png"])
```

## Protocol notes (leak discipline carried from phases 8–9)

1. **Single frozen read.** Stage freeze is logged and committed first; the score/replay/read stages run once afterwards and their output is never used to choose anything. Any follow-up tuning opens a new multiplicity ledger entry.
2. **Purging inherited:** panel splits come pre-purged (`multi_panel._make_splits`); TEST rows crossing into 2026 already excluded upstream — the 2024–25 window bound is asserted again in code on every frame that enters replay or metrics.
3. **Zero edge claims** attach to this read per hunt protocol; it answers "which regime does each signal earn its Sharpe in," descriptive by design.
4. Momentum scorer trains on the phase-9 universe (SPY excluded), scored on SPY as an unseen name — manifest records tickers for auditability. If momentum candidate density on SPY is too thin for per-regime Sharpe (few hundred bars/bucket), the report flags it rather than reading noise.

## Out of scope

- Any other ticker (this pass is SPY-only per directive).
- New firing rules, thresholds, or sizing sweeps — locked conventions reused verbatim.
- Wiring either predictor into live verdict/promotion paths.
- The side question of PULLBACK bucket merging (moot: all four regimes reported).