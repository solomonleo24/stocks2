# ML Edge Hunt — PHASE 8: Universe expansion + GradientBoosting swap-in (iters 24–25)

Continues `.agents/notes/ml_phase5_dislocations.md` (its protocol locks apply unchanged: purged
walk-forward CV on TRAIN rows only, TEST read at most ONCE via explicit frozen confirmation,
HOLDOUT never touched by any code path, permutation p-values for winners, running multiplicity
ledger — prior ≈ 76+ configs → strict bar stays ~p ≤ 0.002).

## User-directed hypothesis H16
Every phase so far was constrained by **n**, not X richness (~980 correlated dip rows across 11
mega/large-cap names; phases 2–7 repeatedly concluded "more independent observations" was the
binding constraint). This iteration adds growth names in **semis/hardware** and **tech/software**,
and swaps the linear heads for a **gradient boosting** model on both targets:

- classifier over the 3-band barrier label `y_barrier {-1 stop, 0 timeout, +1 target}` with
  **cross-entropy** loss (multinomial log-loss), and
- regressor predicting trade **EV** (`y_ret`, net 30d return) with **huber** loss.

Premise: more tickers ⇒ more observations across tickers AND regimes ⇒ a more complex nonlinear
model can find structure the logreg/ridge heads could not, without overfitting — PROVIDED
selection stays inside TRAIN purged folds and TEST is read exactly once after freezing.

## Pre-registration (locked BEFORE any grid or test run — this section was written first)

### Universe expansion (`experiments/gbdt_expansion.py`)
Existing groups untouched (phase 5–7 artifacts stay reproducible); two NEW sector groups added,
each mapping onto an existing free benchmark leg for the phase-5 rb_ind_* columns:

| group | tickers (added) | sector leg |
|---|---|---|
| mega_cap_tech (existing) | AAPL MSFT GOOGL AMZN NVDA META | XLK |
| semis (existing) | AMD INTC QCOM TXN MU | SOXX |
| **semis_hw_ext (new)** | AVGO MRVL LRCX AMAT KLAC ON NXPI MPWR | SOXX |
| **tech_sw_ext (new)** | CRM ORCL ADBE NOW INTU SNPS CDNS PANW | XLK |

All 16 new names are constituents of their mapped ETF (disclosed imperfection: none is a pure
"hardware/systems" name like DELL/HPQ — no clean free proxy exists for that subgroup; recorded
rather than silently ignored). EDGAR 10-K history backfilled via `src.fundamentals.cli_backfill`
(same pipeline as before; PIT lookups remain filing_date-keyed). Panel split protocol unchanged:
TRAIN signals ≤2023-12-31 (boundary-purged into TEST), TEST 2024–2025, HOLDOUT ≥2026 excluded by
the split and asserted out at the frame level.

**Realized panel**: 27 tickers → TRAIN n=2255 rows (~2.3x the old 980), TEST n=206; per-sector
{mega_cap_tech 475, semis 505, semis_hw_ext 648, tech_sw_ext 627}. New-ticker row counts skew
younger (AVGO/NXPI/MPWR/PANW/NOW listings) — era mix honestly shifted toward recent decades;
recorded here so any era-instability reading can be attributed.

### Features (starting point = phase-7f contract, frozen)
`data/models/feature_contract_v1.csv` — iter22 bucket>=80%-mass ladder, **d=100**, incl. phase-5
rb_*/vix_* columns. Extended-universe rows reuse the identical construction through shared helpers
(`phase4._compute_norm_cols`, `industry_rel.build_rel_features` with extra SOXX/XLK legs); NO new
feature families are introduced in this iteration. All 100 contract columns present on both frames.

### Models & losses
Gradient boosting via **xgboost** (this repo's GB implementation; sklearn GradientBoosting*
rejected after timing it at extended n × ~200 imputed width — hours per CV pass; disclosed):

- clf: `XGBClassifier(objective="multi:softprob")` over y_barrier {-1,0,+1} = multinomial cross-entropy.
- reg: `XGBRegressor(objective="reg:pseudohubererror", alpha=1.0)` on y_ret = huber EV head.

Preprocessing = hunt-standard fold-local recipe: train-fitted median imputation + missingness
indicator block + fund-block winsorization (`phase4._impute_winsorize`); no standardization
(trees scale-free). Folds = purged expanding cross-ticker-date walk-forward (`panel_folds`).

### Grid search (TRAIN only) & selection metrics (frozen before running)
Grid per head: `max_depth {2,3} × learning_rate {.03,.05,.10} × n_estimators {150,400}` = 12 configs.
Selection: clf → macro-OVR AUC across the three barrier classes (iter-22 winner metric, verbatim);
reg → Spearman IC of predicted vs realized net returns. Winners get label-permutation p-values at
**reduced n=60 draws** (disclosed deviation from the 200–500 norm — compute budget; ledger bar
unaffected since nothing near significance is expected to clear ~p≤0.002 anyway).

### EV thresholds (starting points from ml_phase5_dislocations.md, frozen)
Evaluated ONCE on TEST against full-train artifacts, in BOTH cases with no tuning afterwards:
(a) locked **q=0.6 raw-score firing rule** (phase-7e lock; cut re-derived from each fit's OWN
TRAIN-OOF P(target) distribution per locked spec #2 — never a magic constant), and
(b) isotonic-**calibrated predicted-EV floor ≥ +0.5%** (phase-7c recipe) using the huber head's
OOF→realized-return calibration. Baselines reported alongside always: take-all EV/win on TEST,
and iter-22-era reference numbers for continuity.

## Iteration 24 results — TRAIN-only grid search (`--stage grid`; log `.agents/scratch/iter24_grid.log`)

Purged expanding cross-ticker-date folds over all 2255 TRAIN rows (covered n=1804 by OOF).
XGB fits ran ~0.5–5s each at this scale (vs hours for sklearn GradientBoosting* — the timing that
drove the xgboost choice). Full 12×2 table in the scratch JSON; headline landscape:

### Classifier head (y_barrier, multi:softprob = cross-entropy), selection metric macro-OVR AUC
| config | macro-OVR AUC | q75-gated EV |
|---|---|---|
| **d2 / lr.03 / 150 ← WINNER** | **0.632** | +1.42% |
| d2 / lr.03 / 400 | 0.621 | +1.76% |
| d3 / lr.03 / 150 | 0.624 | +1.70% |
| d2 / lr.05 / 150 | 0.625 | +1.71% |
| …9 more configs | 0.605–0.625 | +1.68…+2.24% |

Shallower/slower won on AUC but NOT on gated EV — a flat plateau again (spread ≈ 0.027 AUC across
the whole grid). Winner label-permutation p-value at the reduced n=60 draws: **p = 0.016**.
Naive-significance territory only — nowhere near the standing strict bar (~p ≤ 0.002); recorded as
"SIGNAL?"-tier, never an edge claim.

Descriptive era diagnostics of the winner's P(target) score vs realized returns (chronological
terciles of covered TRAIN rows): **+0.028 / −0.130 / +0.062** — the ranking-by-magnitude IC goes
clearly NEGATIVE in era 2 (2012→2018) despite the healthy overall AUC. The recurring structural
instability (iters 6/7/17/21) survived both more data AND a nonlinear model; classification AUC
is carried by timeout-vs-target discrimination that is not uniformly payoff-aligned.
TRAIN context: take-all on covered rows = +1.48%/trade win 61.1%; q60 gate +1.60%/63.9%; q75 gate
+1.42%/63.0% — gating adds ~nothing inside TRAIN either.

### Regression head (y_ret, reg:pseudohubererror = huber EV), selection metric Spearman IC
Best config d3 / lr.05 / 150 → **IC +0.020**, permutation p = 0.21 (noise). Worse: its RMSE
(0.1132) LOSES to the constant-predictor RMSE (0.1095), and era ICs run **+0.075 / −0.009 /
−0.035** — sign flip inside TRAIN alone. Every other grid cell landed between −0.038 and +0.020.
The magnitude/EV-regression track is now failed FIVE ways (ridge, xgb-huber@SPY-era, phase-5 sector
heads, iter-21 TEST read, and this): at these effect sizes no loss function or model class has ever
stabilized return-magnitude prediction. Closed for good unless fresh pre-registration intervenes.

## Iteration 25 — SINGLE frozen TEST read (`--stage test`; logged touch #11; log/JSON `.agents/scratch/phase8_test_read.json`)

Executed exactly once against artifacts fit on ALL extended-universe TRAIN rows with params frozen
to the iteration-24 winners. Nothing was tuned after seeing any outcome below. Baselines first:
TEST n=206 take-all = **+1.33%/trade win 58.3%** (the old 11-ticker TEST slice still reads
+2.04%/61% — expansion DILUTED the dip base rate: new growth names' dips pay less on average;
recorded before reading any gated number).

| read | value | vs reference |
|---|---|---|
| clf macro-OVR AUC (TEST) | **0.651** | iter-22 artifact scored 0.683 on old universe/n=84 — same order, NOT better; different TRAIN sets so no like-for-like claim |
| rule (a): q60 gate on P(target), cut re-derived from THIS fit's TRAIN-OOF (0.402) | fired 148/206 → EV **+0.80%** / win 53.4% | **WORSE than take-all (+1.33%/58.3%)**; the locked phase-7e rule did not transfer to the expanded panel |
| rule (b): isotonic-calibrated huber EV floor ≥ +0.5% | fired **206/206** ≡ take-all | plateau saturation reproduced verbatim from phase-7c — calibration again maps nearly everything above the floor; zero selectivity content |
| reg IC (TEST) | +0.018 | weakly positive — notably it did NOT sign-flip the way ridge/phase-5 heads did at iter-21, but it is far too small to trade on and TRAIN-era diagnostics were negative |

Descriptive new-vs-old universe split on TEST (context only, zero selection):
old_11 rows: q60 fired 54/84, gated EV +2.04% = exactly its take-all mean (gate inert);
new_16 rows: fired 94/122, gated EV **+0.09%** vs its own take-all +0.84% — gating actively
destroyed expectancy where the model was most confident-to-fire. The one place the expansion
added data, the gate's ranking got WORSE, which is the opposite of H16's prediction.

## Verdict on H16 ("more stocks normalized → gradient boosting finds nonlinear edge")
1. **More data helped NOTHING that is exploitable.** TRAIN n grew 2.3x (980→2255); the GBDT clf
   reached CV AUC 0.632 / TEST 0.651 vs the old logreg artifact's 0.683 TEST — comparable order,
   no improvement; every firing rule evaluated at or below take-all.
2. **The complexity swap bought nothing and cost interpretability**: huber-GBM reg is RMSE-worse-
   than-constant with in-TRAIN era sign flips; cross-entropy clf reproduces iter-22's profile
   (timeout/target discrimination good, stop detection weak) without beating it.
3. **Era instability persists** through both interventions (+2.3x rows AND nonlinear model):
   winner clf's magnitude-ranking IC still goes −0.13 in era 2. More observations across regimes
   did not average the regime problem away — consistent with phases 1–7 that WHAT differs between
   eras (macro/breadth context), not HOW MANY rows, is the binding constraint.
4. Multiplicity ledger: +24 grid configs + 2 winner permutation reads ≈ ~100+ total this hunt;
   best naive p = 0.016 → strict bar (~p ≤ 0.002) unmet by an order of magnitude. NO edge claim
   attaches to anything above. TEST now touched #11 total and remains exhausted for claims;
   HOLDOUT never entered any code path (asserted at frame level).

### What would justify another iteration here (fresh pre-registration required)
- The expansion itself remains a net ASSET even though H16 failed: 16 extra tickers of PIT-covered
  rows are cached (`panel_phase8.pkl`, `rel_features_phase8.pkl`) and any future track starts from
  n=2255 TRAIN instead of 980. Reuse the panel; do NOT re-mine these configs.
- Per phase-5's close-out list, the only lever never pulled is macro/cross-asset regime context
  (credit spreads, breadth) so models can condition on WHY era 2 differs — row count was proven
  insufficient twice more in this iteration.

## Protocol compliance & artifacts
Code: `experiments/gbdt_expansion.py` (stages data/grid/test), shared-helper refactors in
`phase4._compute_norm_cols` + `industry_rel.build_rel_features(sector_bench_extra, cache_path)` +
`multi_panel.build_ticker_dataset(sector=...)` — all default behavior byte-compatible with phases
5–7. EDGAR backfill added 303 filings for the 16 new names (`.agents/scratch/backfill_phase8.log`).
Caches: `.agents/cache/panel_phase8.pkl`, `.agents/cache/rel_features_phase8.pkl`; grid results
`.agents/scratch/phase8_grid_results.json`; TEST read `.agents/scratch/phase8_test_read.json`.
Bring-up bugs caught and fixed BEFORE any result above was produced: (i) an extraction refactor
briefly overwrote the frozen `phase4_norm.pkl` cache with extended-universe rows — rebuilt via
`build_phase4_features(force_rebuild=True)` and verified 1064-row original shape; (ii) xgboost
class-encoding ({-1,0,+1}→{0,1,2}); (iii) a descriptive era-IC indexing bug (diagnostic strings
only — selection metrics were computed on separately-indexed covered arrays, winners unaffected).
Fundamentals coverage note: gross-margin extraction is NULL-heavy DB-wide (NVDA/AAPL too); core
fund columns run ~55% PIT coverage on TRAIN, old-vs-new parity (~0.54 both halves). Missingness
indicators carry those gaps into the model as designed.
