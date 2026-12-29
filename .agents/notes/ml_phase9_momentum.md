# ML Edge Hunt — PHASE 9: Momentum-continuation indicator track (H17+, branch `ml-momentum`)

Continues `.agents/notes/ml_phase8_gbdt_expansion.md`. **All protocol locks carry over verbatim**: purged
walk-forward CV on TRAIN rows only, TEST read at most ONCE via explicit frozen confirmation (`--stage test`),
HOLDOUT (signal date ≥2026) never touched by any code path (asserted out at frame level), permutation
p-values for winners, running multiplicity ledger CARRIES OVER (~100+ configs from phases 1–8 → strict bar
stays ~p ≤ 0.002 for any edge claim). The momentum TEST slice is a NEW set of signal dates than the dip
track's exhausted TEST, but its single-read discipline applies within this track identically.

## User-directed goal (this session)
Current model = mean-reversion ML that fires on a DIP. Build an entirely separate MOMENTUM ML indicator
using mirror logic: find dislocations slightly ABOVE equilibrium and fire signals when the run will continue.
Up to 10 iterations, same loop as defined in `.agents/notes/ml_edge_iterations.md`:

> each iteration = hypothesis -> pre-registration locked BEFORE any run -> purged walk-forward CV on
> TRAIN -> result summary (+ permutation p-value for any winner) logged here and in scratch JSONs.

**Isolation contract**: new package `src/ml_momentum/` + runner `experiments/momentum_hunt.py`, both
separate files; the dip track (`src/signals/*`, `experiments/{multi_panel,phase4,fund_features,
industry_rel,gbdt_expansion}.py`) is imported READ-ONLY and unmodified. Shared-by-design pieces: feature
construction (`feature_frame`), label geometry (`build_labels`: entry t+1 open, vol-scaled U/L barriers,
H=40 default, net-of-cost y_ret — direction-agnostic, so momentum rows get IDENTICAL barrier semantics),
Dataset dataclass, splits/purging, fold-local impute+winsorize recipe, GBDT OOF engine, selection metrics.
Own caches only: `panel_phase9_mom.pkl`, `rel_features_phase9_mom.pkl`, `scratch/phase9_mom_*.json`.

## The mirror (frozen starting point — H17 pre-registration)
| | DIP track (existing) | MOMENTUM track (new) |
|---|---|---|
| stretch condition | z_20 < **−1.5** within last 5 bars ("deep pullback") | z_20 > **+1.5** within last 5 bars ("dislocation slightly above") |
| trigger bar | close > prior-day high = RECLAMATION from below | close > prior-day high = BREAKOUT extension / continuation confirm |
| bet | reversion back toward trend | run CONTINUES past the overextension |
| labels/features/splits/CV | frozen dip geometry | IDENTICAL inherited machinery |

Threshold magnitude +1.5 mirrors −1.5 exactly (same distance band from equilibrium); everything else is
inherited unchanged so cross-track reads stay honest. Universe = same 27 tickers as phase-8 (mega_cap_tech
+ semis + semis_hw_ext + tech_sw_ext), TRAIN ≤2023-12-31 boundary-purged, TEST 2024–2025, HOLDOUT ≥2026
asserted out. X schema = `data/models/feature_contract_v1.csv` contract via shared construction helpers —
no new feature families in this iteration; the track's ONLY structural novelty is row selection.

## Models & metrics (frozen before running; carried from phase-8 winners)
Both heads on both targets, xgboost per phase-8: clf `multi:softprob` over y_barrier {-1,0,+1} selected by
macro-OVR AUC; reg `reg:pseudohubererror` on y_ret selected by Spearman IC. Grid = phase-8 GRID verbatim
(12 configs/head). Winner permutation p at reduced n=60 draws (disclosed deviation; bar unaffected — nothing
near ~p≤0.002 expected to clear it casually). TEST evaluated ONCE after freeze with baselines first
(take-all EV/win on momentum rows), then rule (a) q60 gate with cut re-derived from THIS fit's own
TRAIN-OOF P(target) distribution and rule (b) isotonic-calibrated EV floor ≥ +0.5% (phase-7c recipe).

## Prior-knowledge guardrails (from phases 1–8 — do not relitigate without fresh pre-registration)
* Magnitude/EV regression has failed FIVE ways on dip rows (ridge, huber@SPY-era, sector heads, iter-21
  TEST, GBDT-huber). Treat the momentum reg head as DIAGNOSTIC unless it clears the strict bar cleanly.
* Era instability survived 2.3× more data AND nonlinear models → if momentum shows era sign-flips, that is
  structural, not a tuning problem.
* Gates plateau-saturated twice (q60/q75 vs take-all): report gated-vs-take-all ALWAYS, never gated-only.
* Selection metric ≠ trading metric: AUC carried by timeout-vs-target discrimination that was not uniformly
  payoff-aligned in phase 8. Watch `eras` diagnostics in every grid row.

## Iteration 9.0 — scaffolding + smoke validation (this session, no model claims)
Code landed on branch `ml-momentum`: `src/ml_momentum/{__init__,selection,dataset}.py`,
`experiments/momentum_hunt.py` (stages data/grid/test), this note. Smoke results (SPY full history,
yfinance max; descriptive only — ZERO selection content, TRAIN/TEST untouched by any of it):

* SPY raw candidate counts differ sharply by direction: **momentum 1,328 vs dip 591** signal-days over
  ~8.5k bars — upside dislocations are ~2.2× MORE frequent than dips on SPY's full history (bull drift).
  Consequence to verify at stage-data across the 27-name panel: momentum n may be LARGER per ticker but
  rows will cluster in run-extended regimes; era mix must be audited before any CV read.
* Cleaned single-ticker dataset parity check: 146 rows / 78 features after cleaning (dip track's SPY
  baseline was 140 rows / 78 features at H=30) — overlap suppression dominates both tracks equally, as designed.
* Label geometry identical by construction; SPY momentum take-all reads +1.01%/trade, win 66.4%, barrier
  mix {+1: 0.32, 0: 0.58, −1: 0.10} (H=40). Same order as dip's SPY base rates (+1.13%/68.9% at H=30) —
  i.e., BEFORE modeling, continuation-of-runs looks roughly as profitable per-trade as buying dips on SPY.
  This is a BASE RATE observation only; the bar remains "add value above take-all," per iteration-0 lesson.

### Panel build realized (`.agents/scratch/iter9mom_data.log`, audit `phase9_mom_data_audit.json`)
Full 27-name panel built in 27.5s; caches written to momentum-specific paths ONLY (`panel_phase9_mom.pkl`,
`rel_features_phase9_mom.pkl`) — frozen phase-5/7/8 artifacts untouched (verified: dip caches not opened
for write anywhere in the track).

| read | momentum (this track) | dip reference (phase 8) |
|---|---|---|
| panel rows | **3064** across 27 tickers (span 1994→2026 pre-split) | ~2461 (TRAIN+TEST) |
| TRAIN n / TEST n | **2353 / 199** | 2255 / 206 |
| TRAIN by sector | mega 509 · semis 482 · hw_ext 680 · sw_ext 682 | 475 / 505 / 648 / 627 |
| contract columns present | **100/100, zero missing** | same contract |
| PIT fundamentals coverage | 2356/3064 ≈ **77%** of rows have a filing ≤ signal date | ~55% on dip TRAIN |
| TRAIN take-all base rate | **+2.02%/trade, win 61.4%** | +1.48%/trade, 61.1% (covered) |
| TEST held aside (NOT read) | +2.42%/trade, win 62.3% — logged for reference only | +1.33%/trade, 58.3% |

Base-rate context (zero selection content, both sides descriptive): momentum continuations produced ~24%
more candidate rows than dips on the identical universe AND a HIGHER unconditional per-trade EV (+2.02 vs
+1.48 TRAIN). Direction of the asymmetry matches SPY-level smoke numbers (~2.2× more upside dislocations).
The higher base rate is exactly WHY the iteration-0 lesson applies with extra force here: any model must
beat "take every breakout" before it counts as adding value.

## Iteration 9.1 — TRAIN-only grid search (`--stage grid`; log `.agents/scratch/iter9mom_grid.log`)
Purged expanding cross-ticker-date folds over all 2353 TRAIN rows; identical recipe to phase-8's iter-24
(same GRID, same fold-local impute+winsorize, same selection metrics). XGB fits ~0.5–5s each as before.

### Classifier head (y_barrier multi:softprob; metric macro-OVR AUC) — headline landscape
| config | macro-OVR AUC | q75-gated EV |
|---|---|---|
| **d2 / lr.03 / 150 ← WINNER** | **0.6644** | +1.76% |
| d2 / lr.05 / 150 | 0.6589 | +2.13% |
| d3 / lr.03 / 150 | 0.6582 | +1.78% |
| …12 configs total | 0.631–0.664 | +1.58…+2.18% |

Winner label-permutation p at reduced n=60 draws: **p = 0.0164** — same "SIGNAL?" tier as the dip track's
iter-24 winner (p=0.016); an order of magnitude short of the carried-over strict bar (~p ≤ 0.002). The
flat-plateau signature reproduced verbatim (spread ≈ 0.033 AUC across the whole grid; shallower/slower won
on AUC but not on gated EV). Descriptive era ICs of the winner's P(target) score: **−0.052 / −0.139 /
+0.003** — the mid-era (2013→2018) collapse seen in EVERY prior phase survived into this track unchanged.
q75-gated EVs (+1.58…+2.18%) straddle the TRAIN take-all base rate (+2.02%) — gating adds ~nothing inside
TRAIN, exactly as it didn't for dips.

### Regression head (y_ret huber; metric Spearman IC)
Best config d3 / lr.10 / 400 → **IC +0.0083**, permutation p = 0.39 (noise). Every cell landed between
−0.018 and +0.008. Magnitude/EV regression has now failed a SIXTH way (dip: ridge, huber@SPY-era, sector
heads, iter-21 TEST, GBDT-huber; here: momentum GBDT-huber) — closed for good across BOTH tracks unless a
fresh pre-registration intervenes. One descriptive curiosity recorded without claiming anything: the reg
head's era pattern is roughly the MIRROR of the dip track's — positive only in era 2 (+0.09…+0.14 vs dip's
−0.13 mid-era), negative at both ends. If real beyond noise, that says the 2013–2018 regime paid
continuation-ranking and punished reversion-ranking on these names symmetrically — but perm p=0.39 means we
cannot believe it yet.

## Iteration 9.2 — SINGLE frozen TEST read (`--stage test`; this-track touch #1 of 1; log/JSON
`.agents/scratch/iter9mom_test.{log,json}`). Executed exactly once against full-train artifacts with
params frozen to the 9.1 winners; nothing tuned afterward.

Baselines first (always): TEST n=199 take-all = **+2.42%/trade win 62.3%** — momentum continuations beat
the dip track's TEST base rate (+1.33%/58.3%) on its own slice, consistent with the TRAIN-side gap.

| read | value | vs reference |
|---|---|---|
| clf macro-OVR AUC (TEST) | **0.697** | dip iter-25 artifact read 0.651 on its TEST — same order; different rows so no like-for-like claim |
| rule (a): q60 gate, cut from THIS fit's TRAIN-OOF (0.395) | fired 158/199 → EV **+3.31%** / win 63.9% | **ABOVE take-all (+2.42/62.3)** — the locked phase-7e rule did NOT fail here, unlike dip where it destroyed expectancy; but n_fired=158/199 means the gate is barely selective and one small-sample read can't separate skill from luck (perm p was already sub-strict-bar in TRAIN) |
| rule (b): isotonic-calibrated huber EV floor ≥ +0.5% | fired **199/199** ≡ take-all | plateau saturation reproduced a THIRD time (phase-7c, iter-25, now) — calibration maps nearly everything above the floor; zero selectivity content, as expected given reg IC ≈ 0 |
| reg IC (TEST) | +0.060 | weakly positive, far too small to trade on; era diagnostics mixed/negative — diagnostic only per guardrail |

Descriptive per-sector split (context only, zero selection): mega_cap_tech fired-q60 EV +5.34% vs its own
take-all +4.61%; semis +4.27 vs +3.11; hw_ext +3.66 vs +3.76 (gate inert); tech_sw_ext **+1.00 vs −0.70**
(software's TEST-era breakouts were the weakest group overall but the only place gating flipped sign).
No selection was made on any of these.

## Verdict after iteration 9.2 (H17 first full cycle)
1. The mirror WORKS structurally: momentum rows assemble cleanly through inherited machinery (100/100
   contract columns, 77% PIT coverage), and the classifier reproduces the dip track's profile (plateau,
   mid-era collapse, timeout-vs-target discrimination) at comparable-or-slightly-better AUC levels.
2. NO edge claim attaches: best TRAIN perm p = 0.0164 « strict bar ~0.002 with ledger carry-over ≈100+
   configs; the one encouraging number (q60 gate beating take-all on TEST) is a single small-n read on a
   barely-selective gate whose TRAIN-side permutation already said "maybe noise" — recorded as candidate
   signal for FUTURE pre-registration, never promoted.
3. Magnitude regression closed across both tracks (six failures). Gate calibration saturation confirmed a
   third time. Era instability survived intact — consistent with phase-8's conclusion that WHAT differs
   between eras (macro/breadth regime context), not row count or model class, is the binding constraint.
4. Ledger: +24 grid configs + 2 winner perms this session (≈126+ total). This track's single frozen TEST
   read is now CONSUMED (#1 of 1); any further momentum claims need fresh rows/features under a new
   pre-registration, and HOLDOUT remains untouched by every code path in the repo.

### What would justify iteration 9.3+ (fresh pre-registration required)
- The lever phase-8 named as never-pulled is the obvious next hypothesis: macro/cross-asset regime context
  (credit spreads, breadth, VIX term structure) so models condition on WHY era 2 flips sign in BOTH tracks.
- Alternatively: the q60-gate-beats-take-all observation could motivate a bootstrap/stability analysis on
  TRAIN folds only (no new TEST reads available in this track) before touching more data.

## Ledger
Carry-over from phases 1–8: ≈100+ configs; plus this track's +24 grid cells and +2 winner permutation
reads ≈ **≈126+ total** → strict bar stays ~p ≤ 0.002. Best momentum perm p to date: 0.0164 (SIGNAL?-tier,
never an edge claim). This track's frozen TEST read: **consumed (#1 of 1)** at iteration 9.2. HOLDOUT:
never entered any code path (asserted at frame level in `phase9_frames`).
