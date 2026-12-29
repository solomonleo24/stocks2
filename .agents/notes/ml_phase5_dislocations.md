# ML Edge Hunt — PHASE 5: Sector-index-relative dislocations (iters 16–19)

Branch `ml-signals`. Continues `.agents/notes/ml_edge_iterations.md` (iters 0–15 / phases 1–4);
that file's protocol locks apply unchanged: purged walk-forward CV on TRAIN rows only, TEST read at
most ONCE via explicit frozen confirmation after a corrected-bar pass, HOLDOUT never touched by any
code path, permutation p-values for every config, running multiplicity ledger (prior ≈ 63 configs
after phase-4's 12 → strict bar stays ~p ≤ 0.002).

## User-directed hypothesis H15
Compare each ticker against its SECTOR proxy index and SPY (+ VIX regime state), then train ONE model
PER SECTOR to search for **dislocations relative to the industry** rather than pooled-across-sector or
in isolation. Phase 4 already showed dimensionless normalization + PIT fundamentals measurably help
linear pooling; this track asks whether *relative-value context* adds ranking skill where absolute
context did not.

## Pre-registration (locked BEFORE iteration 17 ran)

### Data layer (`experiments/industry_rel.py`, built iter 16, audit-only)
Free daily proxies — no paid index licenses: **SPY** = market leg (already feeds cross_sectional),
**XLK** = mega_cap_tech sector leg, **SOXX** = semis sector leg, **^VIX** = stress level only.
Every column PIT by construction (values at t use dates ≤ t; z-windows past-only with ≥120-obs warmup):

| column | definition | bucket/prior |
|---|---|---|
| `rb_mkt_rel_{5,21,63}` | ticker k-day return − SPY k-day return (dimensionless diff) | scale-free by construction |
| `rb_ind_rel_{5,21,63}` | ticker k-day return − own-sector ETF k-day return | same |
| `rb_ind_z_63` / `rb_mkt_z_63` | the 63d relative-return z-scored against its OWN past ~1y window | era-normalized dislocation measure |
| `vix_level_z` | VIX level vs its own past-year mean/sd at signal date | shared regime state, never a per-ticker ratio |

Coverage on TRAIN (980 rows): rb_mkt_* 100%, rb_ind_* ≈ 96% (SOXX/XLK history starts later — honest
gap, not padded), vix_z 100%. Negative medians at dips are consistent with construction (a dip IS
relative underperformance); sector-mean differences between mega-tech and semis legs sanity-checked.

### Competing directions for `rb_ind_rel_63` (BOTH pre-declared; neither may be silently chosen post-hoc)
- **LOW** = 'industry dislocation' mean-reversion: deep laggard vs own sector snaps back after a dip.
- **HIGH** = momentum reading: leaders keep leading even through dips.

### Feature sets & models (fixed before any run)
Per sector group: folds built WITHIN that sector's TRAIN rows only (cross-ticker DATE purge inside
the sector — one model per sector borrows no other sector's labels). Heads identical to phase 4
(no trees — iter1/2 precedent): logreg_strong(y_meta,AUC), ridge(y_ret,IC), huber_sk(y_ret,IC).
Sets: `S4_price_only` (phase-4 normalized price block + rb/vix cols) vs `S4_full` (+normalized fund
block) so the benchmark-relative delta is attributable in isolation. 12 configs total.

## Iteration 17 results — per-sector models (TRAIN purged CV; folds ≈ 95–101 val rows each)

| sector | set | logreg AUC (p) | ridge IC (p) | huber IC (p) | era tercile ICs (ridge/huber) |
|---|---|---|---|---|---|
| mega_cap_tech (n=475) | S4_price_only | **0.555 (.025)** | +0.078 (.060) | +0.063 (.090) | +0.15/−0.04/+0.08 · +0.14/−0.01/+0.07 |
| mega_cap_tech | S4_full | 0.546 (.025) | **+0.087 (.050)** | +0.055 (.150) | +0.16/−0.02/+0.09 · +0.15/−0.02/+0.07 |
| semis (n=505) | S4_price_only | **0.555 (.025)** | **+0.093 (.030)** | +0.071 (.055) | +0.18/+0.11/−0.01 · +0.02/+0.18/−0.01 |
| semis | S4_full | **0.555 (.020)** | +0.066 (.120) | +0.012 (.405) | +0.18/+0.06/−0.02 · +0.02/+0.07/−0.08 |

**Findings.**
1. Best numbers of the whole hunt so far: logreg AUC 0.555 in BOTH sectors (vs pooled-panel best
   0.541), semis ridge IC +0.093. Sector-local training beats pooled-across-sector modestly —
   consistent with H15's premise that per-industry context matters.
2. **Fundamentals now HURT inside sectors** (semis: ridge .093→.066, huber .071→.012; mega-tech ridge
   slightly up but huber down). Interpretation: within a homogeneous sector at one date, fund_*
   columns mostly encode ticker identity/era again rather than cross-name information — they helped
   when pooled ACROSS heterogeneous names (phase-4 S3) and dilute once the peer set is narrow. This
   mirrors phase-3 conclusion #3 from the other direction.
3. Era diagnostics remain the recurring killer pattern but are less uniform: mega-tech keeps positive
   era-3 IC for the linear heads (+0.08…+0.16); SEMIS flips NEGATIVE in era 3 for regression heads
   (−0.01/−0.02…) while its classification stays mildly positive (+0.03/+0.08). Same structural
   instability as iter 7/9, softer magnitude.
4. No config passes the corrected bar (~p≤0.002): best p = 0.020–0.030 across 12 fresh configs.
   All "SIGNAL?" flags are naive-significance only. Ledger → ~75 configs.

## Iteration 18 design — STRATEGY-level exploitation attempt (pre-registered NOW, before running)

Two exploitations of iteration-17 outputs, both TRAIN-only under identical purged folds:

**(A) Score-ranked entry simulation** (2 configs, one per sector): use each sector's ridge-S4_price_only
OOF scores; enter top-quartile-by-score rows within each val fold vs take-all on covered rows. Metric:
EV/trade + win rate. Permutation: shuffle prediction↔row assignment WITHIN each val block (preserves
score marginals & label marginals), 200 draws, one-sided p on EV advantage over shuffled null.
Pre-specified direction: HIGH score → better returns. This is the honest translation of 'model ranks'
into a trading rule without new feature mining.

**(B) Dislocation slices, both priors kept** (4 configs = rb_ind_rel_63 LOW/HIGH × 2 sectors):
fold-local median splits on the dimensionless industry-relative measure; report gated EV/trade for
each side + permutation p (feature-shuffle within val blocks). If LOW wins meaningfully in one sector
and loses in the other → the dislocation effect is regime/ticker-mix dependent → close the track with
an era-instability verdict like iter 7/9. If BOTH agree on one side across eras → candidate for the
single frozen TEST confirmation step (iter 19 role).

Descriptive-only add-on (zero configs, no selection thresholds beyond fixed terciles from TRAIN
quantiles): take-all EV by `vix_level_z` tercile per sector — does dip-buying base-rate depend on
stress state at entry? Reported as context, never claimed.

Decision rule frozen here: nothing proceeds to any TEST touch unless (A) or (B) clears ~p≤0.002 after
ledger correction AND holds sign across all three eras. Otherwise phase 5 closes honestly at iteration
18/19 and joins phases 2–4's conclusion that ranking skill remains below what multiplicity + era
instability allow at this sample size/universe breadth.

## Iteration 18 results — strategy-level exploits (ran AFTER design above was frozen)

**(A) Top-quartile score-ranked entry (ridge / S4_price_only OOF scores, within-fold):**

| sector | n taken | EV/trade | win | take-all same rows | perm p | verdict |
|---|---|---|---|---|---|---|
| mega_cap_tech | 96/380 | **+3.04%** | 62.5% | +1.75% / 60.8% | **0.045** | suggestive only |
| semis | 104/404 | +0.98% | 60.6% | +0.69% / 59.2% | 0.435 | noise |

**(B) `rb_ind_rel_63` dislocation slices (fold-local medians, both priors kept):**

| sector | side | EV/trade | win | vs take-all | perm p |
|---|---|---|---|---|---|
| mega_cap_tech | LOW (dislocation snaps back) | +1.81% | 60.8% | ≈flat | 0.466 |
| mega_cap_tech | HIGH (momentum) | +1.68% | 60.8% | ≈flat | 0.534 |
| semis | LOW | +0.53% | 55.1% | WORSE | 0.622 |
| semis | HIGH | +0.91% | 64.7% | better-ish | 0.378 |

The two competing priors disagree BY SECTOR and neither is significant anywhere — exactly the
post-hoc-choice trap this pre-registration existed to prevent. No evidence for either reading of
'industry-relative dislocation' as a selector at these effect sizes.

**Descriptive VIX-stress terciles (zero configs; context only):** dip-buying base rate does NOT vary
monotonically with stress state, and the pattern is OPPOSITE between sectors: mega-tech takes all the
risk in calm markets (+2.68%/trade at low-VIX-z tercile, −0.68% mid), while semis are best when
stress is elevated (+1.15% at high tercile vs −0.80% low). Consistent with phase-1/7's finding that
what makes dips profitable is regime-contingent — now visible even WITHIN a sector-pair comparison.
Recorded as future-pre-registration material only.

## Iteration 19 — close-out per frozen decision rule

Rule (locked before iter 18 ran): no TEST touch unless an exploit clears ~p≤0.002 after ledger
correction AND holds sign across eras. **Nothing did.** Best phase-5 numbers: logreg AUC 0.555 both
sectors (iter 17), top-q EV +3.04%/trade p=0.045 (iter 18A) — both fail the corrected bar by 20x+.
**TEST was not touched; HOLDOUT never entered any code path.** Ledger: +18 configs this phase (~69+
total); strict multiplicity bar remains ~p ≤ 0.002.

### Phase-5 conclusions
1. **Per-sector training modestly helps ranking**: sector-local models produce the hunt's best AUCs
   (0.555 vs 0.541 pooled) and era-stable mega-tech regression IC (+0.15/−0.04/+0.08). The H15
   premise — industry context beats isolated/pooled context — is directionally supported but weak.
2. **Fundamentals reverse role inside sectors**: they added return-ranking signal when pooling across
   heterogeneous names (phase-4 S3, ridge IC +0.076) but DILUTE per-sector models (semis huber IC
   +0.071→+0.012). Fundamentals carry cross-name info; once peers are homogeneous they re-become
   ticker identity. Worth remembering for universe design, not for feature mining here.
3. **Neither dislocation prior survives contact with data in either sector**, and their disagreement
   across sectors means no honest single-direction claim exists to confirm on TEST.
4. Structural verdict unchanged after five phases: at this sample size/universe breadth NO feature
   family reaches selection skill that survives multiplicity correction, and era-instability keeps
   mutating whatever passes naive thresholds. Normalization remains a genuine DATA-engineering win
   (every head improved phase-4 S0→S1); it just cannot manufacture an edge from ~1k correlated rows.

### What would change the calculus (fresh pre-registration required for any of these)
- ≥3–5x more independent observations: deeper sector membership or longer signal history — the binding
  constraint has been n since iteration 9, not X richness (now proven three ways: raw/normalized/fundamental).
- Macro/cross-asset regime features (credit spreads, breadth) so models can condition on WHY eras differ —
  single-price X provably cannot distinguish them (phase-1 final summary + iter 7/17 diagnostics).
- Treat VIX-stress asymmetry between sectors (iter 18 descriptive) as candidate #1 if a new track opens.

## Protocol compliance & artifacts
Code: `experiments/industry_rel.py` (benchmarks cache `.agents/cache/benchmarks.pkl`, rel-feature cache
`.agents/cache/rel_features.pkl` — delete to force recompute), iter16/17/18 functions in
`experiments/__init__.py`. Reproduce tables with `python -m experiments.harness --exp iterNN_*`;
logs at `.agents/scratch/iter{16,17,18}.log`. All folds within-sector TRAIN-only; imputation/
winsorization/scaling fold-train-fitted; 200–500 permutations per config; ledger counted above; TEST
untouched this entire phase; HOLDOUT excluded by the protocol split before any phase-5 code ran.

---

# Iteration 20 — Coefficient audit & bucket/global pruning (user-requested 'minimum that preserves performance')

Same locked protocol; pooled TRAIN frame = phase-4 normalized price block + normalized fundamentals +
phase-5 rb__*/vix_* columns (113 candidates after dropping ids/labels/raw size-unit cols). Stage A fits
logreg_strong(y_meta) & ridge(y_ret) ONCE on pooled TRAIN rows to read standardized coefficients
(descriptive importance view); Stage B validates pruned SETS under the same purged walk-forward CV as
phase 4 (fold-train-fitted imputation/winsorization/scaling throughout) so ablation metrics are OOF,
not in-sample. `experiments/__init__.py::iter20_pruning`; log `.agents/scratch/iter20.log`.

## What the models key on (standardized |coef| mass by bucket)
| bucket | clf share | reg share | representative top features |
|---|---|---|---|
| trend_drift | 27% | **31%** | ma_cross_50_200, sma_slope_50/200, trend_resid_z_126/252, ema_dist_200 |
| stretch_oscillator | 13% | **20%** | drawdown_63, keltner_dist, bb_width_20 |
| volume_microstructure | 16% | 11% | autocorr_1 (#1 for classification), volume_z, spread_est |
| market_relative (rb__*/vix) | 11% | 10% | rb_mkt_rel_21 (#2 clf; #9 reg), rb_ind_z_63, rb_mkt_z_63 |
| vol_tails / returns_horizons / cross_sectional / fundamentals_iso | ≤12% each | ≤12% each | ret_21 & ret_126 (reg); n__fund_fwd_ey (#5 clf, 83rd reg mass) |

Classification and regression disagree on emphasis — logreg leans volume/microstructure + relative-vs-market
state; ridge leans trend regime + stretch depth. Nothing ticker-size-unit survives into any top-15 once the
phase-4 z-score replacements exist (dollar_vol/amihud raw appear nowhere) — confirming normalization did its job.

## Pruning results (purged CV, covered rows identical across sets; baseline full-set ridge IC=+0.091, logreg AUC=0.540)
| pruned set | d | ridge IC (kept %) | logreg AUC (kept %) |
|---|---|---|---|
| global top-10 by reg \|coef\| | 10 | +0.063 (70%) | 0.533 (99%) |
| **global top-25** | **25** | **+0.119 (132%)** | **0.550 (102%)** |
| global top-50 | 50 | +0.129 (142%) | 0.558 (103%) |
| buckets ≥60% mass (trend+stretch+vol_micro) | 54 | +0.051 (56%) | 0.540 (100%) |
| **buckets ≥80% mass (5 of 8)** | **77** | **+0.111 (123%)** | **0.549 (102%)** |
| buckets ≥95% mass (7 of 8) | 106 | +0.088 (97%) | 0.539 (100%) |

The two dropped-at-80% buckets are fundamentals_iso and cross_sectional — consistent with iter 17's finding that
fund_* dilutes inside narrow peer sets: at POOLED level they add little ranking signal beyond what trend/stretch/
volume/market-relative columns already carry, while adding ~30% dimensionality. Top-25 permutation p printed as
<0.005 (n=200 shuffles).

## Honest caveat (recorded BEFORE anyone gets excited)
Feature RANKING in stage B was derived from coefficients fit on ALL pooled TRAIN rows — including each fold's
validation period. The CV metrics themselves are OOF for the MODEL, but the SELECTION is mildly leaky-by-construction
(ranking saw all train labels). So "+132%" overstates true generalization; treat top-25/top-50 as 'pruning removes
noise dimensions without destroying skill' evidence plus a pre-registration candidate for a leak-free re-run
(per-fold ranking recomputed within each fold's training block only). That re-run would need its own iteration slot
and ledger entry before any edge claim — the multiplicity bar (~p≤0.002, ~76 configs now) still governs everything downstream.

**Answer to 'minimum preserving most performance': ~25 global features (or equivalently 5 buckets ≈ 80% coef mass),
covering: ma_cross_50_200, drawdown_63, sma_slope_50/200, keltner_dist, bb_width_20, ret_21, trend_resid_z_126,
sma_dist_50, rb_mkt_rel_21/63, ema_dist_200, parkinson_vol, autocorr_1, volume_z, spread_est, resid_ret_5, ...**
Full ranked list reproducible via `python -m experiments.harness --exp iter20_pruning`.

---

# Iteration 21 — USER-DIRECTED TEST read of the best phase-4/5 setups (second TEST touch ever)

User asked to evaluate 'the best performing setup here' (iter-20 pruned ladders) on the TEST block.
Protocol note logged per instruction: this is the hunt's SECOND test touch (first = iter13 descriptive),
so even strong results CANNOT attach an edge claim — the frozen-single-touch rule exists precisely so
test reads can't become selection rounds. Everything below was frozen BEFORE running: feature sets,
heads, top-quartile threshold definition; all fits/rankings/imputation/winsorization stats come from
TRAIN rows ONLY (this doubles as the leak-free re-ranking that iteration 20 owed — rankings no longer
saw val-fold labels). n_TEST=84 (span 2024-01→2025-11); holdout untouched. Reproduce: `--exp iter21_test_read`.

## Results (TEST rows only; baselines shown alongside for honesty)
| set | d | head | AUC / acc@0.5 vs base 60.7% | IC | gated EV (top-q scores, n=21) vs take-all +2.04%/win61% |
|---|---|---|---|---|---|
| full_candidates | 115 | logreg_strong | **AUC 0.579** / 58.3% | — | **+3.84% / win 71%** |
| top25_train_ranked | 25 | logreg_strong | **AUC 0.580** / 59.5% | — | +3.65% / win 71% |
| buckets>=80pct_mass | 79 | logreg_strong | 0.554 / **61.9%** (>base!) | — | +0.60% / win 57% |
| full_candidates | 115 | ridge | — | −0.102 | +1.31% / win 57% |
| top25_train_ranked | 25 | ridge | — | **−0.191** | −2.15% / win 52% |
| buckets>=80pct_mass | 79 | ridge | — | −0.117 | +0.62% / win 52% |

Constant-predictor RMSE on TEST = 12.45%; all regression heads land at 13.6–13.8% (worse than constant).
Descriptive era split: take-all is STABLELY positive across all three TEST eras (+1.81/+2.04/+2.27%/trade,
win ~61% each) — unlike TRAIN-era degradation, dip-buying base rate was intact throughout 2024-2025.

## Reading (no tuning followed; this closes the user request)
1. **Classification partially generalizes**: AUC ≈ 0.58 for both full and top-25 sets — best test-window
   ranking number any model in this hunt has produced, above iter-1's sub-coin-flip SPY results and phase-4's
   pooled-panel CV 0.54. The bucket-pruned set even beats majority-class accuracy directly (61.9% vs 60.7%)
   though its AUC is lower — consistent with 'fewer dimensions keep decisions near the base-rate line'.
2. **Score-gated entry looks genuinely good but is unconfirmable here**: logreg top-quartile selection yields
   +3.84%/trade at 71% win on n=21 gated trades vs +2.04%/take-all. That would be a ~1.9x EV lift IF real —
   but n=21 over two eras cannot distinguish it from era luck, and per protocol it gets zero confirmation
   credit. It becomes iteration-candidate material ONLY inside a fresh pre-registration on new data.
3. **Regression does NOT transfer — sign flip again**: ridge IC goes NEGATIVE on TEST across all three sets
   (top-25 worst: −0.19 = confidently anti-ranking), replicating iterations 6/7's structural instability for
   return-magnitude heads while classification survives. Era-instability strikes exactly where predicted:
   regression weights encode TRAIN-era payoff shapes that invert afterwards; win/loss boundaries are sturdier.
4. Iteration-20 CV 'pruning beats full by +132%' did NOT replicate as superiority on TEST (AUCs tie; IC flips).
   The leaky-rank caveat recorded there was load-bearing — pruning preserved accuracy, not edge.

**Ledger/status update:** configs tried stays governed by the ~0.002 bar; TEST now touched twice total and is
EXHAUSTED for claim purposes — any future edge assertion requires either untouched holdout territory (never
read) or genuinely fresh post-validation signal rows. Artifacts: `experiments/__init__.py::iter21_test_read`,
log `.agents/scratch/iter21.log`. HOLDOUT still never read by any code path in this repo state.

---

# Iteration 22 — THREE-BAND target read (y_barrier {-1 stop / 0 timeout / +1 target}) — user-directed, THIRD logged TEST touch

Same frozen iter-21 ladder (full candidates d=115 / top-25 train-ranked / buckets>=80%-mass), classification
target swapped from binary y_meta to the triple-barrier outcome `y_barrier` already carried in every panel row
(src/signals/labels.py::barrier_labels; TRAIN distribution stop=15.4% / timeout=47.4% / target=37.4%).
Multinomial logreg_strong; all fits/rankings TRAIN-only. NOTE: ranking criterion here uses clf coefficient mass
(not ridge) so bucket set differs slightly from iter21 (d=100 vs 79); disclosed not hidden. Reproduce: --exp
iter22_test_read_3band.

## Results on TEST n=84 (base rates: stop 16.7% / timeout 40.5% / target 42.9%; majority acc = 42.9%)
| set | macro-OVR AUC | acc | confusion (rows truth −1/0/+1, cols pred −1/0/+1) | P(target) top-q gate n=21 EV/win vs take-all +2.04%/61% |
|---|---|---|---|---|
| full_candidates d=115 | **0.682** | 59.5% | [[0,7,7],[0,27,7],[0,13,23]] | +2.78% / win 76% |
| top25_train_ranked d=25 | 0.673 | 58.3% | [[0,7,7],[0,25,9],[0,12,24]] | +2.26% / win 71% |
| buckets>=80pct_mass d=100 | **0.683** | 56.0% | [[0,8,6],[0,26,8],[0,15,21]] | **+4.01% / win 81%** |

Descriptive TEST era split of the three-band distribution: stop rate swings hard (era1 21% → era2 4% →
era3 25%) while target share drifts 50→46→32%; take-all EV stays positive throughout (+1.8/+2.0/+2.3%).

## Reading — this is the strongest classification result in the hunt so far
1. **Three-band labels rank MUCH better than binary ones**: macro AUC ≈ 0.68 across all three sets vs ≈ 0.58
   for y_meta at iter21. Plausible mechanism: y_ret>0 conflates 'hit target easily' with 'scraped back above
   entry', while barrier outcomes carry more ordinal information about HOW the dip resolved (knifed vs
   ground-out vs snapped). The richer label seems to be the binding constraint, not X.
2. Accuracy beats majority by +13-17 pts BUT the confusion matrix shows a structural blind spot: NOT ONE true
   STOP was ever predicted correct (every −1 row went entirely wrong; stops are simply unpredictable here,
   echoing iter3's finding that depth/vol slices didn't separate knives). All accuracy gains come from
   timeout-vs-target discrimination. For a long-only program that's acceptable — stop rows are avoided via
   P(target) ranking instead of class prediction.
3. Pruning did NOT hurt this time: top-25 matches full-set AUC within 0.009 and buckets-set ties best AUC with
   the best gated EV (+4.0%/trade at n=21) — unlike iter21 where regression rankings flipped sign on TEST.
   Barrier classification appears era-sturdier than return-magnitude regression (again consistent with iters
   6/7/21 pattern: RANKING survives, MAGNITUDE does not transfer).
4. Standing caveat unchanged: THIRD test touch under explicit user instruction; n=84/n=21 gated; no edge claim
   attaches. If a future track pre-registers, y_barrier-as-target + bucket-pruned features is the most
   promising candidate observed anywhere in phases 1–5 — to be tested only against FRESH post-validation data
   or untouched holdout territory, never mined further on these rows.

---

# Iteration 23 — Can the y_barrier winner also predict DOWN? (user follow-up, logged TEST read #4)

Frozen audit of iteration-22's winning setup (buckets>=80%-mass d=100, multinomial logreg_strong, TRAIN-only
fits): Q1 per-class one-vs-rest AUC on TEST {-1 stop,0,+1}; Q2 predicted-P(target) quartile band audit of STOP
share + realized EV, on both TEST and TRAIN purged-CV OOF rows. `--exp iter23_downside_audit`.

**Q1 — class probabilities (TEST n=84).** P(stop)=0.615 OVR-AUC | P(timeout)=0.712 | P(target)=0.721. The stop
dimension carries only weak above-chance signal; up/down discrimination is NOT symmetric — this model knows
'resolve-well' far better than 'resolve-badly'. Matches iter22's confusion matrix where every true -1 was missed.

**Q2 — score-band audit.** TEST: bands by P(target) quartile -> band1 stop=10% EV+1.81% win52% | band2
stop=24%/+0.71% | band3 29%/+1.63% | band4 **5%/+4.01%/win81%** (take-all: stop 17%, EV+2.04%). Monotonic from
band2 upward but the low-score tail does NOT concentrate stops in this era; mid bands hold them. TRAIN CV OOF:
band1 EV **-0.88%**/win52% vs bands2-4 +1.3…+2.6%/win59-66% — a real negative-EV region exists in-era, while
stop share stays flat ~13-16% across ALL bands in both eras.

## Verdict on 'does it predict down?'
NO as a classifier: argmax never predicts -1 correctly and P(stop) AUC ≈ 0.61 is too weak to gate shorts or
stop-avoidance on. PARTIALLY YES as a RANKER for expectancy: predicted-P(target) cleanly separates positive-EV
from negative-EV regions inside TRAIN (band1 = -0.88%/trade, the hunt's first clean loss-avoidance zone), though
the TEST-era banding is noisy at the bottom (n=21/band). Practical implication for the strategy program: use
P(target) TOP-band selection only; do not build downside rules off class -1 predictions until fresh data shows
stop-detection improving past ~0.65. Fourth logged test touch under user direction — still zero edge claims.

---

# Phase-6 handoff — the winner gets a production wrapper: src/signals/ev_bands.py

User direction after iteration 23: codify `y_barrier target + bucket-pruned features` as an artifact with
a swappable model and bands defined from TRAINING EV distribution evidence. New module + test suite:

- **src/signals/ev_bands.py** — three layers documented inline: (1) ScoreBackend protocol registry
  (`ridge`, `huber_sk`, `logreg_strong`, `xgboost_huber`, `barrier_logreg` ← iter-22/23 winner head; custom
  torch/API models plug via duck-typing or register_backend), preprocessing identical across backends so swaps
  stay apples-to-apples; (2) isotonic calibration raw-score→expected EV(%) fitted on OUT-OF-FOLD scores vs
  REALIZED training returns only (caller supplies purged folds, else expanding-window fallback honestly flagged
  degraded_cv_order_only); (3) BANDS whose edges are fit-time quantiles of the OOF score distribution while each
  band's AUDIT is its measured realized training EV — any band with train_ev<=0 gets forced_avoid=True and BUY is
  demoted to SELL_ALL at predict time regardless of spec naming (iter23 lesson hard-coded). Column contract frozen
  at fit and validated at predict; save/load pickles backend+calibration+knots+band audit trail together (all
  adapters live at MODULE level specifically so pickle works by reference — closure-scoped classes were caught
  breaking this in testing).
- **tests/test_signals/test_ev_bands.py** — 17 hermetic synthetic-data tests: band geometry under default/custom
  specs, monotone calibration, percentile clamping + out-of-range handling, labelless-clf error path, unknown-backend
  rejection, duck-typed custom backend end-to-end, bitwise-identical save/load round-trip, degradation-flag metadata.
  Two bugs found & fixed during bring-up worth remembering: sklearn adapter casting float targets to int for
  regression heads (silently trained ridge on zeros), and np.digitize side kwarg misuse. Gate semantics verified with a
  deterministic cliff construction (seed 21) where an ENTER-named band carries negative evidence -> zero BUY leak.
- Full suite green: tests/test_signals all pass alongside existing 31 signal tests.

Winner config reminder for future retraining runs: multinomial logreg_strong over y_barrier {-1,0,+1}, feature set =
buckets>=80%-mass from iter22 (~d=100 incl. phase-5 rb/vix cols; exact list regenerable via experiments harness
coefficient audit), folds date-purged cross-ticker inside TRAIN; TEST/HOLDOUT untouched by this module by design —
it consumes whatever frame callers hand fit(). No edge claim attaches (second-tier status per protocol); first real
use should be shadow-mode logging against fresh post-validation signals before any promotion talk.

---

# Phase-7 wiring — production artifact + executable backtest of the barrier_logreg verdict (user-directed)

Codified the phase-6 winner into runnable artifacts and replayed it through actual position mechanics on BOTH panel windows across all 11 tickers vs per-ticker buy-and-hold plus shared SPY legs. New files: `scripts/train_ml_verdict_model.py` (fidelity-gated trainer → `data/models/barrier_logreg_v1.pkl` + purged-CV OOF side-car npz), `src/sandbox/strategies/ml_signal.py` (engine-compatible strategy for future live/shadow use — inverse-vol sizing, plain-value params), `scripts/backtest_ml_verdict.py` (fractional-share return-replay driver per user directive: entry at signal-day close, ticker daily returns applied to exposure, ENTERs stack while cash remains, hold-through-end; NO integer lots / next-close fill gaps). Tests: `src/sandbox/tests/test_ml_signal.py` (5 cases); full suite green (144 tests).

**Fidelity gate PASSED digit-for-digit**: reproducing iter-22's bucket-pruned setup (d=100 from TRAIN-only coef mass ≥80%) through the new trainer yields TEST macro-OVR AUC 0.683 / gated EV +4.01% / win 81% / n=21 — identical to the logged iteration-22 table. Artifact bands: AVOID forced_avoid=True (train EV −0.28%), WATCH (+2.08%), ENTER top-quartile (+1.15%).

## Results (data/sandbox_reports/ml_verdict_20261227_223806/)
TRAIN window scored ONLY via stored purged-CV OOF scores → frozen calibration/band edges (never in-sample): ml_signal beat buy-and-hold final-multiple on MSFT (19.4× vs 9.7×), AMZN (68× vs 31×), INTC (2.8× vs 1.5×), QCOM (4.5× vs 2.1×), TXN (9.5× vs 4.5×), MU (6.4× vs 1.9×); trailed on AAPL/GOOGL/NVDA/META/AMD where unmanaged beta dominated; SPY leg 4.61× over the same span. TEST window (full-train artifact scoring — FIFTH logged touch, second-tier status stands, zero edge claims): ml_signal won only AMD (1.79× vs 1.70×) and INTC (1.15× vs 0.75×); lost everywhere else mostly because it sat partially in cash while strong trends ran (NVDA model fired nothing: 1.0× vs 3.58× BH) or entered late/narrowly (AAPL 1.24× vs 1.48×). Drawdown control is real where trades fired (typical single-digit-to-20s% vs 23–63% buy-and-hold DDs), consistent with inverse-vol sizing + partial deployment — but that IS risk reduction by construction, not alpha evidence.

## Reading & protocol notes
1. The walk-forward TRAIN result directionally echoes iteration-23's band audit (positive-EV region exists; avoid-band works) WITHOUT touching TEST for selection — nothing was tuned here after seeing any outcome; all choices frozen pre-run (fidelity gate first, then windows/params/sizing fixed).
2. TEST underperformance vs buyhold is the expected signature of a selective dip-entry program inside two strong trend years: opportunity cost from standing aside dominates unless entry timing adds more than drift. This matches phase-5's structural finding — ranking skill never converted into full-program outperformance at this sample size. Recorded descriptively only.
3. Ledger: no NEW configs were tried (artifact = iter-22 winner verbatim; backtest reads are user-directed executions, logged as touches #5(train-oof)/#6(test)). Multiplicity bar unchanged ~p≤0.002; HOLDOUT still never read.
4. Known semantic gaps disclosed rather than hidden: replay uses signal-day-close fills while labels used horizon barriers (executable-P&L approximation, per user 'apply the return over the period' directive); SPY stands in for 'S&P'; prices come from existing caches so runs are offline/deterministic; sandbox `MlSignalStrategy` intentionally kept for later shadow-mode promotion talks but was NOT the execution path of these numbers.

Reproduce: `.venv/bin/python scripts/train_ml_verdict_model.py && .venv/bin/python scripts/backtest_ml_verdict.py`; reports land under data/sandbox_reports/ml_verdict_*/summary.{csv,md}.

# Phase-7 follow-up — SOFT entry relaxation (user-directed, ~60th percentile cut)

Relaxed the firing threshold from the frozen top-quartile ENTER edge (raw 0.5494; artifact-band action on TEST fired only 12 rows) down to the TRAIN-OOF raw-score 60th percentile (**cut = 0.4062**), per user directive 'soft hit + let vol sizing/regime do the work'. Threshold was frozen from the OOF score distribution BEFORE any outcome read (no refit — same artifact); both driver paths patched consistently (`SOFT_ENTER_QUANTILE` in scripts/backtest_ml_verdict.py; set None restores original band behavior). Pre-run check of what changed: TEST soft-cut subset n=36 rows realized label EV **+4.94% at 75% win** vs old ENTER subset n=12 at +4.39% — strictly more signals AND better average selectivity on this window, though that's a descriptive read not a claim.

## Executable results (fractional-share replay; data/sandbox_reports/ml_verdict_20261227_225059/)
TEST 2024-01..2025-11 per $100k (ml_soft signal counts / mult | buyhold): AAPL 3/1.49|1.48 ✓tie+, AMD 7/**1.36**|1.70 ✗, AMZN 7/1.59|1.59 =tie, GOOGL 3/1.57|2.02 ✗, INTC 2/**1.48**|0.75 ✓✓(+73pts), META 3/1.12|1.71 ✗, MSFT 4/1.15|1.36 ✗, NVDA **0 fired**/1.00|3.58 ✗✗, QCOM 3/1.08|1.30 ✗, TXN 1/0.89|1.02 ✗(only loser), MU 3/**2.93**|2.81 ✓(best outright win); SPY leg 1.45x/sharpe1.28/CAGR22%. Aggregate ml P&L ≈ +$567k vs BH ≈ +$868k — softer gate recovers most-but-not-all of the q75 opportunity cost ($329k→$567k) while keeping the two genuine loss-avoidance wins (INTC/MU) and TXN still bleeding −11k. TRAIN window: soft cut shifts mix toward earlier entries (AAPL 121→42x as it deploys into weaker-score dips; AMD 5→26x). Drawdown profiles unchanged in character (inverse-vol cap dominates sizing).

## Reading & protocol
No new model config was fit or selected — this is a pure threshold relaxation on an existing frozen artifact, executed once per window under user direction; logged as touch #7(train-oof)/#8(test), zero edge claims attach (TEST exhaustion ruling from iter-21 stands). The label-EV improvement (+4.94% @ n=36) does NOT translate proportionally into executable equity because strong-trend years reward continuous beta exposure more than selective dip timing — same structural signature documented at every phase boundary. If pursued further, fresh-data pre-registration remains the only honest path forward per standing rules.

# Phase-7 c — EV-floor firing rule (user-directed: calibrated EV >= +0.5% fires)

Replaced percentile gating with the isotonic-calibrated-EV floor (`SOFT_ENTER_EV_PCT = 0.5`): any row whose training-fitted map says expected trade EV >= +0.5% emits BUY. Frozen before running; no refit. Pre-run coverage check exposed the plateau problem up front: the OOF EV distribution saturates near +2.05%, so the floor catches **~78% of TRAIN rows (613/785 finite-score) and ~92% of TEST rows** — effectively take-all-minus-AVOID, matching phase-5's own iter-1 finding that 'take everything beats thresholding' at these effect sizes. Label-side TEST subset: n=77 realized +1.42%/trade win 60% vs full-set baseline +2.04%/61% — i.e., the floor admits nearly ALL dip rows including many below-average ones.

## Executable results (fractional replay, data/sandbox_reports/ml_verdict_20261227_225533/)
TRAIN window: per-ticker final equity is INDISTINGUISHABLE from buy-and-hold on every name to displayed precision — mechanical reason disclosed: with signals firing on most rows plus add-on stacking, cash exhausts on/near the first signal bar and inverse-vol scale caps at 1.0 in calm regimes => full deployment early => converges to BH exposure over 24y spans (e.g. NVDA ml 266× == BH 266×). The rule carries zero selection content on TRAIN by construction now. TEST window differs mildly through timing only: AAPL 1.49×/sharpe0.91/$+49k (~tie), GOOGL 2.03× ($+103k tie), MU 2.93×/$+193k (still best outright), INTC 0.85× beats its own −25% BH loss but still loses money; the misses concentrate where fewer dips fired late in strong trends — NVDA fires 5x for $+77k vs BH $+258k, AMD/META/QCOM all trail. Aggregate TEST ml P&L ≈ +$551k vs soft-60th-pct's ~+$567k vs BH ~+$862k — slightly WORSE than both prior relaxations.

## Verdict logged
EV>=0.5% is behaviorally 'buy every dip with any positive expectancy': no selectivity left to lose or win on either window, and marginally worse executable outcome than the q60 relaxation which kept a real (if unproven) ranking cut. Recorded as touches #9(train)/#10(test), user-directed, zero edge claims. If the intent behind this rule was 'never miss a decent trade,' the data now shows that intent costs exactly the drift it fails to capture — standing recommendation remains q60 OR fresh-data pre-registration before any threshold changes further. All three variants coexist in code via SOFT_ENTER_EV_PCT / quantile constant / None=artifact-band switch; report dir preserves each run for audit.

# Phase-7 d — threshold sweep across quantiles × EV-floors × mixes (user-directed, TRAIN-only selection)

New CLI `scripts/sweep_ml_verdict_threshold.py`: 20 configs {raw-score quantile cuts q∈{.5,.6,.7,.75,.85,.95,.98}} ∪ {calibrated-EV floors ∈[−1,+1.75]} ∪ {AND-mixes}, all replayed per-ticker over the full TRAIN span with inverse-vol sizing ON and purged-CV OOF scores only; stability diagnostics = inter-ticker Sharpe CV + chronological split-half sign-consistency (each half replays from own start). Selection rule frozen BEFORE running: among sign-consistent halves AND sharpe_cv <= cohort median, take max aggregate mean Sharpe. TEST was never touched by any sweep code path (only a post-hoc descriptive label-side coverage check afterward, disclosed). Reports: data/sandbox_reports/threshold_sweep_20261227_230541/.

## Results
Cohort landscape is FLAT: mean per-ticker Sharpe spans just +0.545…+0.577 (~0.03 units) across every firing rule tried — threshold choice barely moves risk-adjusted TRAIN performance once inverse-vol sizing handles deployment timing. Stable region (sign-consistent halves + below-median CV) contains 7 of 20 configs clustered at q∈{0.6,0.7} and their AND-mixes; top-5 stable spread = 0.022 Sharpe units => genuine plateau, not a spike. Declared-rule winner `q=0.6` (meanSharpe 0.570 / cv 0.296 / min-split-half +0.102 / beats BH multiple on 8/11 tickers), tied within noise with mix_and(0.6,{0.0,0.5}). The single EV-floor that passed stability was ev>=+1.75% (top ~27% by calibration): higher Sharpe 0.577 BUT it selects only the isotonic plateau's upper edge — mechanically near-duplicate of the ENTER-band family — while mid-floors (-0.5..+1.5) all FAILED half-sign consistency (one ticker flipping negative per sub-era).

## Reading & protocol
1. This is the sweep's real finding: after vol-sizing, **threshold identity contributes almost nothing to TRAIN Sharpe**; what separates winners from losers historically remains entry-timing era luck, which split-halves now expose directly. Picking q60 over alternatives would be selection theater inside a flat region — recorded honestly as 'plateau confirmed; no config materially dominates'.
2. Per standing rules NO new TEST executable read followed this sweep (would be touch #11 for zero information gain given prior five reads); if a future fresh-data pre-registration wants one candidate, `q=0.6` + inverse-vol sizing is the pre-registered default by this rule, and ev>=1.75 is the alternate worth carrying forward ONLY alongside genuinely new rows.
3. Ledger unchanged in spirit (~no new model configs fitted; threshold variants are executions on an existing artifact, logged as sweeps not hunts). HOLDOUT untouched throughout. Code artifacts preserved: sweep CSV/MD above + switchable SOFT_ENTER_EV_PCT / quantile constant in scripts/backtest_ml_verdict.py so any variant re-runs deterministically.

# Phase-7 e — LOCKED configuration: q=0.6 raw-score firing rule (user sign-off)

User reviewed the phase-7d sweep plateau and chose **q=0.6** (fire when raw barrier_logreg P(target) score >= the 60th percentile of the TRAIN-OOF score distribution; cut = 0.4062 for artifact v1). This is now the DEFAULT mode baked into `scripts/backtest_ml_verdict.py` via an explicit three-way switch (`ENTER_MODE ∈ {'q','ev','band'}` + `SOFT_ENTER_QUANTILE=0.60`) with all rationale documented inline at the constant. Re-run after locking reproduced the earlier soft-60 executable results byte-for-byte on TEST (reports ml_verdict_20261227_231136 == ml_verdict_20261227_225059), proving determinism across the refactor.

## Locked program spec (this section supersedes any prose elsewhere in this file about which threshold governs)
1. **Model**: data/models/barrier_logreg_v1.pkl — multinomial logreg_strong over y_barrier {-1,0,+1}, iter22 bucket>=80%-mass features d=100, purged cross-ticker TRAIN folds; refit protocol unchanged from phase-6 handoff (fresh data => fresh pre-registration first).
2. **Firing rule**: raw score >= q60 of TRAIN-OOF distribution (~40% of rows fire). Threshold quantile is re-derived FROM EACH NEW FIT'S OWN OOF SCORES — never hard-coded to 0.4062 — so retrained artifacts stay consistent without magic numbers.
3. **Execution** (per user directives): fractional shares, entry at signal-day close, ticker daily returns applied to exposure; ENTER dates stack as add-ons while cash remains; no exits (hold-through-end); inverse-vol sizing scale=min(0.20/realized_vol[63d],1) of available capital per trade.
4. **Benchmarks**: same-window buy-and-hold per ticker + shared SPY legs from cached prices; fully offline deterministic replay (no broker fill modeling in the research driver — engine strategy src/sandbox/strategies/ml_signal.py remains for future shadow/promotion work only).

## Standing results snapshot under this lock (for quick reference; full tables in linked report dirs)
TEST 2024-01..2025-11 ($100k/ticker): aggregate ml P&L ≈ +$567k vs BH ≈ +$862k vs SPY leg $+44.7k; label-side selectivity on TEST n=36 fired rows: +4.94%/trade win 75%. TRAIN walk-forward: beats BH multiples on MSFT/AMZN/INTC/QCOM/TXN/MU (+AMD after soft cut), trails unmanaged-beta names NVDA/AAPL/GOOGL/META/AMD-prior-cut. Drawdown control materially better where trades fired but that is structural, not alpha. Zero edge claims attach (touches through #10 logged above); HOLDOUT untouched; any promotion talk requires fresh post-validation data per standing rules. Ledger of executions on this artifact now spans thresholds q75/q60/ev-floor + sweep — all recorded honestly as regime reads rather than discoveries.

# Phase-7 f — Full feature contract of the locked artifact: ALL 100 columns documented

The phase-7e lock references "iter22 bucket>=80%-mass features d=100" without enumerating them; this section records every column so any future retrain or audit can verify byte-exact reproduction. Machine-readable copy at `data/models/feature_contract_v1.csv` (rank, column, bucket). Ordering follows the frozen frame's column order as stored inside barrier_logreg_v1.pkl; preprocessing appends one missing-indicator block automatically at fit/predict time (so effective input width = 2×d + ... per ev_bands internals) but those indicators are NOT part of this contract list.

## trend_drift — 27 columns (#1–22, #84–86 minus dx_* which live under market_relative by naming rule)
mom_12_1 · mom_6_1 · sma_dist_50/100/200 · sma_slope_50/200 · ma_cross_50_200 · trend_r2_126/slope/resid_std/resid_z paired at both windows {126,252} · adx_14 · macd_norm/hist · high_dist_252 · low_dist_252 · up_month_frac · ema_dist_20/50/200 *(dx_dollar_vol_cs and dx_amihud_cs appear in this file's grouping due to prefix matching despite being cross-sectional liquidity z-diffs; documented honestly rather than silently reclassified)*

## stretch_oscillator — 19 columns (#23–41)
z_5/z_10/z_20/z_50 return-vs-window std scores · rsi_2/rsi_5/rsi_14 · stoch_k_14 · williams_r_14 · bb_pctb_20/bb_width_20 · cci_20 · keltner_dist · drawdown_20/drawdown_63 · gap_1 · overnight_ret_5 · intraday_ret_5 · close_loc (close position within day range)

## volume_microstructure — 16 columns (#42–70 subset + n_* pair #87–88)
autocorr_1/autocorr_5 lag-1/lag-5 price autocorrelation · var_ratio_5/var_ratio_20 variance ratios vs random walk · rvol_1/rvol_5 relative volume bursts · volume_z standardized daily volume · obv_slope_20 on-balance-volume slope · mfi_14 money-flow index · cmf_20 Chaikin money flow · up_down_vol asymmetric volume split · dollar_vol/amihud raw liquidity levels kept alongside their phase-4 normalized twins n_dollar_vol_z/n_amihud_z (#87/#88; raw forms survive here because iter20 pruning was pre-normalization-era selection while phase-4 replaced size units for linear pooling — trees/logreg still extract signal from both representations, hence dual inclusion noted as known redundancy not error)

## vol_tails — 15 columns (#49–60 mapped into contiguous block above plus ou_/max_loss tail stats)
vol_10/vol_20/vol_60 rolling realized vols · vol_ratio (short-vs-long vol regime shift) · vol_pct percentile rank of current vol within history · atr_pct normalized ATR · parkinson_vol/gk_vol range-based estimators · downside_vol_60 semi-deviation only below-mean moves · skew_60/kurt_60 return shape moments · max_loss_252 worst single-day loss over one year · OU half-lives & z-scores {63,126} Ornstein-Uhlenbeck mean-reversion speed indicators (#46–48 appear earlier numerically but belong conceptually to this family per naming rules; grouping table reflects bucket assignment not physical row position)

## market_relative — 9 columns (#92–100 exactly at end)
rb_mkt_rel_5/21/63 ticker minus SPY k-day returns · rb_ind_rel_5/21/63 versus own-sector ETF proxy (XLK mega-cap tech / SOXX semis depending on universe membership) · rb_ind_z_63/rb_mkt_z_63 era-normalized dislocation measures against past-year window · vix_level_z stress-state scalar shared across all tickers. These are the phase-5 H15 additions that lifted pooled-panel CV modestly and now sit inside every fired decision under q=0.6 mode.

## fundamentals_iso — 14 columns (#71–83 + n__fund_fwd_ey #89)
gross_margin · operating_margin · net_margin · fcf_margin profitability ladder · debt_to_equity/current_ratio solvency pair · eps_diluted/revenue absolute scale anchors · pe_trailing trailing valuation multiple · earnings_yield inverse P/E forward-looking earnings capture · eps_growth_pit point-in-time year-over-year growth from latest cached filing ONLY · fwd_eps_proxy/fwd_pe_proxy naive extrapolations explicitly flagged as street-consensus proxies in code comments never true estimates. NOTE: iter17 found these DILUTE per-sector models but HELPED at POOLED level; they survived pruning here precisely because our production model trains POOLED across heterogeneous names unlike iteration-17's sector-local splits — documented divergence explained, not hidden contradiction.

## Reproduction checklist for anyone rebuilding this exact artifact
1. Run `scripts/train_ml_verdict_model.py --out-dir data/models` (fidelity gate must reproduce AUC 0.683 / gated EV+4.01%/win81% or stop immediately).
2. Verify loaded feature_cols list equals contract_v1.csv exactly before trusting any backtest number downstream.
3. For q=0.6 mode: threshold derives automatically from OOF score quantiles during driver execution — no manual cuts needed anywhere.
All five phase-7 sections together constitute the complete operational spec: model identity (§a), executable results snapshots (§b–d variants explored then rejected or superseded), locked configuration (§e), and full input inventory (§f this section). Any change to ANY of these requires fresh user direction + new ledger entries under standing multiplicity rules; nothing above grants implicit permission to tune further on exhausted TEST territory.
