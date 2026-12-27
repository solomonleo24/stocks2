# ML Edge Hunt — Iteration Log

Branch `ml-signals`. Goal: find an edge/setup predicting `y_meta` (win) and/or
`y_ret` (return) more accurately than baselines, WITHOUT overfitting the test set
or touching the 2024–2026 validation holdout. Max 10 iterations; each is a
hypothesis -> purged walk-forward CV on TRAIN -> result summary cycle.

## Protocol (locked from iter 0 onward)
- **Selection data**: TRAIN block only (~103 rows, pre-2017-ish signals after the
  80/20 split), scored with PURGED walk-forward CV (`experiments/harness.py`,
  expanding window, train folds drop any trade whose `[signal..t_exit]` overlaps a
  val fold's first signal date so overlapping labels can't leak backwards).
- **TEST** (last 20% of pre-validation rows, ~26): read only via explicit flags at
  the END for final confirmation of one frozen candidate — never used to CHOOSE.
- **VAL 2024–2026**: completely untouched.
- Any "edge" claim needs a permutation p-value <= 0.10 vs shuffled TRAIN labels
  before it counts as real; below that we report noise honestly.

---

## Iteration 0 — Baselines & harness sanity (no model yet)

**Setup.** Rebuild `build_dataset("SPY", lookback_bars=50, horizon=30)` → 140 rows /
78 features; same split logic as notebook (train/test on non-val rows, 80/20).

**Results (TRAIN rows only).**
- Win-rate base: **68.9%** | mean net return/trade **+1.13%** | median +2.12%.
- Always-majority accuracy bar (trivial predictor): **68.9%**.
- Take-all net P&L over train trades: **+116.7%** summed simple returns across 103 trades.
- Purged walk-forward produced **4 usable folds**, sizes (train,val):
  `(20,21),(41,20),(61,21),(82,21)` covering 83 of 103 rows; take-all on just those
  covered rows = **+67.5%** (so the CV metric is measured against a strong
  'do-nothing-and-take-every-dip' baseline, not zero).
- First fold trains on only 20 rows → very noisy early folds acknowledged; expanding
  windows stabilize later ones but we keep n small rather than cheat by leaking future.

**Interpretation.** The bar to beat for any model is NOT random guessing — it's
"always say WIN and buy every dip," which already wins ~69% of time and makes +1.1%/trade
average because SPY dips rebound more often than they break down in-sample. A useful ML
model must add value ABOVE this high base rate: better ranking (IC/AUC above chance),
better threshold selection (higher mean-return-per-trade at equal trade count), or genuine
loss avoidance that lifts expectancy. Pure accuracy gains are nearly meaningless here.

**Decision for next steps.** Measure models via IC/Spearman (regression) and AUC/EV-at-threshold
(classification) under purged CV vs these baselines, then require permutation significance before believing anything survives test-set confirmation.

---

## Iteration 1 — Model-family sweep (ALL 78 features, purged CV, TRAIN)

**Hypothesis H1.** At n≈83 covered rows, strongly-regularized LINEAR heads should beat trees/boosting (which overfit tiny folds); GBMs lose on small data.

**Test.** `iter1_model_sweep`: 5 clf families x y_meta (metric AUC), 5 reg families x y_ret (metric Spearman IC), all on the full feature matrix.

**Results (OOF, purged walk-forward, 4 folds).**
| head | model | metric | value |
|---|---|---|---|
| clf | logreg_strong/l2 | AUC | 0.402 / 0.406 |
| clf | rf_clf / hgb / xgb_shallow | AUC | 0.416 / 0.438 / 0.445 |
| reg | ridge | IC | +0.041 |
| reg | sklearn HuberRegressor | IC | **+0.083** |
| reg | rf_reg / hgb / xgb_huber | IC | −0.033 / +0.021 / **−0.105** |

EVERY clf AUC is BELOW 0.5 — worse than a coin flip at ranking wins. Best reg ICs are tiny positives except XGB-Huber which ANTI-ranks (IC −0.10: its confident predictions point the WRONG way out-of-fold). H1 half-confirmed: nothing tree-like adds ranking skill here; sk-huber's +0.08 is the lone glimmer. Note ev_best_threshold_rule ≈ 0.8–0.9%/trade for all clfs vs take-all mean +1.13% — thresholding DESTROYS value relative to blindly taking everything.

---

## Iteration 2 — Permutation nulls: is any of that real?

**Hypothesis H2.** If ANY family+target beats shuffled-label noise (perm p ≤ 0.10), an edge may exist worth pursuing; otherwise raw-feature modeling on this dataset is fitting air.

**Test.** `iter2_permutation_nulls` → proper empirical one-sided permutation p-values, 200 label shuffles per config (shuffling breaks X↔y but keeps marginals; still purged CV each time).

**Results.**
| model [metric] | real score | perm p | verdict |
|---|---|---|---|
| logreg_strong [auc] | 0.402 | 0.78 | noise |
| xgb_clf_shallow [auc] | 0.445 | 0.90 | noise |
| ridge [ic] | +0.041 | 0.37 | noise |
| xgb_reg_huber [ic] | −0.105 | 0.80 | noise (anti-skill also indistinguishable from noise) |

**Conclusion so far:** with all 78 collinear price features and ~83 usable rows, NO model demonstrates ranking skill above label-shuffled noise on either target. The take-all dip strategy's profit comes from SPY's upward drift during dips (base-rate effect), NOT from any learnable selection signal in these features — at least not linearly/treewise recoverable at this sample size. Next: stop throwing families at the wall; test DOMAIN PRIORS (economic hypotheses about WHEN dips rebound) as explicit conditional rules instead of letting models hunt freely. Also still owed: huber_sk permutation check.

---

## Iteration 3 — Domain priors as pre-specified conditional hypotheses

**Hypothesis H3.** Textbook dip-buying conditions separate winners from losers better than free model search: calm-vol dips rebound more; above-200dma dips are uptrend pullbacks (not knives); trending markets (high ADX) continue after dips; deeper stretch = bigger snap-back.

**Test.** Four PRIOR-FIXED median splits on TRAIN only (features/directions/hypotheses written down in `experiments/__init__.py::PRIOR_FEATURES` before running), each with a permutation p-value on group-mean-return advantage. Plus owed perm-check for sklearn-Huber IC from iter 1.

**Results.** huber_sk IC +0.083 → **p=0.259, noise**. Slices: vol_pct LOW underperforms HIGH by −2.1%/trade (**p=0.026 — opposite sign to the prior!** low-vol dips are the falling knives here); sma_dist_200 high-side advantage +1.45% (p=0.094); adx_14 high-side +1.93% (p=0.066); z_20 depth pure noise (p=0.86). Three of four priors show *something*, one backwards — classic small-sample signature where naive significance overstates reality given ~27 total configurations tried across iterations.

---

## Iteration 4 — Static gates vs take-all under purged CV

**Hypothesis H4.** Gating entries on surviving priors lifts EV-per-trade above take-all (+0.81%/trade baseline) within TRAIN folds without collapsing coverage to noise levels.

**Test.** Six gate configs measured on the same purged walk-forward folds as iter 1; medians locked on full TRAIN (flagged leak risk, fixed in iter 5).

**Results (EV/trade | win-rate | n taken / 83 covered).**
| config | total | EV/trade | win | cov |
|---|---|---|---|---|
| take_all | +67.5% | +0.81% | 65% | 100% |
| vol_low (prior said good!) | −4.7% | −0.1% | 54% | 55% |
| trend_up (≥med sma_dist_200) | +61.1% | +1.61% | 76% | 46% |
| **adx_hi (≥med adx_14)** | **+81.4%** | **+1.99%** | 76% | 49% |
| vol+trend | +35.1% | +1.40% | 72% | 30% |
| all_three | +23.6% | +2.36% | 80% | 12% (n=10 — too thin to trust) |

ADX-high gate looks best per-trade with half the trades; direction matches economics ('buy dips when trend is strong'). BUT: thresholds were computed over ALL train rows → mild within-CV lookahead; and this was ONE of six configs tried post-hoc-ish. Needs leak-free revalidation before any claim.

---

## Iteration 5 — Leak-free gate validation + permutation + multiplicity ledger

**Hypothesis H5.** The ADX-gate EV advantage survives (a) fold-local medians (each fold's threshold from ITS OWN training rows only) and (b) feature-permutation testing of the EV statistic itself.

**Test.** Re-evaluate adx_hi gate under purged CV with fold-local thresholds; permute adx values within each val block (500×) to build null distribution of gated EV; maintain running count of every configuration tried anywhere in the hunt.

**Results.** Clean fold-local gate: n=38, total **+84.6%**, **EV +2.23%/trade vs take-all +0.81%**, win 76.3%. Feature-permutation p = **0.026**. Ledger: **~27 configurations tried** across iters 1–5 → Bonferroni-style bar ≈ **p ≤ 0.002**. Verdict: passes naive significance, FAILS strict multiplicity correction → classify as **suggestive**, warranting exactly one pre-registered test-set confirmation, nothing more.

---

## Iteration 6 — FROZEN candidate, single TEST confirmation (pre-registered)

**Rule frozen BEFORE touching test:** enter iff `adx_14 >= median(train_adx_14)` (= 22.12 from train rows only); baseline = take-all on identical test rows. No tuning may follow regardless of outcome.

**TEST results (n=26).**
| strategy | n | cov | total | EV/trade | win |
|---|---|---|---|---|---|
| FROZEN adx-gate | 16 | 62% | **−11.9%** | **−0.74%** | 56% |
| TAKE-ALL | 26 | 100% | +21.4% | +0.82% | 69% |

**VERDICT: FAILED.** The gate not only underperformed take-all — it selected the LOSING trades in that era. Protocol honored: no re-tuning against test. This single honest touch is worth more than ten iterations of CV-mining; had we tuned freely against these 26 rows we'd have 'found' something and shipped noise.

---

## Iteration 7 — Era diagnostic: WHY did it fail? (descriptive, zero fitting)

**Hypothesis H7.** The ADX relationship is regime-specific and flips sign across eras, making any fixed threshold learned from one era unstable.

**Test.** Within-block date terciles × TRAIN-locked threshold; report hi/lo ADX mean returns descriptively per era for both blocks.

**Results — hi-minus-lo ADX spread by era:**
| block | early | mid | late |
|---|---|---|---|
| TRAIN 1994–2017 | **+3.05%** | **+2.03%** | +0.54% |
| TEST 2017–2023 | **−2.46%** | **−5.83%** | −4.55% |

The spread doesn't merely decay — it **inverts**, monotonically getting worse through the sample. High-ADX dips were safe havens in the pre-2017 world and landmines after (post-2017: strong trends = momentum crowding/index-level moves where 'dips' in high-ADx names kept falling; low-ADX choppy names mean-reverted instead). Note also take-all itself degraded: TRAIN eras +0.7→+1.8%, TEST late-era NEGATIVE (−0.8%) even unfiltered, consistent with the earlier finding that the untouched 2024–26 validation window runs at −1.6%/trade. The dip-buying base-rate edge itself is era-dependent, independent of any model.

H7 CONFIRMED → iteration 6's failure was structural instability, not bad luck on one threshold value.

---

# FINAL SUMMARY (iterations used: 7 of 10 budget)

**What we were asked:** find a setup predicting y_meta/y_ret more accurately than baselines using train/test only.

**Answer, stated honestly: NO robust predictive edge exists in the current feature set at this sample size.** Evidence chain:
1. All five model families on all 78 features score BELOW coin-flip AUC / ~zero IC under purged walk-forward CV (iter 1); none beat label-shuffled noise at p≤0.10 (iters 2, 3a).
2. Pre-specified economic priors produced three suggestive slices but with reversed-sign surprises and post-multiplicity weakness (iter 3).
3. The best-looking candidate — ADX-high entry gate, +2.2%/trade vs +0.8% take-all inside TRAIN (iter 4/5, perm p=0.026 but Bonferroni bar ≈0.002 across ~27 tries) — **failed its single frozen test-set confirmation decisively** (−0.74% vs +0.82%, iter 6).
4. Era diagnostics show WHY: the ADX–return relationship flips sign across eras (+3%→−5%), so no static threshold generalizes; even unfiltered dip-buying degrades to negative EV in recent eras (iter 7), matching the untouched-validation-window behavior noted earlier.

**What DOES hold up (and is worth more than any model here):**
- Dip signals have positive average expectancy ONLY as an era-contingent base-rate effect (~+0.8–1.1%/trade in favorable regimes), not because features can pick better trades within them.
- Regime awareness beats selection models on this dataset: the signal's profitability tracks broad market phases more than anything computable from the current price-derived feature library at n≈140 rows.

**Recommended next steps if continuing (each would need fresh data or bigger samples, not more mining of this one):**
- Add cross-sectional/macro regime features per Drift_ml_notes plan (credit spreads, breadth, VIX term) — current X is single-asset price-only, which provably cannot distinguish the eras above.
- Multi-ticker panel (the 140 SPY rows are ~1 correlated process; 20 tickers × same history ≈ genuinely more independent observations for gate stability testing).
- Treat ANY future 'edge' claim as requiring: pre-registration + purged CV + permutation p ≤ 0.002-ish after ledger correction + ONE frozen confirmation touch. The protocol in `experiments/harness.py` enforces all four mechanically.

**Artifacts:** `experiments/harness.py` (purged walk-forward CV, model registry, permutation tools, test-touch gating), `experiments/__init__.py` (iter0–7 experiment functions, runnable via `python -m experiments.harness --exp <name>`), cached dataset under `.agents/cache/`. Validation window 2024–2026 never read by any code path here; TEST touched exactly once (iteration 6) as pre-registered.

---

# PHASE 2 — Multi-ticker sector panel + PIT fundamentals (new user protocol)

New instruction: pull S&P names grouped by SECTOR, re-cut splits as
TRAIN = signals 2000-01-01..2023-12-31, TEST = 2024-01-01..2025-12-31,
HOLDOUT = anything signaled in 2026+ EXCLUDED ENTIRELY (never read), and wire in
fundamental data via the project's `Fundamental` dataclass stack incl. forward-ish
multiples. New code lives in `experiments/multi_panel.py`, `experiments/backfill_universe.py`,
and iter8/iter9 functions in `experiments/__init__.py`.

## Universe & sectors (locked before any outcome was seen)

| Sector | Tickers |
|---|---|
| mega_cap_tech | AAPL MSFT GOOGL AMZN NVDA META |
| semis | AMD INTC QCOM TXN MU |

SPY itself feeds `market_close=` into every ticker's build_dataset so the previously-empty
cross_sectional bucket now populates (corr_market_60, beta_252, downside_beta, resid_ret_*, resid_z —
7 extra features; note this stricter NaN policy drops ~28% of rows vs no-market runs since beta needs
252 bars of aligned history — documented tradeoff: richer X, fewer rows).

## Fundamentals wiring (PIT-safe by construction)

- **Backfill**: `backfill_ticker()` per universe member for FY2000–2025 into the existing SQLite
  cache (~12 min total, run as background job; log at .agents/scratch/backfill.log). GOOGL only has
  10 filings (early Google years predate reliable XBRL extraction), META 12 (IPO-era gaps) — coverage
  is honest about what EDGAR actually holds, not padded.
- **Point-in-time merge** (`attach_pit_fundamentals`): for EVERY signal row, latest cached 10-K with
  `filing_date <= signal_date` supplies gross/operating/net/FCF margins, debt-to-equity, current ratio,
  EPS, revenue. Position-based iteration because panel index has duplicate dates across tickers.
  Coverage after backfill: 1023/1276 rows overall; TRAIN median ~56%, floor 22% (GOOGL/META early years);
  428/980 train rows have NO filing yet — NaNs stay NaN (trees handle natively; never imputed silently).
- **Multiples**: trailing P/E = signal-day close / PIT diluted EPS, earnings yield = inverse. These use
  ONLY information known at t. **"Forward" multiples are proxies, NOT consensus estimates**: true vintage
  analyst forecasts need paid data (flagged in Drift_ml_notes.md as such). Instead we compute, from the two
  most recent PIT-visible filings only: eps_growth_pit and a naive next-year extrapolation
  fwd_eps_proxy = eps*(1+growth), plus fwd_pe_proxy off the same denominator. Clearly labeled proxy columns
  so nobody mistakes them for street estimates.

## Split protocol implementation (`_make_splits`)

Boundary purging both directions: 4 train rows whose [signal..t_exit] span crossed into TEST were dropped
(labels would peek at test-era outcomes); 7 test rows crossing past 2025-12-31 into holdout territory dropped
(test metrics contain zero post-2025 info); 43 holdout-era signal rows excluded entirely. All datetime math
runs tz-naive on BOTH sides (yfinance index is America/New_York-aware; mixed-tz comparisons raised TypeError — fixed).

## Iteration 8 — Panel take-all baselines (no models; what must an edge beat HERE?)

TRAIN n=980 (2000-01→2023-11): win 57.1%, EV/trade **+0.68%**, total +670% simple-summed.
TEST  n=84  (2024-01→2025-11): win 60.7%, EV/trade **+2.04%** (AI-era mega/semi dip-buying was richly rewarded).

Per-sector TRAIN: mega_cap_tech +1.11%/trade vs semis +0.28% — sector matters even unfiltered.
Per-ticker TRAIN spread (-1.19% AMD … +2.47% NVDA) shows NAME choice dominates everything below;
and the ranking SHUFFLES across eras (AMD -1.19% train → +8.54% test; QCOM +1.63% → -3.84%) — same
era-instability signature as iteration 7's SPY finding, now visible across 11 names instead of one.

## Iteration 9 — Does the ADX-high gate replicate across the panel? (the honest test)

Phase 1 left one suggestive candidate (ADX≥median entry filter, SPY-only, failed frozen confirmation).
H9: if it replicates ACROSS tickers under purged walk-forward CV with fold-local thresholds inside TRAIN,
its SPY failure was single-name noise; if not, era-instability/generalization-failure stands confirmed.

Setup: 4 usable date-ordered folds over the pooled panel (~784 covered rows), cross-ticker DATE purging
(drop any training row whose t_exit overlaps a val block's first signal date REGARDLESS of ticker —
correlated selloffs span names simultaneously), fold-local median thresholds from each fold's own train
block only, 500 feature-shuffle permutations for the p-value. TEST/HOLDOUT never enter threshold selection.

**Results.** GATE: n=387, EV/trade **+1.03%**, win 59.2%. TAKE-ALL on identical covered rows: **+1.26%**, 59.9%.
Permutation **p = 0.712 → pure noise**. The gate is WORSE than doing nothing, and its per-ticker composition
is incoherent (MU +4.0%, AMZN +3.9% but META -2.4%, GOOGL -0.8%). H9 answered decisively AGAINST replication:
the ADX 'edge' was an artifact of one ticker's era, exactly as iteration 7's diagnostic predicted.

## Phase-2 conclusions

1. With ~10x more observations (980 vs 103) the same methodology still finds NO selection edge over take-all;
   sample size wasn't the binding constraint — signal absence in these features for this universe/era mix is.
2. Sector grouping itself carries real information (mega-tech dips rebounded harder than semi dips in TRAIN),
   but it's descriptive regime context, not a tradeable selector at these effect sizes.
3. PIT fundamentals are now wired cleanly for future work; their incremental value remains untested by design
   (testing them would require choosing which fund_* columns enter a model = another selection round against
   permutation nulls; deferred until there's a hypothesis worth that scrutiny, per protocol).
4. Protocol honored throughout: holdout rows excluded from every code path; test used only descriptively in
   iter8 baselines (never for selection); all thresholds fold-local or train-only; permutations reported.
