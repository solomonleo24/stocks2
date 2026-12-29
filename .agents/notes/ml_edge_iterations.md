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

## Phase 2b — Quarterly data layer (10-Q ingestion + PIT union) — DATA WORK, NO MODEL RUNS

User hypothesis: trailing multiples built from TTM (recent-filing vs prior-filing
earnings) separate *dislocated* stocks (earnings falling, price lagging) from
genuine *revaluations* (earnings outrunning price); 10-K-only annual granularity
is too coarse, so backfill 10-Qs for sub-annual resolution and stash text sections
for future NLP/RAG use. Protocol unchanged: this section only adds DATA plumbing —
no feature has been selected/tested against any split yet (that would need its own
pre-registration per the locked protocol above).

**What was added (all under src/, tests green: 206 passed):**
- `quarterly_fundamentals` table in data/stocks.db — SAME DB as annual rows but a
  SEPARATE table on purpose: existing annual-only code paths (pit.get_fundamental_as_of,
  multi_panel.attach_pit_fundamentals, eps_growth_pit / fwd_pe_proxy) keep their exact
  iter-8/9 semantics; nothing silently starts reading quarterly values. Keyed by
  (ticker, period_end_date); amended filings replace rather than duplicate.
- Per-period XBRL basis handling (verified live, edgartools >=5.58): income-statement
  frames expose "YYYY-MM-DD (Qn)" single-quarter AND "(YTD)" columns — BOTH stored
  (`revenue`, `revenue_ytd`, etc.). Balance-sheet items are instants. Cash-flow frames
  are YTD-only in practice → ocf/capex/fcf stored YTD-basis (documented in-table).
  TTM = sum of four consecutive `_q` rows; standalone quarters = diff YTD rows.
  Verified NVDA: Q2_q == FY-Q2_YTD − FY-Q1_YTD exactly; EPS×shares ≈ net_income ✓.
- Text sections per filing: Part I Item 2 MD&A + Part II Item 1A risk-factor updates
  (the two that actually change each quarter) into the same table for future RAG use.
- Metadata quirk handled: CompanyReport.period_of_report degrades to None on large
  inline-XBRL filers (SGML >1MB fallback); extraction reads EntityFiling._filing first.
- `src/fundamentals/pit.py::get_filings_as_of(ticker, as_of, limit)` — PIT-safe UNION
  read across annual+quarterly tables ordered by filing_date (never sees future filings).
  This is the primitive for any future fund_ttm_* feature work.
- CLIs: `python -m src.fundamentals.cli_backfill_quarters AAPL --start-year 2015`;
  universe runner `python -m experiments.backfill_universe_quarters` (same SECTORS as
  backfill_universe.py, idempotent skip of cached periods; log → .agents/scratch/backfill_quarters.log).

**Suggested next-step features when hypothesis testing begins (NOT yet run):**
fund_ttm_revenue/fund_ttm_eps from get_filings_as_of at signal date; multiples vs
signal_close (already stored per row); dislocation screen = TTM-EPS growth sign vs
trailing-multiple change. First test must be pre-registered + permutation-gated per protocol.

Known limitation: edgartools native TTMCalculator exists (edgar/ttm/) but we keep our
own rows because the project DB must stay self-contained and PIT-keyed by filing_date.

---

# PHASE 3 — Fundamental TTM/multiple features: isolation vs peer-relative (iters 10–13)

User hypothesis (H-track): trailing-multiple dynamics built from TTM fundamentals separate a
**DISLOCATED** stock (earnings falling while price lags / multiple already compressed) from one
going through a genuine **REVALUATION** (earnings outrunning price). Annual-only granularity is too
coarse → 10-Q backfill first (Phase 2b), then feature + evaluate under the SAME locked protocol:
pre-specified directions, fold-local thresholds inside TRAIN purged folds, permutation p-values,
multiplicity ledger carried forward. Additive from Phase-2 state (best surviving candidate = nothing;
bar to beat = iter8 take-all on identical covered rows). TEST read EXACTLY ONCE (iter13, descriptive);
HOLDOUT never touched by any code path below.

## Data layer status at run time
Quarterly backfill COMPLETE for all 11 universe tickers (`.agents/scratch/backfill_quarters.log`):
389 filings, periods 2015-03→2026-10, idempotent reruns available via
`python -m experiments.backfill_universe_quarters`. Feature builder
(`experiments/fund_features.py`, cached `.agents/cache/fund_features.pkl`) serves every row through
filing_date-keyed PIT slices — same rules as `pit.get_filings_as_of` (which now also unions
fiscal_year/quarter_label columns so YoY same-quarter matching works).

**Feature families (14 columns).** Isolation (`ff_*`, each ticker's own trajectory): revenue & EPS
YoY same-quarter growth, acceleration (Δ of Δ), quarterly net-margin delta, TTM earnings yield /
P-E vs signal-day close (sum of ≤4 single-quarter XBRL values), TTM EPS growth. Peer-relative
(`prz__*`): sector-mate MAD-z of six sources over a PAST-ONLY 60d window, ≥3 siblings (window params
locked on COVERAGE DENSITY before any outcome was read; sibling values come from their own earlier
signal rows → no lookahead possible).

## Iteration 10 — coverage map (no outcomes read)
TRAIN coverage: isolation 30–36% of rows (first values ≈2015H2–2017, gated by backfill start + the
≥8-quarters-needed-for-TTM rule); peer-z 21–36%. Distributions sane (median trailing P/E 16.4, median
TTM EPS growth +24%). Key structural fact surfaced HERE, before testing: fundamentals-covered TRAIN
rows are era-skewed recent, so covered-take-all runs ~+1.0–1.5%/trade vs +0.68% panel-wide — every
gate below is judged against its OWN covered take-all, not the headline number.

## Iteration 11 — ISOLATION gates (fold-local medians, purged folds, perm p = 500 within-val shuffles)
Covered n≈196/980 train rows; 4 usable folds. Gated EV/trade | win | perm p:

| feature (direction pre-specified "high") | EV/trade | win | take-all same rows | perm p | verdict |
|---|---|---|---|---|---|
| ff_eps_yoy | +1.78% | 63.0% | +1.46% | 0.416 | noise |
| ff_rev_yoy | +1.16% | 62.0% | +1.46% | 0.618 | noise |
| ff_accel_eps | +2.14% | 64.2% | +1.38% | 0.140 | noise |
| **ff_margin_delta_q** | **+3.07%** | **68.4%** | +1.46% | **0.030** | suggestive (see below) |
| ff_ttm_earnings_yield | +1.23% | 58.9% | +1.46% | 0.590 | noise |

The lone survivor — quarterly margin REPAIR direction, exactly the user's "revaluation" signature —
passes naive significance but is one of 5 slices tried; ledger now ≈39 configurations → strict bar
≈p≤0.001. It fails that bar on arrival.

## Iteration 12 — PEER-RELATIVE gates (same protocol on prz__*)
Covered n≈148–267; take-all same rows +1.0–1.3%/trade:

| feature (direction pre-specified) | EV/trade | win | perm p | verdict |
|---|---|---|---|---|
| prz_ff_eps_yoy (high) | +0.44% | 56.2% | 0.842 | noise |
| prz_ff_rev_yoy (high) | +2.19% | 64.1% | 0.226 | noise |
| prz_ff_margin_delta_q (high) | +1.28% | 62.2% | 0.580 | noise (WEAKER than isolation twin) |
| prz_fund_pe_trailing (LOW = cheap vs peers) | +1.58% | 61.8% | 0.396 | noise |
| prz_ff_ttm_earnings_yield (high) | +2.39% | 64.1% | 0.134 | noise |

Comparative finding (descriptive, no selection): the ISOLATION family dominated its peer twins where
either showed anything — margin repair was 2.4x stronger in absolute terms than sector-relative; and
peer-normalizing EPS momentum DESTROYED it (+0.44% vs +1.78%). Relative-cheapness-vs-peers is the one
peer feature holding a positive direction but at p=0.396 it's indistinguishable from noise pre-correction.

## Iteration 13 — single frozen TEST read (era-stability diagnostic, iter7 role)
Median-split slice EV, TRAIN → TEST (TEST never used for any choice above; n_test≈42/slice):

| feature | dir | TRAIN | TEST | note |
|---|---|---|---|---|
| ff_eps_yoy | high | +1.82% | +2.48% | stable-ish positive |
| ff_rev_yoy | high | +0.93% | +2.84% | stable-ish positive |
| ff_accel_eps | high | +2.65% | +0.62% | decayed ~4x |
| **ff_margin_delta_q** | high | **+2.60%** | **+0.79%** | survivor shrank to ~⅓ — below covered take-all in TEST era |
| ff_ttm_earnings_yield | high | +1.61% | +0.65% | decayed |
| prz_ff_eps_yoy | high | +0.81% | −1.64% | SIGN FLIP (iter7 instability signature) |
| prz_fund_pe_trailing | low | +2.01% | +2.33% | most ERA-STABLE direction on the board |

## Phase-3 conclusions
1. **No robust selection edge from fundamental TTM/multiple features at these effect sizes.** The
   iter-11 margin-repair gate (+3.07%/train, p=0.030) fails both bars that killed ADX in Phase 1:
   multiplicity-corrected significance (~39 configs tried → ≈0.001) AND era stability (TEST +0.79%,
   inside noise of its covered baseline). Same structural story as iters 6/7/9, now with fundamentally
   richer X — sample size and feature richness were not the binding constraint.
2. **The user's dislocation-vs-revaluation framing produced the right FEATURES but no tradeable
   selector**: absolute margin repair and YoY growth directions are economically coherent and mostly
   positive-signed across eras, yet too weak relative to the era-dependent dip base-rate to gate on.
3. **Isolation > peer-relative here** — a genuine comparative result: normalizing against sector mates
   removed signal rather than adding context (n≈5–6 siblings per window is thin; multi-ticker panels
   with deeper sectors might revisit this, cf. Phase-2 next-steps).
4. Most era-stable single observation worth remembering for FUTURE pre-registration only (NOT acted on):
   dips in names CHEAP vs peers (low prz trailing P/E) held sign AND magnitude across both eras
   (+2.01% / +2.33%) though p=0.396 on TRAIN folds — needs ≥3x more observations before any test.

## Protocol compliance & artifacts
Selection used TRAIN purged walk-forward folds exclusively; all thresholds fold-local; every claim
permutation-tested; ledger updated (~27 prior + iter9's 2 + 10 new = ~39); TEST touched exactly once
(iter13), descriptively, after all directions/params were frozen; HOLDOUT excluded everywhere; feature
cache rebuilds are deterministic from data/stocks.db (`python -m experiments.harness --exp iterNN_...`
reproduces every table above; delete .agents/cache/fund_features.pkl to force recompute).

**Supervised model round deliberately NOT run**: protocol says models come only after slice-level
iterations surface something passing the corrected bar — nothing did, and fitting families onto a
p=0.030 shriveling candidate would be mining noise (the exact failure mode iterations 1–6 documented).

---

# NOTE: phase 5 (sector-index dislocations, iters 16–19) lives in ml_phase5_dislocations.md.

# PHASE 4 — Ticker-agnostic normalization + fundamentals combo (iters 14–15)

User hypothesis H14: dimensionless quantities beat raw levels — normalizing price features
against current OHLCV (e.g. EMA(k)/close-style ratios, PIT z-scored liquidity) and putting
fundamentals on a comparable normalized footing makes rows across tickers/eras poolable, so
one model learns high-level patterns instead of ticker-specific ones; combining normalized
fundamentals with price features should improve over the base model.

## Normalization audit & ladder (locked in `experiments/phase4.py` BEFORE any model run)
Most shipped features were already scale-free (returns, sma_dist_*=(c−sma)/sma, ATR-normalized
macd_hist, oscillators, betas/corrs, obv_slope fraction). Three fixes:
- **Bucket B (ticker-SIZE units)**: `dollar_vol`, `amihud` → own-history PAST-ONLY PIT z-scores
  over trailing ~1260-day windows (`n_dollar_vol_z`, `n_amihud_z`; computed from daily bars,
  sampled at signal rows; min 252d warmup). Cross-sectional-rank variants built as diagnostics
  only — they degenerated (median rank ≈1.0 because dip days rarely coincide across names),
  confirming why they stay OUT of every model set.
- **EMA additions** (user request, same construction as sma_dist_*): `ema_dist_{20,50,200}` =
  (close−EMA_k)/EMA_k, ≥5×window-bar convergence floor; coverage 96–100% on TRAIN.
- **Fundamentals**: ratios/growth/yields kept dimensionless; raw-dollar EPS/revenue columns and
  raw trailing/fwd P/E EXCLUDED by design (blow up near zero earnings); fwd proxy converted to
  `n__fund_fwd_ey` = fwd_eps_proxy/close; fold-local [1%,99%] winsorization + train-median
  imputation + missingness indicators inside CV (all stats fitted per-fold's train block only).

Feature ladder with ONE change per step: S0_raw_price(85 shipped) → S1 swaps the 2 size-unit cols
(normalization only) → S2 adds 3 EMA distances → S3 adds 9 normalized fund columns (97 total).
Models pre-specified before running: logreg_strong(y_meta,AUC), ridge & huber_sk(y_ret,IC).
Trees excluded per iter1/2 evidence. Purged cross-ticker-date folds over TRAIN ROWS ONLY — TEST
was not in the frame for any of this iteration.

## Iteration 14 — audit (no outcomes read)
980 TRAIN rows, 4 usable purged folds (196-val each). New-column coverage/sanity all sane
(z-scores roughly N(0,1)-ish medians within ±0.6; fund block median coverage 56%).

## Iteration 15 — pooled-panel model ladder (TRAIN purged CV, covered n=784/config)
| set | logreg AUC (p) | ridge IC (p) | huber IC (p) |
|---|---|---|---|
| S0_raw_price  | 0.539 (0.010) | +0.052 (0.060) | +0.016 (0.365) |
| S1_norm_price | **0.540 (0.005)** | +0.064 (0.045) | **+0.053 (0.065)** |
| S2_norm_ema   | 0.541 (0.010) | +0.065 (0.035) | +0.062 (0.025) |
| S3_full       | 0.537 (0.025) | **+0.076 (0.010)** | +0.069 (0.030) |

**Findings.**
1. **Normalization helps consistently**: every head improves or holds from S0→S1; the biggest
   mover is huber_sk (+0.016→+0.053 IC, p 0.365→0.065 — its iter-1 SPY-only self was pure noise,
   pooled+normalized it becomes borderline-suggestive). The user's mechanism appears real in
   direction: size-unit columns were actively hurting linear pooling.
2. **EMA additions are ~neutral** (S1→S2: +0.001 AUC / ±0.001 IC for linear heads; huber +0.009).
   Not harmful, not a driver — the trend info was already recoverable from sma_dist_*/macd features.
3. **Fundamentals add the most regression signal**: ridge hits its best-ever panel IC here
   (+0.076, p=0.010) and huber +0.069 (p=0.030); but logreg AUC DROPS with fund columns (dilution),
   so the gain is specifically in return-magnitude ranking, not win/loss classification.
4. **None passes the corrected bar.** Ledger now ≈39+12 = **~51 configs → strict bar ~p≤0.002**;
   the best phase-4 p-values are 0.005–0.030. All "SIGNAL?" flags are naive-significance only.
5. **Era diagnostics repeat the iter-7 signature**: OOF IC concentrates almost entirely in era 1
   (2004–2011: +0.13…+0.22), eras 2–3 hover near zero or flip for the linear heads (huber is the
   one consistently positive across all three eras). Whatever weak skill exists is era-dependent —
   exactly the structural instability that killed ADX at frozen confirmation (iter 6/9).

**Verdict H14: PARTIALLY SUPPORTED as a data-engineering result** (normalization measurably helps
linear pooling; fundamentals-on-equal-footing adds return-ranking signal) **but NOT as an edge claim**
(nothing survives multiplicity correction, and era instability remains unmitigated). Per protocol no
frozen TEST confirmation is warranted yet — the candidate must first clear ~p≤0.002 on fresh folds.

## Protocol compliance & artifacts
TEST untouched by every phase-4 code path (frame restricted to splits.train before folds built);
HOLDOUT excluded everywhere; imputation/winsorization/scaling fitted per-fold-train-only; 200
label-permutations per config; log → `.agents/scratch/iter15.log`. Code: `experiments/phase4.py`
(ladder, transforms, panel CV runner), iter14/iter15 in `experiments/__init__.py`; cache
`.agents/cache/phase4_norm.pkl` (delete to force recompute). Known wart: huber_sk lbfgs hits
max_iter=500 on some folds (pre-existing behavior from iter 1; left unchanged — retuning mid-track
would be selection). Next-step candidates needing FRESH pre-registration, not more mining here:
(a) nonlinear head (xgb shallow) on S3 only — one config, pre-declared direction 'high IC';
(b) deeper sector universe so cross-sectional normalization has real same-day peers;
(c) macro-regime features per Drift_ml_notes (the era-instability is the binding constraint).
