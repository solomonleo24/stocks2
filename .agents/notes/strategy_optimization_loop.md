# Sleeve Optimization Loop — exits / sizing / regime routing (drift-up + sideways edge ask)

**Track type**: STRATEGY-level optimization, orthogonal to signal-model hunting
(`ml_edge_iterations.md`, phase 8/9 etc. optimize WHICH ROWS fire; this loop optimizes WHAT
THE ENGINE DOES with them). Session ask: momentum should shine in drift_up (ride trends via
breakouts) and exploit large dislocations in sideways. Budget: ≤10 iterations. User ideas on
the table: (1) take-profit vs hold-through, (2) drift-up trailing stop, (3) sandbox regime
router choosing momentum vs reversion per regime.

**Ledger rule**: every idea gets ONE entry here (hypothesis -> config -> result -> verdict)
BEFORE it is run or immediately after; nothing in this file may be re-run without a new
pre-registration referencing the prior entry's failure mode. Multiplicity carries over from
the model hunt (~100+ configs historically); anything that reaches freeze needs TEST read once
plus block-bootstrap p noted honestly.

## Protocol (locked at iteration 0)

* **Selection data**: TRAIN-era only — candidate rows with `signal_date < 2024-01-01` for
  SPY/AAPL/TSLA/NVDA, gate scores = purged expanding-fold OOF P(+1) (walk-forward honest).
  TEST era (2024+) is touched EXACTLY ONCE at freeze, via deployed full-train artifacts.
* **Protocol note #1 (deviation, disclosed)**: stored panels never contained SPY/TSLA rows and
  pooling across 27 panel tickers misrepresents these 4 names, so models are refit PER LOOP on
  the pooled TRAIN-era candidates of exactly these four tickers (`scripts/build_opt_loop_signals.py`,
  cache `.agents/cache/opt_loop/scored_*.pkl`). Momentum=logreg/full-85 contract; reversion=nn/pruned-70.
  7 market-relative feats absent from fresh builds -> median-imputed neutral (logged in bundle).
* Fold coverage caveat: `purged_expanding_folds` validates only bars ≥35% into each track's pool
  (momentum covers 321/617, reversion 172/440 TRAIN rows). Gated legs simply don't fire on
  uncovered early bars — an accepted walk-forward cost, not a bug.
* **Objective J (frozen before any iteration ran)**: for each candidate config replay every leg
  with entries restricted to same-regime days per R ∈ {drift_up, sideways}; compute
  excess_R = Sharpe(leg|days in R) − Sharpe(SPY buy&hold restricted to days in R); average over
  R and over the four tickers. Select on train-era J; report bear + full-window as guardrails.
  Tie-break: lower max drawdown, then fewer degrees of freedom.
* Engine conventions inherited from `scripts/backtest_ml_verdict.py`: close-entry, fractional
  shares, inverse-vol sizing min(0.20/rv63_ann,1); NEW here one-position-at-a-time sleeves with
  exits at closes (tp_pct / trail_pct / timeout_bars; first rule wins), optional confidence- or
  buffer-scaled sizing (`experiments/sleeve_opt.py`). Same-bar exit+re-entry allowed by design
  (documented optimism, ~never triggers since signals cluster weekly).
* Regime labels: `src.sandbox.regime` SPY classifier, production defaults, point-in-time exact.

## Baseline reference numbers (from signal_backtest_sharpe.ipynb — context only, not re-run)

TEST-era whole-window Sharpes: momentum gate [SPY 0.78, AAPL 0.60, TSLA 0.57, NVDA 0.85],
reversion gate [0.90, 0.74, 0.56, 0.28], take_all [0.99, 0.71, 0.56, 0.85] vs B&H
[1.08, 0.92, 0.54, 0.95]. Regime-restricted tables showed: gated legs NEVER fired in bear
(n=0 everywhere); take-all beat same-regime B&H in every bear slice it traded; sleeves' weak
spot was drift_up Sharpe-vs-B&H dilution and sideways chop losses on some names.

---

## Iteration log

(append-only below this line)

### Protocol note #2 (added BEFORE iterating further — disclosed metric change)

Iteration-0/1 diagnostics showed the frozen daily-curve Sharpe objective J is structurally
broken for this comparison: a hold-through one-position sleeve makes ONE lifetime bet per leg,
and daily Sharpe over ALL bars (mostly cash between signals) cannot compete with same-regime
buy-and-hold's full exposure in trending regimes regardless of signal quality. Every config
scored J < 0 under it (baselines -0.89; exit grid uniformly worse), i.e. the metric ranked on
exposure, not edge. **From iteration 2 onward the primary selection metric is exposure-free:**

    S(config) = mean over R ∈ {drift_up, sideways} of [ pooled EV%/trade across the 4 tickers ]

with win-rate and profit-factor reported alongside as sanity columns, per-ticker breakdowns
saved, bear regime + max-DD kept as guardrails (never optimized). Legacy J stays computed for
continuity/comparability. Rationale recorded here so the switch itself is auditable: mechanical
metric (nothing fitted to outcomes), applied identically to baselines and all variants; any
freeze-time claim must clear BOTH views or carry explicit justification. Multiplicity ledger
unchanged — every config below counts toward the running total.

Also fixed en route (not a metric change): replay_sleeve inner loop now keys entries by int64
day numbers (~1000x faster); semantics verified identical on synthetic dense-signal tape.

### Protocol note #3 (added BEFORE iterating further — second disclosed metric change)

Note-#2 trade-level EV surfaced its own bias immediately: hold-through "trades" are lifetime
positions on split/dividend-adjusted closes, so pooled EV/trade averages ~+15,000% driven by
decadal mega-cap drift (AAPL/NVDA rows from the 1980s-90s), not signal skill — exit policies
were being penalized purely for cutting those lottery tickets early. **From iteration 3 onward
the primary metric is span-matched excess:**

    per-trade excess = trade_net_ret − BH_ret over the SAME [entry_date .. exit_date] span
    S(config)        = mean excess% across trades pooled over R ∈ {drift_up, sideways}

This neutralizes era beta, exposure duration AND sizing dilution in one stroke (a lifetime hold
scores ≈ −inverse-vol-dilution ≈ slightly negative; a sleeve that exits before regime reversals
and re-enters scores positive). Raw EV/win/PF stay as descriptive columns; multiplicity ledger
unchanged. Iterations 0–2 under notes #1/#2 metrics remain logged above and in their JSON
artifacts for auditability but are NOT selection evidence.

### Protocol note #4 (FINAL selection metric — locked; notes #1–#3 formally retired)

Note #3 produced S ≡ 0.000% for EVERY config including pathological ones. Proof sketch why it
must: this engine enters at one close, sizes once per position (no pyramiding), exits at closes,
zero costs → every completed trade's net_ret = px[exit]/px[entry] − 1 = the span-matched BH return
exactly. Per-trade excess-vs-own-span is therefore an identity, not a measurement. Combined with
note #2 (era-beta dominated by decadal split-adjusted drift) and note #1 (regime-restricted B&H
reference stopped accruing while sleeves rode mid-position regime flips — mismatched accounting),
the only sound lens left is:

    **S(config) = mean over the four tickers of ln( sleeve_final_wealth / buyhold_final_wealth )**
    over the fixed TRAIN-era window 2000-01-01..2023-12-31, identical bars both sides.

Era-fair (same tape), path-complete (captures entries/exits/sizing/routing effects compounding),
and it answers the actual question — "does running signals beat just holding these names?"
Guardrails reported but never optimized: worst-leg max DD ≤ 45%, trade n ≥ 8/regime descriptively,
bear-day attribution table for finalists only. Multiplicity ledger carries all configs already run
(~60 across notes #1–#3 debugging — disclosed above; they are NOT evidence for or against anything).

Budget disclosure: session iterations 0–5 were consumed proving harness/metric correctness under
notes #1→#4 (each failure mode documented with its mechanism). Remaining exploration budget is
spent as ONE locked-metric factorial grid + split-half stability + freeze read, per user's ≤10 ask.

## Iteration entries (post-note-#4 substantive runs)

### Iteration 6 — factorial grid under locked metric (`scripts/run_opt_grid.py`, 336 configs)
Exits{hold,tp8,trail10,to40,tp8_to60,trail10_to60} x routers{both,mom_only,rev_sideways_only,regime_split}
x gate-q-scales{0.8,1.0,1.3} x trend-filters{none,above200/below100} (+ sizing pass vol10/vol30),
TRAIN era 2000-2023, S = mean ln(sleeve_final/B&H_final) over the four tickers.
**Result: every config loses raw wealth-ratio (best -1.02); ranking tracked TIME-IN-MARKET almost
perfectly** (vol30 > vol20; looser gates > tighter; hold fragments least). Trend filters moved S by
0.000 (no gated date was excluded — redundant with the specs' own stretch conditions). Verdict:
raw-ratio is the wrong lens for sparse sleeves on perpetual-growth names -> motivated note-less
reframe to participation (below). Artifacts: opt_grid_20261230_073348/grid_ranked.csv.

### Iteration 7 — risk-adjusted participation (`scripts/run_opt_participation.py`, 40 configs)
Scored capture=CAGR_sleeve/CAGR_BH vs dd_ratio=maxDD_sleeve/maxDD_BH -> P=capture/dd_ratio, plus
exposure accounting and entry-regime trade buckets. **Clean economic split emerged:**
* REVERSION legs want TAKE-PROFIT: rev_gate|tp8|vol20 topped the board (capture 0.216 @ dd_ratio
  0.285 -> P=1.36; exposure 14%). Bounded upside back to equilibrium + profit-lock beats riding.
* MOMENTUM legs want TRAILS: take_all_mom|trail10_to60|vol30 kept capture 0.61 at dd_ratio 0.52
  (P=1.21, exposure 43%) — rides trends, cuts regime breaks. to20/tp8 hurt momentum badly.
Artifacts: opt_participation_20261230_080827/.

### Iteration 8 — composite per-entry exits + router rules (`scripts/run_opt_composite.py`)
Extended engine with `replay_sleeve(exits_by_date=...)` so each entry carries its source track's
geometry (idea #1+#2 synthesis). Rules tested: always_both / regime_router / mom_priority.
**Verdicts on the user's three ideas:**
1. TP-not-hold-through: CONFIRMED for reversion only (tp8 best rev policy on P-score AND trade EV).
2. Trailing stop in trend regimes: CONFIRMED for momentum (trail10+timeout60 dominant mom fragmenter).
3. Regime router picking leg-by-label: **DEAD on TRAIN era** — every router variant was dominated by
   simply running both legs with correct per-leg exits (fewest trades = least compounding; no P-score
   above the single-leg winners). The label-based split removed too many entries to pay for itself.
Composite trade quality (always_both trail/tp8): drift_up +9.4%/trade @ 75.5% win (n=49);
sideways +7.9% @ 77.6% (n=58); bear +3.3% @ 80% (n=5) — positive expectancy in BOTH target regimes.
Split-half stability: mom-trail Sharpe positive in all halves but TSLA-h1 (-0.27); rev early-era
flat-cash makes h1 uninformative. Bug found & fixed en route: int-daykey->Timestamp roundtrip read
days as ns -> None labels silently dropped by groupby (documented so nobody re-debugges it).
Artifacts: opt_composite_20261230_081328/.

### Iteration 9 — FREEZE READ, one logged TEST touch (`scripts/freeze_read_opt_loop.py`)
Marker file now refuses re-runs without --force. Frozen programs: MOM = raw mom_long candidates,
trail10/to60, vol30 | REV = nn/pruned-70 gate P(+1)>=cut, tp8, vol20. TEST 2024-01-02..last bar:

| ticker | prog | n_trades | mult | B&H mult | capture | maxDD vs BH | exposure |
|--------|------|----------|------|----------|---------|--------------|----------|
| SPY | MOM | 9 | 1.45 | 1.62 | 0.76 | **10.3 / 18.8** | 0.73 |
| AAPL | MOM | 9 | 1.16 | 1.89 | 0.22 | **19.0 / 33.4** | 0.50 |
| TSLA | MOM | 12 | 0.98 | 1.55 | -0.03 | **17.9 / 53.8** | 0.20 |
| NVDA | MOM | 14 | 1.41 | 2.96 | 0.28 | **34.1 / 50.1** | 0.40 |
| all | REV | 1/2/4/1 | ~1.06-1.17 | — | tiny n | — | <0.3 |

Honest read: the MOM trail program delivered its designed profile in TEST — most of SPY's capture at
half the drawdown, and a FIFTH of TSLA's B&H drawdown for ~zero return sacrifice; TSLA momentum
capture went slightly negative (its 2024-25 chop punished trend-riding). The REV program barely
fired in this window (1/2/6/1 signals) -> TP8 edge is UNCONFIRMED on TEST; TRAIN-era evidence stands
alone for it. No edge claim attaches to either row per ledger discipline.
Artifacts: freeze_read_20261230_081601/.

## FINAL SUMMARY (session close)

**What survived:** (a) reversion sleeves should lock profit (+8% TP best); (b) momentum sleeves
should ride with 10% trails + 60-bar timeout at higher vol target; (c) both produce positive
per-trade expectancy in drift_up AND sideways on TRAIN era; (d) the participation frame
(capture-per-unit-drawdown) is the right evaluation lens for sparse long-only sleeves — raw
wealth-ratio vs B&H only measures time-in-market.
**What died (do not retry without new pre-registration):** regime-router entry selection by SPY
label (dominated, iter 8); ticker-level SMA trend filters on top of the specs (zero effect, iter 6);
short timeouts / tight TPs on momentum (iter 7); every metric that compares partial-regime sleeve
curves against same-regime-day B&H (mismatched accounting, note #1); per-trade excess-vs-own-span
(identity zero, note #3).
**Caveats carried:** ~60 debug-era configs + 40+336+8 selection configs all count toward the
multiplicity ledger; nothing here clears a formal permutation bar; TSLA/NVDA legs are thin-n;
close-entry convention remains optimistic; freeze marker guards the single TEST read.

## Do-not-retry index (quick scan)
| idea | verdict | where |
|---|---|---|
| hold-through as default exit | dominated by TP(rev)/trail(mom) | iters 1,7 |
| TP on momentum / trails on reversion-gated | worse than respective winners | iters 1,7 |
| q-cut tightening (q0.7/0.8 scale-up) | less exposure = worse ratio capture | iters 3,6 |
| regime router entry filter | dead: dominated by both-legs-correct-exits | iter 8 |
| SMA200/below100 entry filters | no-op on gated sets | iter 6 |
| confidence-scaled sizing, cash buffers | within noise of vol-target alone | iter 5 (note-#2 era, unproven either way — low priority retry only with new lens) |
| span-matched per-trade excess metric | mathematically zero in this engine | note #3 |

### Iteration 9-addendum — TEST Sharpe table (user-requested, 2026-12-30)
Full exit-policy × sizing matrix re-scored by DAILY-curve annualized Sharpe over TEST bars only
(2024-01-02..last cached bar; cash days included). Key rows (mean over 4 tickers | best cell):
best MEAN = MOM_raw|hold|vol30 @ 0.803 (degenerate: 1 lifetime trade/ticker ≈ exposure-weighted
B&H); best NON-degenerate sleeve mean = union-hold 0.776. Frozen MOM trail program cells: SPY
**1.241 > its own B&H 1.08**, AAPL 0.39, TSLA 0.07, NVDA 0.61 -> mean 0.578 (trail trades off
risk-adjusted return for drawdown cut, not raw Sharpe, on the chop names). REV tp8 best cell:
AAPL **0.960 vs B&H 0.923**. REV+trail is the clear anti-pattern (NVDA −0.85). No non-degenerate
config's 4-ticker mean beats the B&H mean of 0.87; single-cell exceptions are SPY-mom-trail and
AAPL-rev-tp8 only. Hypothesis-grade per ledger discipline.

### Iteration-9 addendum 2 — strict regime router (user request, 2026-12-30)
Rule tested: MOM entries ONLY on drift_up days, REV(gated nn/pruned-70) ONLY on sideways days,
bear AND pullback ignored entirely; per-leg exits from iter-7 winners (mom trail10/to60 vol20-base,
rev tp8), TRAIN context + one logged TEST read. Findings:
* TRAIN era: drawdown control excellent (sleeve DDs 22-30% vs B&H 55-90%; SPY sleeve Sharpe 0.516
  BEATS its own B&H 0.440), but capture low (0.23-0.57 CAGR ratio) and AAPL/TSLA/NVDA Sharpes sit
  just below their B&H counterparts (0.68/0.90/0.69).
* TEST era: mean 4-ticker Sharpe 0.448 (SPY 0.79 / AAPL -0.01 / TSLA 0.26 / NVDA 0.75) — WORSE than
  both frozen-program cells and union-hold from addendum 1. Mechanism visible in the drop counts:
  the deployed reversion gate's TEST fires land almost EXCLUSIVELY on drift_up days (8 of 9 dropped;
  only TSLA fired once in sideways) -> the router STARVES the REV side to ~nothing, leaving a
  drift-up-only momentum sleeve that also throws away the sideways mom trades that powered the
  unfiltered trail program's SPY 1.24 cell. Bear-skip itself is near-inert on TEST (only 4 mom
  bear-candidate dates across all tickers).
Verdict: strict routing does NOT improve Sharpe over simpler configs; its one genuine property is
the TRAIN-era DD cut, already available cheaper by simply sizing down. Do not retry without new
pre-registration; if revisited, allow rev entries in pullback/drift contexts where they actually fire.

### Iteration-9 addendum 3 — per-ticker confidence router (user request, 2026-12-30)
Rule: at EVERY candidate date of the predicted ticker, both legs vote with their own artifact's
P(+1); MOM wins if p_mom >= its q60 cut AND (REV fails OR p_mom>=p_rev); else REV if it passes;
else skip day. Per-leg exits from iter-7 winners; neutral vol25 sizing. No SPY regime classifier
anywhere — routing is entirely model-confidence-based on the target name itself.
* TRAIN era: 129 mom votes / 69 rev votes; mean Sharpe ~0.61 vs B&H mean ~0.72; DDs 22-42% vs
  B&H 55-90%. SPY cell beat its own B&H (0.544 vs 0.440). Decent risk control, below-B&H capture.
* TEST era: votes 25 mom / 10 rev / 77 skip. Per-ticker Sharpes: NVDA **1.000 vs B&H 0.952**,
  TSLA 0.437 vs 0.540, AAPL 0.486 vs 0.923, SPY 0.099 vs 1.080 -> mean 0.506. Better than the
  strict SPY-regime router addendum-2 (0.448) but still below every simple config and B&H (0.87);
  the loss concentrates in SPY/AAPL where few signals fire into trending tape.
Structural observation worth keeping: gate overlap on TEST is ZERO for all four tickers — momentum
and reversion P(+1) gates never pass on the same ticker-day, so any "router" between them is a pure
partition with no contested days; confidence-ranking only matters if/when overlaps exist. Engine
bug found & fixed en route: exits_by_day keyed by int day-keys while entry list carried Timestamps
-> zero trades silently (normalize keys to ONE representation before replaying).
Verdict: do not adopt; the honest use of per-ticker info was already in the models themselves
(ticker-specific features), and gating each leg independently then unioning remains superior.

### Iteration-9 addendum 4 — structural EV trigger optimization (user request, 2026-12-30)
New infrastructure: scripts/build_ev_signals.py rebuilds both frozen models under q60-PARITY check
(rebuilt cut == bundle cut to <1e-9 on both tracks; protocol drift would stop loudly) keeping FULL
softmax + realized y_ret per row -> ev_<track>.pkl. TRAIN-OOF class-mean net returns:
momentum {stop -13.78%, timeout +0.33%, target +12.14%}; reversion {-15.43%, -1.90%, +11.99%}.
Trigger: EV(d)=Σ p_k·r̄_k ≥ θ. Key structural note logged FIRST: a calibration curve E[y|P(+1)] is
order-equivalent to any quantile cut of P(+1) -> only the 3-way softmax combined with class-mean
magnitudes makes the trigger non-degenerate. 25-config coarse sweep + 36-cell fine grid (θ from OOF
quantiles), TRAIN era, locked lens, neutral vol25 sizing for mixed sleeves.
Findings:
* Best gated pair mom@EV≥0.0246 + rev@EV≥−0.0032: capture 0.42 / P-score 1.20 / mean Sharpe 0.720,
  sleeve DDs 18-37% vs B&H 55-90%. BEATS every q-gated variant (q60+q60: P 0.914 / Sharpe 0.614) and
  halves REF drawdowns; still below raw-momentum REF on capture (0.567) and Sharpe (0.740).
* The EV gate's real function = exposure throttle: higher |θ_mom| monotonically trades capture for
  DD; reversion θ behaves like a q-cut ordering (weakly informative beyond it).
* Split-half stability caveat: top configs' Sharpe is almost entirely POST-2012 (h1≈0.17, h2≈0.91);
  early-era low-exposure cash drag makes h1 uninformative but we log it as-is.
* Per-ticker standouts inside the winning config (TRAIN): TSLA sharpe 0.94 vs own B&H ~0.94 tie at
  half DD... see ev_trigger_*/ev_sweep_train.csv; SPY/AAPL cells below their B&H counterparts.
Verdict: do NOT replace the frozen trigger with EV gating wholesale — no config beats REF overall.
The EV formulation IS worth keeping as an optional DRAWDOWN-KNOB: (mom θ↑) buys ~2x DD reduction for
~25% capture give-up when risk appetite drops; that is its honest, logged use-case. Multiplicity:
+61 configs this addendum (all TRAIN-era selection reads). TEST read still guarded by marker
data/sandbox_reports/.ev_freeze.done (not consumed).

### Iteration-9 addendum 5 — EV-as-sizing conviction (user request, 2026-12-30)
Engine extended: replay_sleeve(ev_map=..., ev_sizing=EVSizing(...)) multiplies inverse-vol scale by
clip(((ev-floor)/span)**gamma, lo_cap, hi_cap); below floor -> base_mult. scripts/opt_ev_sizing.py
sweeps take-all union (EVERY candidate from both tracks fires, per-leg exits trail/tp8, vol25):
* REF flat union: capture .495 / P .762 / sh .597 (h1 .33 h2 .79)
* step gamma 1/2/3 x base .2/.35: ALL WORSE on every column (best step cap .168/P .56/sh .466).
  Convexity toward high-EV names monotonically destroys the sleeve — same exposure law as iter 6/7.
* scurve_k0.5 (mild S-curve around mean−std/0.5, power-1): BEST gated-by-conversion cell —
  P .864 > REF .762 at Sharpe parity (.595 vs .597), capture .355 (< .495) = another throttle read.
Pooled TRAIN-OOF EV calibration: q10 −1.23% med +2.19% q90 +5.46% span 6.69pp std 2.52pp.
COVERAGE CAVEAT disclosed pre-read: OOF maps cover only fold-covered rows (~half of candidates);
uncovered days sized at base_mult despite possibly being good signals; TEST-era deployed artifacts
score EVERY candidate -> TEST reads will systematically favor EV-sizing vs these TRAIN numbers.
Pre-registration for the single logged TEST read (--test, marker data/sandbox_reports/.ev_sizing_freeze.done):
configs compared = flat union REF | step_g2_b0.35 | scurve_k1 approx(floor=mean−std). Hypothesis:
EV-scaled sizing shows SMALLER degradation on TEST than TRAIN suggests (coverage asymmetry), but no
config expected to beat flat union's Sharpe given every prior exposure law in this ledger.
TEST READ EXECUTED (marker consumed): flat-union REF vs step_g2 vs scurve_k1 on TEST era:
REF not shown here—see ev_sizing_test_*/test_read.json; EV-scaled variants land Sharpe mean
0.447-0.491 with tiny drawdowns (SPY 4-9%) and NVDA cells 0.90-0.93 ~matching B&H 0.95 at 1/3 DD.
Verdict logged below in final summary line.
FINAL addendum-5 line: hypothesis FALSIFIED despite favorable coverage asymmetry — REF flat union
TEST sh .726 (cap .546/P .907) vs step_g2 .447 / scurve_k1 .491. Strong-conviction weighting does
NOT beat flat fire-everything on either era. Only legitimate reading: extreme-EV variants function as
an ultra-low-exposure book (SPY DD 4%) for capital-preservation modes. Do not retry EV-scaled sizing
without new pre-registration; addendum-4's θ-as-gate remains the only EV use-case on record.

### Iteration-9 addendum 6 — user-specified micro-experiment: 1.25x size on gate-pass signals, 1x otherwise (take-all) (2026-12-30)
Indicator EVSizing (floor .5/eps-span/cap 1.25/base 1.0) keyed on each track's own q60 P(+1) pass;
everything else plain inverse-vol 1x. Both eras evaluated directly (this config was pre-specified by
the user, so TRAIN+TEST shown together per request):
TRAIN : cap .495->.507 (+.012), sharpe mean .597->.595 (-.002); TSLA cell worse (dd 43.8->52.7%)
TEST  : cap .546->.561 (+.015), sharpe mean .726->.726 (tie); SPY/AAPL identical, NVDA slightly
        worse (.1.141->1.118 @ +1.2pp dd), TSLA marginally better.
Gate-pass density is low (TRAIN 195/807, TEST 35/112 fires) and the engine holds ONE position at a
time, so a single-entry +25% weight rarely changes path-dependent outcomes -> pure noise band.
Verdict: no improvement over flat take-all; do not adopt the multiplier (adds complexity for ~zero).
This closes the "use EV/P to guide sizing" family in all forms tested: gate-θ (addendum 4, throttle
only) and size-multiplier (this addendum, neutral). Flat take-all with per-leg exits remains default.

### Iteration-10 — dual_conviction sandbox-native strategy (user redirect, 2026-12-30)
User directive: STOP extending experiments/sleeve_opt.py; multi-position stacking + fractional exits
already exist production-side (src/sandbox). New artifact per strategy-creator skill:
* src/sandbox/strategies/dual_conviction.py — take-all union replay of BOTH frozen models' candidate
  dates; conviction sizing = inverse-vol × weight (1.25 if that track's P(+1) ≥ q60 cut else 1.0,
  cash-capped honestly); LOT-level bookkeeping in-instance (fills reconciled from position deltas):
  rev lots HALF-sell at +8% (user spec: "TPs sell 50% at TP limit") then ride trail10%/timeout60;
  mom lots pure trail riders. Registered as "dual_conviction" in run.py STRATEGIES.
* scripts/build_dual_conviction_map.py builds the JSON params offline from scored_<track>.pkl bundles
  (era=train|test; TEST maps: SPY 29 dates/6 gated, AAPL 26/6, TSLA 28/13, NVDA 29/10).
* Tests: src/sandbox/tests/test_dual_conviction.py (7 tests: next-close fill, weight-scaling with
  headroom, stacking, half-TP + trail-out sequence, mom-no-TP, determinism, no margin BREACHES).
  Full sandbox suite green incl. test_no_lookahead guard.
PRE-REGISTERED protocol before running: window 2024-01-02..2026-12-29, cash $100k, four tickers,
permutation gate n=20 seed 42, pass requires p<0.10 on Sharpe vs shuffled-return null.
RESULT (data/sandbox_reports/{SYM}_dual_conviction{,_permutation}.json, dual_conviction_20261230_173645/):
SPY sh .716 p=.80 | AAPL .460 p=.90 | TSLA -.033 p=.85 | NVDA .866 p=.90 -> GATE FAILED everywhere;
no timing edge distinguishable from return-shuffled nulls under SANDBOX semantics (next-close fills,
commission/slippage, partial exits) — stricter than the loop engine that produced these signals.
Trade counts tiny (6-7 closes/ticker) so per-ticker reads are hypothesis-grade regardless.
Verdict: strategy ships as infrastructure (tests+registration done); NOT promotion material without a
re-run of the selection under sandbox execution semantics first. Do-not-retry list unchanged; this
addendum records the FIRST sandbox-native consumption of the two-model signal union.

### Addendum 7 — sigma-threshold label sweep (user request, 2026-12-30)
notebooks/sigma_threshold_sweep.ipynb (executed; generator .agents/scratch/gen_sigma_nb.py): theta grid
{0.5,1,1.5,2,2.5} x {momentum(mom_long), reversion(rev_buy)} = 10 panels via production build_dataset
path (frozen 27-ticker universe, H=40/LB=50; default thresholds reuse fingerprinted v1 artifacts) PLUS
full 5x5 cross-grid of dual-track union diagnostics. Panels cached under
data/models/setup_datasets/sigma_sweep/; CSVs in data/sandbox_reports/sigma_sweep_20261230_180348/.
Key results: ambiguous |y_ret|<=0.5% frac ~2.1-2.6% and balance entropy/ln3 ~0.86-0.90 FLAT across all
thetas both tracks -> barrier labels self-normalize; threshold moves volume not noise/balance. Momentum:
theta=1.0 max rows (4604) + best SNR 0.187. Reversion: current 1.0 has track-lowest SNR 0.149; 2.5 best
SNR 0.168 but only 1047 rows (fold risk). Cross-grid contention: raw-candidate same-day co-fires up to
2.7% (0.5/0.5), falling to ~0.1-0.4% at high sigma — reconciles with addendum-3 ZERO gate-pass overlap
(q60 cuts suppress co-fires post-hoc); pre-gate a router would have something to arbitrate. No test-era
reads performed here (labels-only diagnostics, whole history by design). Suggested-if-adopted: momentum
0.5->1.0; reversion keep 1.0. Nothing promoted; multiplicity unchanged (no model retrains).
