# Strategy Sandbox Findings — workflow-dev cycle

**Date:** 2026-12-20/21
**Branch:** `workflow-dev`
**Status:** Sandbox cycle complete. Two ensemble freezes tested through
the formal validation flow; **both FAILED the step-3 pre-registered OOS
gate**. Production frozen config reverts to bands v5. New strategies
stay in the sandbox. Full write-up below.

Proposals: `docs/strategy_proposals.md`. Harness: `scripts/sandbox_sweep.py`
(rounds), `scripts/era_check.py` (era stability), formal flow
`scripts/step1..step4` (frozen config in `scripts/step_common.py`).

---

## 1. What was built

Seven new close-only strategies in `src/signals/` (all with contract
tests: warmup ValueError, pre-fit RuntimeError, boundary signals,
no-lookahead, determinism — `tests/test_signals/test_sandbox_strategies.py`):

| Strategy | File | Thesis |
|---|---|---|
| Turtle long-only (L1) | `turtle.py` | Donchian breakout, time-series momentum |
| RSI(2) pullback (S1) | `rsi2_pullback.py` | 2-day oversold inside uptrend (Connors) |
| Crash reversal (S2, adapted) | `crash_reversal.py` | 3σ down-day flush in uptrend → relief bounce |
| 52-week-high proximity (L2) | `high52.py` | George & Hwang anchoring; optional SMA gate |
| Pullback-in-strength (S1×L2) | `pullback_in_strength.py` | Buy panic in winners |
| Turtle trend-gate (L1×bands) | `turtle_trend.py` | Breakouts only when log-regression slope ≥ 0 |
| Committee ensemble | `ensemble.py` | Weighted quorum over signed Actions |

Constraint honored throughout: **close-only** signals (the engine
populates only `raw.close`; permutation paths fabricate High/Low with
noise). The volume/range capitulation trigger from proposal S2 was
adapted to a close-based σ-flush — and that adaptation is why S2 died
(§3).

## 2. Sweep results (2007–2024/26, 14 large/mega-caps, $10k/ticker, vol-target 15%)

Round 1 (baselines + ablations), round 2 (tail protection, ensembles),
round 3 (trend-gated high52), round 4 (post-OOS-mortem fixes). CSVs in
`results/sandbox_sweep_*.csv`. Headline pooled numbers:

| Variant | Pooled PF | Trades | Win % | Worst DD | Verdict |
|---|---|---|---|---|---|
| high52 0.90/0.75 | **8.6** | 90 | 57 | -84% | PF king, thin + slow-bleed DD |
| ens h52×2+turtle+rsi2 | ~9 (train) | 281 | 42 | -35% (8-tkr step1) | OOS freeze #1 → FAIL (§4) |
| ens4 q75 + 20% stop | 7.0 | 315 | 47 | -58% | OOS freeze #2 → FAIL (§4) |
| turtle 20/10 | 1.97 | 1321 | 41 | -58% | Works; fat-tail profile as theorized |
| rsi2 family | 1.33–1.44 | ~5700 | 73 | -37..-45% | Real but small per-trade edge |
| crash reversal | 0.87–1.23 | 91–394 | 52–69 | -29% | **Dead** — close-only adaptation lost the edge |
| pullback-in-strength | 1.40 | ~6000 | 74 | -39% | No better than RSI(2) parent |

Key round-by-round lessons:

1. **Engine stops never fired in the train era** — member exits are
   tighter than any stop worth adding. (They only mattered OOS.)
2. **high52's -84% DD is not a crash** — it's AMD 2009–2017: ~12
   whipsaws in a decade-long range. No entry filter fixes a
   momentum strategy in a range; only the ensemble/era discipline does.
3. **The 200-SMA gate on high52 changed almost nothing** — near-high
   names are almost always above their own SMA; the bear-rally re-entry
   happens above the SMA too.
4. **Single-year permutation tests have no power** for low-frequency
   strategies: 1–3 trades/ticker-year → PF=999 in both observed and
   null → p ≈ 0.4–0.6 everywhere (2019–2023 runs). The skill's own
   warning, quantified. The 2022 bear year was the informative one:
   observed PF ≈ 0 universe-wide — the trend family buys bull traps in
   declining tape. That was the honest warning shot.

## 3. Era stability (2007–2015 vs 2016–2024, `scripts/era_check.py`)

| Candidate | PF 07–15 | PF 16–24 | Trades |
|---|---|---|---|
| h52_90_75 | 3.61 | 21.95 | 44 / 40 |
| turtle_20_10 | 1.52 | 2.38 | 589 / 601 |
| rsi2_base | 1.27 | 1.59 | 2254 / 2674 |
| ens_tri | 2.76 | 10.73 | 195 / 219 |
| ens_h52×2_tri | 2.94 | 10.95 | 219 / 241 |

All candidates PF > 1 in both eras — the train-era edge is real and
not one-era luck. (2016–2024 is universally stronger: bull tape.)

## 4. Formal validation flow — the honest part

**Freeze #1** — ens(h52×2 + turtle + rsi2, quorum 0.5, no stop):
- Step 1 train (8 tkr): PF 9.12, 281 trades, 42% WR, DD -35.3%.
- Step 2 permutation 2019–2023: no power (§2.4); 2022 PF ≈ 0 flagged.
- **Step 3 OOS (2025→present): FAIL.** PF 1.73 ≥ 1.0 ✓, but worst
  trade -27.5% (AMD Nov-2026) breached the train-era guard (-26.9%).

**Freeze #2** — ens(h52×2 + turtle-trendgate + rsi2, quorum 0.75,
20% stop), re-tuned on train era only (no OOS peeking):
- Step 1 train: PF 8.53, 191 trades, 49% WR, worst trade -22.3%
  (the stop worked), all tickers PF ≥ 1.85.
- **Step 3 OOS: FAIL, worse.** PF 0.83 < 1.0. The protective changes
  (quorum, trend brake) reduced trades and decayed further OOS.

**Diagnosis:** the 2025→present window is a declining/choppy tape for
these names (the current `drawdown_3m` screen — semis down 25–50% from
highs — is the same phenomenon). A trend/proximity family bleeding
there is expected behavior, and the per-ticker trend gates can't see
the *market* regime. Both freezes failed different guards; the family
does not currently generalize to the live window.

**Process discipline:** two OOS spends on this family is enough. Per
`.agents/plans/strategy_validation_plan.md`, re-tuning against the same
window makes it in-sample. `FROZEN_SPEC` reverts to **bands v5** (last
config to pass); both ensemble freezes are kept in `step_common.py`
(`*_ENSEMBLE_V1/V2`) for the record.

## 5. What's next (proposed, not started)

1. **Market-level regime overlay** — the missing member. All current
   gates are per-ticker; the failure is a *market* regime. Candidate:
   an index proxy (SPY/QQQ via yfinance, or equal-weight universe
   return) voting HOLD/SELL when below its 200-SMA. Would need a small
   engine/strategy extension (cross-instrument state) — design first.
2. **Fresh OOS window** — re-test the frozen ensemble specs on data
   after 2026-12 without re-tuning (the forward paper loop via
   `trade_decisions` journaling generates this naturally).
3. **Sensor registration** — the new strategies are NOT registered in
   `src/signals/sensors.py` yet: trade-desk consumption requires
   `snapshot()` implementations (SetupSnapshot), deliberately deferred
   until a config passes validation.
4. Ideas that died, for the record: close-based capitulation (S2),
   pullback-in-strength combo (no lift over parent), high52 SMA gate.

## 6. Infrastructure added this cycle

- `scripts/sandbox_sweep.py` — variant sweep harness (`--round`,
  `--filter`, `--tickers`, `--start`, `--end` for clean-era runs).
- `scripts/era_check.py` — two-era stability check.
- `src/ingest` technical `--force-full` — full-history re-fetch for
  tickers with partial caches (used to backfill INTC/TSM/MU/LRCX/ASML/
  DELL to 1980s–1990s history).
- `src/signals/utils.py` — dual-evaluation-point close helpers
  (`closes_before`, `wilder_rsi`, `rolling_daily_sigma`).