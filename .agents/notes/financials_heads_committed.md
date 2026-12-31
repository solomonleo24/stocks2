# Financials sector — direct-EV heads committed (2026-12-31)

New sector per ticker-intake Workflow B. Registry keys `financials.momentum` /
`financials.reversion`; benchmark **XLF** (yfinance fallback — not in
`.agents/cache/benchmarks.pkl`, which holds SPY/^VIX/SOXX/XLK only). Fetched
clean: `[bench] XLF 7049 bars 1998-12-22 -> 2026-12-31` — covers dataset end.

## Universe (35 tickers)

JPM BAC WFC GS MS C BLK SCHW KKR APO BX PGR MET PRU AIG ALL HIG CB AFL ICE
CME NDAQ MCO SPGI V MA USB PNC TFC FITB KEY HBAN MTB RF CFG BRK-B

All had full history backfilled (`--force-full`; most previously held only
~132 bars from a recent partial pull — below the ~2y minimum-viable window, so
the backfill was mandatory before any build). No tickers skipped at dataset
build (`skipped=[]` on both tracks).

Fundamentals ingestion timed out partway (9/35 landed); protocol tolerates NaN
fundamental columns for trees, and no build warnings followed. Re-run
`python -m src.ingest fundamentals` for the remaining names opportunistically.

BRK-B has no standard 10-K under yfinance symbol (fundamentals failed for both
BRKB/BRK-B spellings) — bars present since 1996; expected-NaN path.

## Head comparison (protocol: keep better head PER TRACK by OOF IC)

| Track | Head | OOF Spearman | OOF Pearson | Sign acc | TEST corr | TEST win% (pred>0) |
|---|---|---|---|---|---|---|
| momentum s1.0 | **ev_gbdt_huber** ✓ | **+0.051** | +0.041 | 56.8% | +0.041 | 63.0% (+1.90%) |
| momentum s1.0 | ev_ridge | +0.032 | +0.131 | 50.7% | +0.117 | 66.9% (+2.57%) |
| reversion s1.5 | **ev_gbdt_huber** ✓ | **+0.078** | −0.010 | 56.3% | −0.074 | 62.0% (+1.73%) |
| reversion s1.5 | ev_ridge | +0.039 | −0.056 | 53.0% | −0.089 | 59.3% (+1.04%) |

GBDT-huber wins both tracks on OOF Spearman (the gate metric). Ridge's higher
momentum Pearson is outlier-suspect given its coin-flip sign accuracy; not
promoted (its pkl deleted; registry references only the gbdt artifacts).
Last-writer-wins respected: final invocation was the gbdt run
(`train_report_financials_20261231_114518.json`).

## Reversion Pearson/Spearman disagreement — investigated, NOT rejected

Gate A4.2 flagged reversion (Spearman +0.078 vs Pearson −0.010, TEST corr
−0.074) as the documented outlier-driven-fit failure mode. Diagnosis on the
cached build (`financials_reversion_s1.5.pkl`, replicating protocol folds):

- 122/4322 rows have |y_ret| > 25%; **66 of those are 2008–2009 GFC bars**
  (top outliers ±50–72%: FITB −71.9%, KEY +69.9%, MET/BAC/MS/USB in Sep–Dec
  2008), plus 16 from Mar 2020. These dominate squared error → Pearson ≈ 0/neg.
- Excluding |y|>25% rows: Spearman holds (+0.073), Pearson flips positive
  (+0.036). Excluding H2-2008→2009 entirely: Spearman +0.060, Pearson +0.078.

Rank signal is real; disagreement is target-tail domination, not a broken fit.
Pseudohuber objective already limits per-row influence vs ridge (whose OOF
Pearson was worse still — consistent with this story). Promoted with this note
as the era-review evidence.

## Gates (A4/B3)

1. OOF Spearman IC > 0 both tracks ✓ (+0.051 / +0.078)
2. Pearson/Spearman sign disagreement on reversion — investigated above,
   explained by GFC/2020 target tails, stable under removal ✓
3. No `[WARN] no purged OOF folds` — 5 folds each track ✓
4. No unexpected skips in `[build]` output (`skipped=[]`) ✓
5. Benchmark sanity: XLF series ends within days of dataset end ✓
6. Cross-sector leakage: zero overlap with mega_cap_tech universe ✓
7. Loader check: `load_primary_head("financials.momentum"/"…reversion")` OK ✓

## Outstanding before sizing beyond research stakes

- Walk-forward validation via `scripts/run_ev_walkforward_sandbox.py`
  (record-run pattern from `.agents/notes/primary_ev_heads_committed.md`).
- Complete fundamentals ingestion for remaining ~26 names.