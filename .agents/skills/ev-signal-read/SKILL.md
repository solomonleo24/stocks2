---
name: ev-signal-read
description: Run the committed sector direct-EV heads (financials, tech) over every universe member on the close of a trading day and return momentum + reversion signals ranked by predicted net EV per sector. Use for the daily/eod signal read ("run today's signals", "what are the EV signals"), post-close checks, or ranking candidates before sizing decisions. Onboarding/retraining lives in the ticker-intake skill.
---

# Ev-Signal-Read Skill — Daily Sector Head Scoring

**Thesis:** each registry sector (`src/signals/models/registry.json`) owns frozen
direct-EV heads trained ONLY on its own universe against its own benchmark ETF
(`tech` → XLK, `financials` → XLF). At the close of each trading day we score
every universe member with that sector's OWN heads and emit candidates where
the track setup fires AND predicted net trade EV > 0, **ranked by EV**.

One command does everything:

```bash
python scripts/ev_signal_read.py                      # all sectors, as-of = today
python scripts/ev_signal_read.py --sectors tech       # one sector only
python scripts/ev_signal_read.py --as-of 2026-12-29   # back-dated read (hard cutoff, no future bars)
python scripts/ev_signal_read.py --check-only         # DB coverage report; no ingest, no scoring
```

Output: console table per `sector.track` ranked by `predEV`, plus
`data/signal_reads/{as_of}_ev_signal_read.csv` for the audit trail. Rows with
`fired=false` are printed flagged `NO-EDGE` (setup met, EV ≤ 0) so an empty
fire list is never ambiguous between "nothing set up" vs "set up but no edge".

## Protocol of record

* **DB-first data discipline.** The script checks `technical_data` coverage in
  SQLite BEFORE any network call. Tickers missing or stale relative to the
  as-of date get ONE incremental `python -m src.ingest technical` run (never
  `--force-full`). Fundamentals existence is checked and REPORTED; 10-K
  backfill is opt-in (`--backfill-fundamentals`) because trees tolerate NaN
  fundamental columns and filings don't change daily.
* **Setup rules come from the registry**, not retuned defaults: momentum =
  `mom_long` at θ = +1.0σ over z_20 with up-trigger; reversion = `rev_buy` at
  θ = −1.5σ with up-trigger reclaim (see registry `tracks.*.spec`).
* **Fire rule:** predicted net EV > 0 (registry `fire_rule`; margin τ variants
  were tested and rejected — see `.agents/notes/primary_ev_heads_committed.md`).
* **Scoring frame** = `feature_frame(bars, market_close=benchmark ETF)` aligned
  via forward-fill (limit 5), matching the training-time build exactly. The
  head's saved median imputation handles residual NaNs — never hand-fill.

## Workflow

### Step 1 — Coverage check (always first when data looks thin)

```bash
python scripts/ev_signal_read.py --check-only
```

Reads each universe member's latest `technical_data` date vs the as-of anchor.
Any stale/missing tickers are listed. On a real run these get patched
automatically; on holidays expect "stale" lines that resolve to nothing.

### Step 2 — Scored read

Run the command above without `--check-only`. Interpret per sector:

| Output | Meaning | Action |
|---|---|---|
| ranked fired rows | setups met + predEV > 0 | candidates for Pi review / sandbox validation before any sizing |
| `NO-EDGE` rows | setup met but predEV ≤ 0 | do NOT trade; watchlist only |
| `(no fired candidates)` | no ticker cleared stretch+trigger today | normal — z_20 near equilibrium most days |
| `[skips]` section | thin history (<40 bars), missing feature cols, ingest failures | fix data via ticker-intake workflow A, then re-read |

### Step 3 — Report to human

Summarize as: sector → track → ranked (ticker, close, z_20, predEV). Note the
as-of bar date and flag any `STALE` rows (bar older than as-of = ingest gap).
Cite this skill's registry thresholds when explaining why a ticker did/didn't
qualify. **Advisory only** — no auto-trading; execution decisions go through
Pi + the approval gate like every other strategy path.

## Caveats (hard-won)

1. **Never mix universes.** A `tech` head scoring a financials ticker is invalid,
   not merely suboptimal (frozen TRAIN-era fits, exit-purged per sector). The
   script iterates registry universes mechanically — don't pass foreign tickers.
2. **Benchmark alignment matters.** Market-relative features need the SECTOR ETF
   (XLK/XLF), tz-naive, forward-filled onto bar dates ≤ limit 5. `.agents/cache/benchmarks.pkl`
   may lag; `benchmark_close()` falls back to yfinance automatically — check the
   `[bench] … thru <date>` line covers your as-of.
3. **Back-dated reads truncate hard.** `--as-of D` slices bars at D before any
   feature/setup math; a read can never see future bars (leak guard added
   2027-01). Stale-vs-as-of rows are tagged `STALE`, not silently scored.
4. **Thresholds are frozen protocol.** θ = +1.0/−1.5, horizon-40 labels,
   ev_gbdt_huber heads. If the read feels wrong, suspect data freshness or a
   stale artifact FIRST — retuning is a ticker-intake workflow with OOF evidence,
   not an evening tweak.
5. **Fundamentals NaN tolerance:** missing fundamental columns are median-imputed
   by the head; they lower confidence but must not block a read. Backfill via
   `python -m src.ingest fundamentals --tickers …` when convenient (or
   `--backfill-fundamentals` on the script) and note it in the report.
6. **Retraining ≠ reading.** If registry artifacts look old vs fresh data eras,
   run the `ticker-intake` skill's retrain workflow — this skill only scores.
