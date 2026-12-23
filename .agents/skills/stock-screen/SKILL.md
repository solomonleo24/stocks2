---
name: stock-screen
description: Run the daily stock screeners — main screening CLI (drawdown_3m, oversold_rsi2, breakout_volume, trend_reclaim) and the Pre-Gate tracks (insider_cluster, beaten_value, squeeze_stabilize, credit_stress) — save the day's results to CSV/JSON under data/screens/, and report the passers. Use this for the daily screen or to find candidate tickers.
---

# Stock Screen Skill — Run Screeners → Save Results → Report

Pi is the orchestrator. This skill only **screens and reports** — no
verdict agent, no watchlist checks, no trade planning. Results are
written to files under `data/screens/` (CSV or JSON), **not** to the
database, for now.

## Step 1 — See what's available

```bash
python -m src.screening --list-screeners
python -m src.screening.pre_gate --help   # tracks: 1=insider 2=value 3=squeeze 4=credit
```

## Step 2 — Run the main screeners

```bash
# Universe: --marketcap accepts comma-separated buckets (merged, deduped):
python -m src.screening --screener drawdown_3m --marketcap small,micro \
  --save data/screens/$(date -u +%F)_drawdown_3m.csv

# Other main-CLI screeners: oversold_rsi2, breakout_volume, trend_reclaim, drawdown_3m
python -m src.screening --screener trend_reclaim --marketcap mid --top-n 10 \
  --save data/screens/$(date -u +%F)_trend_reclaim.csv

# Relax screener gates with --option KEY=VALUE (repeatable; unknown keys error).
# Common relaxations:
#   oversold_rsi2:   --option buy_rsi=20        (default 10 — strict)
#   breakout_volume: --option vol_multiplier=1.0 --option close_ratio=0.98
#   trend_reclaim:   --option recent_days=10    (default 5)
#   drawdown_3m:     no min-drop gate exists — it ranks by drop, so just
#                    widen the universe or lower --min-price/--min-volume
python -m src.screening --screener oversold_rsi2 --marketcap small \
  --option buy_rsi=20 --option min_volume=500000 \
  --save data/screens/$(date -u +%F)_oversold_rsi2.csv

# Explicit tickers (bypasses the universe pull) — good for spot checks:
python -m src.screening --screener drawdown_3m --tickers AAPL,MCD,ADBE \
  --save data/screens/$(date -u +%F)_drawdown_3m.csv

# Same-day reruns are fast (universe + price caches); force a fresh
# universe with --no-universe-cache. Use --transport browser if the
# httpx universe fetch is blocked by Akamai.
```

The universe is automatically filtered to common-equity stock —
warrants, rights, units, notes, and preferred are dropped by name
before any fetching (~8% of a bucket), so no warrant/delisted noise
in the results. Genuinely delisted symbols are dropped by the price
fetch (insufficient history).

Output file schema (CSV): `date, screener, ticker, score, reason`
(JSON has the same keys). `--save` replaces the SQLite write; combine
with nothing else — the file is the record.

## Step 3 — Run the Pre-Gate tracks

The Pre-Gate screeners need enrichment (Finnhub metrics / insider feed)
and a market-cap-filtered universe — **always run them via the pre-gate
CLI**, not via `python -m src.screening --screener <name>` (the main CLI
does not enrich, so these screeners would pass nothing):

**Always filter the universe** — the unfiltered $100M–$10B pull is
~3,200 tickers and blows through the Finnhub free-tier rate limit
(60 calls/min; enrichment is throttled to ~54/min, so 3k tickers ≈
1h). Pick a market-cap bucket and sector per run:

```bash
# Cadence-aware, filtered to small-cap technology:
python -m src.screening.pre_gate --auto --marketcap small --sector technology \
  --save data/screens/$(date -u +%F)_pre_gate.csv

# Explicit tracks + filter (track 1 ignores the filters — insider feed):
python -m src.screening.pre_gate --tracks 1,2,3,4 --marketcap mid --sector health_care \
  --save data/screens/$(date -u +%F)_pre_gate_midcap_healthcare.csv
```

Sectors: `technology`, `health_care`, `finance`, `consumer_discretionary`,
`consumer_staples`, `industrials`, `real_estate`, `telecommunications`.
Buckets: `mega`, `large`, `mid`, `small`, `micro`, `nano`. Rotate one
bucket/sector combo per day — the same-day enrichment cache makes
reruns of the same combo free.

**Runtime expectations — do NOT kill a running enrichment.** Finnhub's
free tier is 60 calls/min and enrichment is throttled to ~54/min, so a
cold bucket run takes real time: small cap (~1,330 common-equity
tickers after the warrant/note/preferred filter) ≈ **20–25 min**; a
bucket+sector slice ≈ 3–5 min; a warm rerun (all cache hits) ≈ 2–3 min.
Workers spend most of their cycle asleep in the throttle — a quiet log
and idle CPU are NORMAL, not a hang. Progress is safe: successful
fetches are cached incrementally as they arrive, so even an interrupted
run keeps its progress and the next run resumes from the cache.

To speed up a run when you have headroom, raise the throttle:
`FINNHUB_MIN_INTERVAL=0.5 python -m src.screening.pre_gate ...`
(0.5s ≈ 120/min — only safe if your Finnhub plan allows it).

Output file schema (CSV): `date, track, ticker, score, reason,
metrics_json` (JSON nests `metrics` as an object; metrics include
`price`, `pct_off_5y_high`, `si_pct`, `market_cap` when available).

## Step 4 — Report the day's results

Summarize for the human:

1. List passers per screener/track with score + reason (read the saved
   file back, or use the console table from stdout).
2. Flag tickers that pass **multiple** screeners/tracks — intersections
   are the highest-priority candidates.
3. Surface data gaps (e.g. null `market_cap`/`si_pct` in metrics =
   Finnhub missing that field; `no_valuation_data` gate failures).

Example read-back:

```bash
# reason fields contain commas — parse the CSV properly, don't split on commas:
python - <<'EOF'
import csv, glob
for path in sorted(glob.glob("data/screens/*_pre_gate.csv")):
    for row in csv.DictReader(open(path)):
        print(row["date"], row["track"], row["ticker"], row["score"], row["reason"][:70])
EOF
python -m json.tool data/screens/$(date -u +%F)_pre_gate.json
```

## Follow-ups (out of scope here)

- Deep-diving a candidate (verdict agent, value-invest checklist) lives
  in the `value-invest` skill; trade planning lives in `strategy-creator`.
- The database tables (`screened_universe`, `pre_gate_watchlist`) still
  exist for the other workflows — this skill deliberately writes files
  instead until the file-based flow is settled.

## Troubleshooting

- **Universe fetch fails** — retry with `--transport browser` (Playwright
  Chromium passes Akamai bot detection) or `--tickers ...` for a spot check.
- **A Pre-Gate track fails** — one track failing doesn't kill the run;
  check the stderr line (`Track N FAILED: ...`) and the Finnhub key in `.env`.
- **Everything fails a valuation gate** — enrichment likely didn't run
  (wrong CLI) or Finnhub rate-limited; check for `enrichment_cache` log lines.
- **`ConnectTimeoutError` / "fetch failed" warnings from Finnhub** —
  transient connection throttling; failed tickers are NOT cached and the
  gates record `no_data`, so just rerun later the same day (cached
  successes are kept). Recurring bursts usually mean the throttle is too
  aggressive for the plan — check `FINNHUB_MIN_INTERVAL`.
- **Run looks frozen** — before killing it, check whether it's just
  throttled: count `enrichment_cache` rows for today
  (`sqlite3 data/stocks.db "SELECT COUNT(*) FROM enrichment_cache WHERE
  fetched_date='<today>'"`) twice a few minutes apart. Growing = healthy.
- **Empty results file** — that's a valid outcome (0 passers); report it,
  don't treat it as an error. A 0-passer squeeze/credit track with full
  enrichment coverage is a real market signal, not a bug.

## Rules

- Advisory only — screening output is candidate discovery, never a buy call.
- Keep results as dated files under `data/screens/`; never overwrite a
  previous day's file.
- Surface uncertainty: null metrics mean missing data, not zero.