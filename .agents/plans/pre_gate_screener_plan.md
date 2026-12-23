# Pre-Gate 0.1 Plan — Multi-Track Pre-Filtering Screener → Tracking Watchlist

## Problem Statement

The current single monolithic screener (`drawdown_3m` over one Nasdaq
sector/marketcap pull) misses good setups because different value
opportunities announce themselves through different signals. Build a
**Pre-Gate 0.1** layer: 4 parallel lightweight screeners (insider clusters,
beaten-down value, short-squeeze fuel, credit stress-recovery) whose results
are deduplicated into a single `pre_gate_watchlist` table with a
`track_hits` intersection priority and a 2-minute console triage table.
**Not wired into the stock-triage skill** — the watchlist is a standalone
output for now; integration into the triage/verdict queue is deferred.
`screened_universe` and the backtest-faithful path stay untouched.

## Related

- Extends: `screener_plan.md` (registry pattern, universe pull, bulk price
  fetch, `screened_universe` contract).
- Does **not** touch: `stock-triage` SKILL.md (triage integration deferred
  to a follow-up).
- Reuse: `src/screening/base.py` (screener registry), `universe.py`
  (Nasdaq pull + same-day cache), `fetch.py` (`bulk_fetch_prices`,
  `TechnicalStorage`), `storage.py` (SQLite patterns), Finnhub
  `company_basic_financials` (single batch source for valuation + SI).

## Data Source Decisions (resolved with design owner)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Valuation + SI + fundamentals enrichment | **Finnhub `company_basic_financials` only** (all of T2, T3, T4) | Speed — one batch-style API per ticker, no EDGAR parsing, no cache-coverage gaps. `pb`, `psTTM`, `currentEvEbitdaTTM`, `shortInterest`, `shortEquity`, debt/cash/OCF proxies all come from the same payload |
| Short interest % of float | Finnhub `shortInterest` (shares) ÷ float proxy from the same payload; `shortEquity` field used directly when it is already a % | Single source, batch-friendly |
| Universe market-cap coverage | Pull Nasdaq buckets `small`, `micro`, `nano`, `mid` (confirmed live values in `universe.py` — **not** Small/Medium/Large/Mega), then apply the exact **$100M–$10B client-side cap filter** from `UniverseEntry.market_cap` | $100M–$10B spans several coarse server-side buckets; same-day universe cache makes the multi-bucket pull cheap |
| Track 1 universe | The OpenInsider market-wide purchase feed itself (no Nasdaq pull) — price gates apply only to tickers appearing in the feed | Insider purchases are the primary signal |
| Watchlist storage | New table `pre_gate_watchlist` in `data/stocks.db` | Pre-Gate accumulates across runs/tracks; `screened_universe` stays the clean per-screener backtest contract |
| Cadence | No cron — `--auto` mode in the CLI computes due tracks from per-track last-run dates in the watchlist table + a SPY/QQQ drawdown check (≥5% → force monthly tracks) | Matches "Pi orchestrates" rule in AGENTS.md |

## Screener Gates (v1 defaults, all tunable via OptionsClass)

| Track | Screener file | Gates (all must pass) | Rank key |
|-------|---------------|-----------------------|----------|
| 1 Insider-Led Inflection | `screeners/insider_cluster.py` | ≥2–3 distinct insiders OR ≥$200k aggregate open-market buys in last 30–60d; price ≥15% off 52w high. Bonus flags: CEO/CFO/Chairman buys, ≥5-buyer cluster | exec-buy flag → cluster size → aggregate $ |
| 2 Beaten-Down Value | `screeners/beaten_value.py` | mcap $100M–$10B; ≥35–40% off **5y** high; (EV/EBITDA < 8× ∨ P/B < 1.2× ∨ P/S < 1.0×); dollar vol ≥ $500k/day | cheapest qualifying multiple |
| 3 Squeeze Fuel | `screeners/squeeze_stabilize.py` | mcap $100M–$10B; SI ≥ 8–10% of float; (price ≥10% off 52w low ∨ 30d return > 0) — stabilization required | SI % desc |
| 4 Credit / Stress-Recovery | `screeners/credit_stress.py` | mcap $100M–$10B; net debt/EBITDA ≥ 3×; ≥40% off 52w high; OCF > 0 ∨ stable gross margins (abs y/y ΔGM < threshold) | net debt/EBITDA desc |

**Unified triage schema** (every `ScreenResult.metrics` dict carries these;
the watchlist merges them):

```
{ticker, price, pct_off_5y_high, adv_dollar_vol, si_pct,
 insider_buy_usd_60d, market_cap, track-specific extras}
```

## Unit Operations

| # | Block | Input Type → Output Type | Description |
|---|-------|--------------------------|-------------|
| 0 | **fetch depth fix** *(modify `src/screening/fetch.py`)* | `list[UniverseEntry]` + `min_days` → `list[Candidate]` with sufficient window | Screener modules declare `PERIOD` (e.g. `"1y"`, `"5y"`); cache-freshness check becomes *depth-aware*: re-fetch tickers whose cached history is shallower than `min_days` trading days (today it only compares latest bar dates, so a 5y-high screen would silently use 6mo of data). CLI/orchestrator passes the max `min_days` across selected tracks |
| 1 | **metrics helpers** *(new `src/screening/metrics.py`)* | `PriceWindow` → floats | `pct_off_high(prices, days)`, `dollar_vol_30d(prices)`, `ret_pct(prices, days)`, `pct_off_low(prices, days)`. Shared by all 4 screeners; generalizes the drawdown math in `drawdown_3m.py` |
| 2 | **enrichment unit** *(new `src/screening/enrich.py`)* | `list[str]` tickers → `dict[ticker, EnrichmentMetrics]` (pydantic) | Finnhub `company_basic_financials(t, "all")` per ticker (threaded, cached same-day in SQLite `enrichment_cache` table with fetched date + raw metric dict). Extracts: `market_cap, pb, ps_ttm, ev_ebitda, short_interest_shares, short_pct_float, total_debt, cash, ebitda_ttm, operating_cash_flow, gross_profit + prior-year gross_profit`. Missing fields → `None` (screener gate records `no_data` failure, never crashes) |
| 3 | **insider aggregation** *(new unit in `screeners/insider_cluster.py` or `src/openinsider/aggregate.py`)* | OpenInsider market-wide rows → `dict[ticker, InsiderClusterStats]` | Reuses `fetch_latest_purchases()` + `parse_trade`. Filter `is_purchase`, window 30–60d (option). Per ticker: `buyer_count`, `aggregate_usd`, `exec_buys` (title ∈ {CEO, CFO, Chairman/Chair, COO}), `max_cluster` (≥5 distinct buyers flag), `buy_usd_60d`. Feed capped ~100 rows — v1 accepts; note as known limitation (option to page more rows later) |
| 4 | **`insider_cluster` screener** (Track 1) | feed tickers → price candidates (+ no enrichment needed) → `list[ScreenResult]` | Universe = feed tickers; `bulk_fetch_prices` with `min_days` for the 52w-high gate. Gates + rank per table above. `metrics` carries `insider_buy_usd_60d`, `insider_count`, `exec_buys`, `pct_off_52w_high` |
| 5 | **`beaten_value` screener** (Track 2) | candidates + enrichment → `list[ScreenResult]` | Gates/rank per table. Universe = Nasdaq small+micro+nano+mid pull, client-side $100M–$10B cap filter, `PERIOD="5y"` |
| 6 | **`squeeze_stabilize` screener** (Track 3) | candidates + enrichment → `list[ScreenResult]` | Gates/rank per table. `PERIOD="1y"` |
| 7 | **`credit_stress` screener** (Track 4) | candidates + enrichment → `list[ScreenResult]` | Gates/rank per table. `PERIOD="1y"`. Finnhub-only fundamentals (no EDGAR cache dependency) |
| 8 | **watchlist merge/dedup** *(new `src/screening/watchlist.py` storage unit)* | 4× `list[ScreenResult]` → upserted `pre_gate_watchlist` rows | New table (below). Merge = union on ticker; append track to `tracks`; recompute `priority = track_count` (desc), then most-recent `last_seen`. Preserves `first_seen`. 2+ tracks sets `escalate = 1` |
| 9 | **`pre_gate` CLI** *(new `src/screening/pre_gate.py` + entry in `cli.py` or own `__main__`)* | `--tracks 1,2,3,4` / `--auto` / `--tickers A,B,C` → watchlist rows + console triage table | `--auto`: run T1+T3 if last run > 7d, T2+T4 if > 30d, and force T2+T4 when SPY or QQQ is ≥5% off its 20d high (yfinance). Prints the 2-minute triage table sorted by `priority` desc then track-specific rank. `--tickers` bypasses universe/enrichment universe selection (still enriches those tickers) |

### New table: `pre_gate_watchlist` (data/stocks.db)

```sql
CREATE TABLE IF NOT EXISTS pre_gate_watchlist (
    ticker             TEXT PRIMARY KEY,
    first_seen         TEXT NOT NULL,          -- YYYY-MM-DD (UTC)
    last_seen          TEXT NOT NULL,          -- YYYY-MM-DD of latest track run
    tracks             TEXT NOT NULL,          -- JSON array, e.g. ["insider_cluster","beaten_value"]
    track_count        INTEGER NOT NULL,
    escalate           INTEGER NOT NULL DEFAULT 0,  -- 1 when track_count >= 2
    price              REAL,
    pct_off_5y_high    REAL,
    adv_dollar_vol     REAL,
    si_pct             REAL,
    insider_buy_usd_60d REAL,
    market_cap         REAL,
    metrics_json       TEXT                    -- full merged ScreenResult.metrics for triage
);
CREATE TABLE IF NOT EXISTS pre_gate_runs (      -- per-track cadence bookkeeping for --auto
    track   TEXT NOT NULL,
    ran_at  TEXT NOT NULL,
    n_passed INTEGER,
    PRIMARY KEY (track, ran_at)
);
CREATE TABLE IF NOT EXISTS enrichment_cache (   -- same-day Finnhub payload cache
    ticker       TEXT NOT NULL,
    fetched_date TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    PRIMARY KEY (ticker, fetched_date)
);
```

## Flowchart Block Diagram

```
  TRACK 1 (weekly)         TRACK 2 (monthly / dip)   TRACK 3 (weekly)        TRACK 4 (monthly / dip)
┌──────────────────┐      ┌────────────────────┐    ┌────────────────────┐   ┌────────────────────┐
│ [3] OpenInsider  │      │ Nasdaq universe    │    │ Nasdaq universe    │   │ Nasdaq universe    │
│ market-wide buys │      │ small+micro+nano+  │    │ (same pull, cached │   │ (same pull, cached │
│ feed (30–60d)    │      │ mid → client-side  │    │  same-day)         │   │  same-day)         │
│                  │      │ $100M–$10B filter  │    │                    │   │                    │
└───────┬──────────┘      └─────────┬──────────┘    └─────────┬──────────┘   └─────────┬──────────┘
        │ ticker set                │ list[UniverseEntry]     │                       │
        └───────────────┬───────────┴─────────────────────────┴───────────────────────┘
                        ▼
        ┌────────────────────────────────┐    ┌───────────────────────────────────┐
        │ [0] bulk_fetch_prices (fixed)  │    │ [2] enrich (Finnhub batch,        │
        │ depth-aware: 1y / 5y windows   │    │ same-day enrichment_cache table)  │
        │ → TechnicalStorage             │    │ → dict[t, EnrichmentMetrics]      │
        └───────────────┬────────────────┘    └───────────────┬───────────────────┘
                        │ Candidate + PriceWindow             │
                        └────────────────┬────────────────────┘
                                         ▼
        ┌───────────────────────────────────────────────────────────────┐
        │ [4–7] screeners (existing registry; one file each)            │
        │   insider_cluster · beaten_value · squeeze_stabilize ·        │
        │   credit_stress                                               │
        │   → list[ScreenResult] with unified triage metrics            │
        └───────────────────────────┬───────────────────────────────────┘
                                    ▼
        ┌────────────────────────────────────────────┐
        │ [8] watchlist merge / dedup  (Pre-Gate 0.1)│
        │  pre_gate_watchlist (upsert on ticker)     │
        │  priority = track_count desc               │
        │  track_count ≥ 2 → escalate = 1            │
        │  pre_gate_runs records cadence             │
        └───────────────────┬────────────────────────┘
                            ▼
        ┌──────────────────────────────────┐
        │ [9] triage table (console, 2 min)│
        │  sorted by priority, then rank   │   ← FINAL OUTPUT (v1); manual read
        │  escalate=1 rows flagged         │
        └──────────────────────────────────┘

  UNTOUCHED: stock-triage skill, screened_universe, drawdown_3m,
             pit_screen (backtest-faithful path)
  DEFERRED:  routing escalate=1 rows into the triage/verdict queue
```

## Implementation Order

1. Unit 0 (fetch depth fix) + Unit 1 (metrics helpers) — no behavior change
   to existing screeners; add tests for depth-aware re-fetch.
2. Unit 2 (enrichment + `enrichment_cache` table) + Unit 8 (watchlist
   storage) — pure I/O units, independently testable with fixtures.
3. Units 3–7 — screeners in track order 2 → 3 → 1 → 4 (2/3 share the
   enrichment path and the mcap-filtered universe; 1 needs the aggregation;
   4 last since its gates are the most Finnhub-field-sensitive).
4. Unit 9 (`pre_gate` CLI + `--auto` cadence). No skill changes — the
   watchlist is consumed manually (console table / SQLite query) in v1.

## Testing Plan

- Unit tests with synthetic `PriceWindow`s for `metrics.py` (edge: short
  history, flat prices) and each screener's gates (pass/fail/`no_data`).
- Enrichment: mock Finnhub payloads (missing fields, None metrics) →
  `EnrichmentMetrics` with `None`s → screener records failure, no crash.
- Watchlist merge: fixture ScreenResults across tracks → assert dedup,
  `tracks` append, `priority`, `escalate`, `first_seen` preservation.
- `--auto` cadence: seeded `pre_gate_runs` + mocked index drawdown →
  correct track selection.

## Known Limitations (v1)

- **Not wired into triage**: nothing reads `pre_gate_watchlist` yet —
  output is the console table plus the SQLite rows; routing `escalate=1`
  tickers into the stock-triage / verdict queue is an explicit follow-up.
- OpenInsider market-wide feed is capped (~100 rows); deep insider history
  requires per-ticker `fetch_trades` — deferred.
- Finnhub free-tier metric freshness/latency for SI (biweekly FINRA data
  behind it) — acceptable for a weekly pre-filter.
- No point-in-time fidelity for the Pre-Gate (live Finnhub/Nasdaq data);
  backtests still go through `pit_screen` + `screened_universe`.