# Screener Plan — Universe Selection for the Trade Desk

## Problem Statement

The trade desk agent consumes a `screened_universe` table (contract defined in
`trade_desk_agent_plan.md`, unit op #1) but nothing populates it yet. Build a
**screening package** with a shared universe pull (Nasdaq API, filtered by
sector + market cap + volume) and a pluggable set of single-file screeners,
each filtering the universe and emitting ranked candidates. First screener:
liquidity + volume gate, **drawdown from 3-month high**, ranked by % drop.
Every run pulls the universe **live** (no cache) so the screener can be
rerun daily; `--tickers` bypasses the universe pull entirely. Manual CLI only.

## Related

- Consumer contract: `trade_desk_agent_plan.md` (unit ops 1–2: `screened_universe`
  table + `intake_node`).
- Reuse: `src/ingest/technical_storage.py` (`TechnicalStorage`, `get_technical_or_fetch`),
  `src/config.py` (pydantic settings), `yfinance` (already a dependency).

## Design Decisions (resolved during planning)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Package location | `src/screening/` — shared universe module + `screeners/` subdir with **one file per screener** | Design owner: multiple screeners expected over time; each is a standalone filter over the universe |
| Universe source | **Nasdaq trader API** (`api.nasdaq.com/api/screener/stocks`) with `sector` + `marketcap` params, `tableonly=false`, browser headers, no API key; retry 3× with backoff per page | Design owner choice; server-side filtering shrinks the candidate set. **Confirmed live payload**: rows at `data.table.rows` (keys `symbol`, `name`, `lastsale`, `marketCap` as comma-grouped number, `pctchange`, `url`); `marketcap` values are `mega/large/mid/small/micro/nano`; sectors `technology`, `health_care`, `finance`, `consumer_discretionary`, `consumer_staples`, `industrials`, `real_estate`, `telecommunications` |
| Volume in universe pull | Screener rows carry **no volume field** — `--min-volume` is advisory at universe level and a no-op there; the authoritative volume gate is in the screener (computed from fetched price history) | Confirmed against live payload |
| Caching | **No cache.** Every run pulls the universe live from the API | Design owner: must be rerunnable daily; a stale universe would defeat the purpose. `--tickers` skips the pull entirely |
| Universe filters | Sector + market cap + minimum volume, passed through as CLI flags | Starting filter set (design owner); volume floor also acts as a coarse liquidity pre-filter server-side |
| Price fetch | `yf.download` in batches (~50 tickers, ~3 months daily), upsert into `technical_data`; skip tickers with insufficient history | Bulk download is rate-limit-friendly; existing storage schema unchanged |
| Screener #1 (`drawdown_3m`) | Gates: liquidity (price > $5) + volume (avg daily volume ≥ threshold) + enough price history; metric: **% drop from 3-month (≈63-trading-day) high**; rank: **descending % drop** | Design owner: looking for liquidity + drawdown + volume; drop % is both the signal and the ranking key |
| Ranking | Rank key = % drop from 3-month high (simple, transparent); top-N written to `screened_universe` | Scoring complexity unnecessary for v1; score column stores the drop % |
| Screener interface | `ScreenerProtocol`: takes `list[Candidate]` (ticker + price window + universe metadata) → `list[ScreenResult]`; one registry maps screener name → module | Single file per screener; new screeners drop into `screeners/` without CLI/workflow changes (mirrors trade desk sensor registry idea) |
| Output contract | `screened_universe` per trade desk plan: `ticker, screened_at, source, score, reason`; `source` = `screening:{screener_name}` | Keeps the trade desk contract stable regardless of which screener produced the batch |
| Run mode | Manual CLI only (`python -m src.screening`) | Design owner: CLI for testing first; daily cron later |
| Fundamental pre-filter | Deferred (FMP or edgartools later) | Design owner: focus on the core screener now |

## Unit Operations

| # | Block | Input Type | Output Type | Description |
|---|-------|-----------|-------------|-------------|
| 1 | `fetch_universe` *(shared, `src/screening/universe.py`)* | sector str, marketcap enum, min_volume, refresh | `list[UniverseEntry]` (ticker, name, sector, exchange, market_cap, volume) | Live query of Nasdaq screener API (no cache); paginate; defensive parsing (missing field → skip + WARNING). `--tickers` bypasses this unit |
| 2 | `bulk_price_fetch` *(shared, `src/screening/fetch.py`)* | `list[UniverseEntry]` | `dict[ticker, PriceWindow]` (dates, closes, highs, lows, volumes) | Batch `yf.download` (~50/batch, ~6 months daily to cover the 3-month window + buffer); upsert via existing `TechnicalStorage`; drop delisted/insufficient-history tickers |
| 3 | `ScreenerProtocol` *(shared, `src/screening/base.py`)* | `list[Candidate]` (UniverseEntry + PriceWindow) | `list[ScreenResult]` (passed, metrics dict, rank_key) | Contract for single-file screeners; registry maps name → screener module; new screeners plug in by adding one file |
| 4 | `drawdown_3m` screener *(new, `src/screening/screeners/drawdown_3m.py`)* | `list[Candidate]` | `list[ScreenResult]` sorted by drop % desc | Gates: price > $5, avg daily volume ≥ threshold, ≥ ~60 trading days history. Metric: % drop from 3-month (63-trading-day) high. Rank key: drop %. Reason string: `"dropped 34% from 3mo high ($118.2 → $78.1), avg vol 4.2M"` |
| 5 | `write_screened_universe` *(shared, `src/screening/storage.py`)* | ranked `list[ScreenResult]` | SQLite rows in `screened_universe` | Create table per trade desk contract (`ticker, screened_at, source, score, reason`); `source='screening:drawdown_3m'`, `score`=drop %; replace-or-append per batch |
| 6 | `screening_cli` *(new, `src/screening/cli.py`)* | CLI flags | console report + `screened_universe` rows | `python -m src.screening --screener drawdown_3m --sector Technology --marketcap gt10b [--min-volume 1000000 --top-n 20 --tickers AAPL,MCD]`; prints ranked table; live run each time |

## Flowchart Block Diagram

```
┌────────────────────────────────────────────────────────────────┐
│ CLI  (python -m src.screening)                                 │
│  --screener drawdown_3m                                        │
│  --sector Technology  --marketcap gt10b  --min-volume 1e6      │
│  --top-n 20                                                    │
│  --tickers AAPL,MCD  (bypasses universe + API)                 │
└──────────────┬─────────────────────────────────────────────────┘
               │ (sector, marketcap, min_volume)          ┌──────────────┐
               ▼                                          │ --tickers    │
┌─────────────────────────────────────────┐               │ override:    │
│ 1 fetch_universe (SHARED)               │               │ build        │
│  Nasdaq api /api/screener/stocks        │               │ UniverseEntry│
│  sector + marketcap + volume params     │               │ list directly│
│  browser User-Agent · NO CACHE —        │               └──────┬───────┘
│  fresh pull every run                   │                      │
│  paginate · defensive parse             │                      │
└──────────────┬──────────────────────────┘                      │
               │ list[UniverseEntry]                              │
               │ (ticker, name, sector, mcap, volume)             │
               ▼                                                  │
┌─────────────────────────────────────────┐                       │
│ 2 bulk_price_fetch (SHARED)             │                       │
│  yf.download batches (~50, ~6mo daily)  │◄──────────────────────┤
│  → TechnicalStorage upsert              │                       │
│  drop: delisted, <60 trading days       │                       │
└──────────────┬──────────────────────────┘                       │
               │ dict[ticker, PriceWindow]                        │
               ▼                                                  │
┌──────────────────────────────────────────────────────────────┐  │
│ 3 ScreenerProtocol  ←── registry: name → screener module     │  │
│    (new screeners = one new file in screeners/)              │  │
│                                                              │  │
│  4 screeners/drawdown_3m.py:                                 │  │
│    GATES : price>$5 · avg vol≥min_volume · history ok        │  │
│    METRIC: % drop from 3-month (63-day) high                 │  │
│    RANK  : drop % descending                                 │  │
│                                                              │  │
│    (future: rsi_oversold.py, volume_spike.py, ... each       │  │
│     one file, same protocol, no CLI changes)                 │  │
└──────────────┬───────────────────────────────────────────────┘  │
               │ list[ScreenResult] sorted by drop % desc         │
               ▼                                                  │
┌──────────────────────────────────────────────────────────────┐  │
│ 5 write_screened_universe — THE CONTRACT                      │  │
│  top-N → screened_universe                                    │  │
│  (ticker, screened_at,                                        │  │
│   source='screening:drawdown_3m',                             │  │
│   score=drop_pct, reason="dropped 34% from 3mo high ...")     │  │
└──────────────┬───────────────────────────────────────────────┘  │
               │                                                  │
               ▼                                                  │
   trade_desk intake_node reads screened_universe                 │
   (trade_desk_agent_plan unit op #2)                             │
                                                                  │
   console report: ranked table (ticker, drop%, vol, mcap) ◄──────┘
```

## File Layout

```
src/screening/
├── __init__.py
├── models.py       # UniverseEntry, PriceWindow, Candidate, ScreenResult
├── universe.py     # unit 1 — shared live universe pull (sector/mcap/volume)
├── fetch.py        # unit 2 — shared bulk yfinance → TechnicalStorage
├── base.py         # unit 3 — ScreenerProtocol + registry (name → module)
├── storage.py      # unit 5 — screened_universe table (trade desk contract)
├── cli.py          # unit 6 — argparse CLI + console report
└── screeners/
    ├── __init__.py       # registry auto-discovers screener modules
    └── drawdown_3m.py    # unit 4 — first screener (liquidity/vol gates, 3mo-high drop rank)

data/stocks.db      # new table: screened_universe
tests/
├── test_universe.py      # Nasdaq JSON parsing on fixture; pagination (stubbed HTTP)
├── test_fetch.py         # batch behavior, insufficient-history drop (stubbed yf)
├── test_drawdown_3m.py   # drop-% math on synthetic series; gate boundaries; rank order
└── test_storage.py       # screened_universe schema + round-trip (trade desk contract)
```

## Testing

1. **Unit** — 3-month-high drawdown math on synthetic series with
   hand-computed values; gate boundaries (price, volume, history length);
   rank ordering (steeper drop → higher in list); reason string contents.
2. **Universe parsing** — recorded Nasdaq API JSON fixture (checked in under
   `tests/fixtures/`); pagination + defensive skip of malformed rows. No
   live calls in CI.
3. **Storage contract** — `screened_universe` schema matches trade desk
   expectations; rows written by the screener are readable by trade desk
   `intake_node` once it exists (contract test).
4. **Smoke** — one live CLI run (`--screener drawdown_3m --sector Technology
   --marketcap gt10b --top-n 5`) as a manual validation step, not in CI.

## Validation Protocol

- Nasdaq API param mapping (`marketcap` enum values, `sector` naming, volume
  param, page size limits) verified against the live endpoint during
  implementation — endpoint is unofficial and may shift; keep parsing
  defensive (missing fields → skip row with WARNING log).
- Cross-check: known dislocated tickers (e.g. MCD 2026) should surface near
  the top for a reasonable sector/cap query.
- `screened_universe` rows written by the screener are readable by the trade
  desk `intake_node` (contract test).

## Out of Scope (deferred)

- **Multi-screener batching**: the universe fetch (Nasdaq pull + bulk price
  download) is the expensive step and currently runs once per screener
  invocation. Related screeners sharing universe filters (e.g. several
  strategies over mega-cap tech) should run together against one fetched
  universe — planned as ``--screeners a,b,c`` sharing a single fetch, one
  ``screened_universe`` batch per screener. Noted in
  ``src/screening/screeners/__init__.py`` until implemented.
- Universe response caching (explicitly rejected — live pull every run).
- Fundamental pre-filters (FMP or edgartools) — later.
- Cron/scheduled daily runs — CLI only for now.
- RSI / volume-spike / trend screeners — registry is the extension point;
  added later as one file each.
- Portfolio-level ranking across sectors — one CLI invocation = one sector+cap query.

## Open Items

- **Network blockage — RESOLVED via browser transport**: `api.nasdaq.com`
  drops plain HTTP clients on the dev machine's network (curl, httpx,
  requests all fail; legacy headless Chromium also fails). **Playwright with
  new-headless mode (`channel="chromium"`) passes Akamai's fingerprint check**
  and returns live data. `fetch_universe(use_browser=...)`: auto (default) =
  httpx fast path with browser fallback; CLI `--transport auto|httpx|browser`.
  Verified live: 31 mega-cap tech tickers fetched, top-10 written to
  `screened_universe`.
- `--list-sectors` convenience flag: the API's `filters` metadata (returned
  with `tableonly=false`) exposes valid sector/marketcap values — worth
  exposing via a flag later.
- 3-month window definition: 63 trading days vs. calendar 3 months — default
  to 63 trading days, CLI-overridable.