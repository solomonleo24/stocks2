# Portfolio Agent Backtest Plan — Full-Loop Day-by-Day Replay

## Problem Statement

The trade desk workflow (v1, `feat/trade-desk-workflow`) makes per-ticker
decisions, but the target system is an **agent that owns a portfolio**: it
screens daily, filters on fundamentals, reads technical + news signals, and
issues recommendations with position sizes — then we replay the past year to
see what worked, and iterate. Today that loop is impossible: news can't be
fetched as-of a date, fundamentals are latest-only in the cache, screening is
live-API-only, there is no portfolio state, and nothing simulates execution or
grades outcomes.

This plan builds the full backtest harness: **run the agent on a day in the
past year → paper-execute trades → review what worked → improve.**

## Decisions (resolved with design owner)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Backtest window | 1 year: 2025-12-20 → today | Cached `technical_data` runs to 2026-12-18 |
| Universe | **Option A**: the 34 tickers cached in `technical_data` | Zero setup; pre-screening by mkt cap/industry allows per-industry optimization later |
| Screening cadence | PIT `drawdown_3m` re-run **daily** from cached prices | Faithful "field" flow; no lookahead from today's screen |
| Run trigger | Agent runs **only on days with screener triggers or open positions** | ~10x LLM cost reduction; field-faithful ("no setup → no trade") |
| Agent shape | One **portfolio-owning orchestrator**: per-ticker fast work on Server B (Qwen2.5-7B), ONE portfolio-level reason/verdict call on Server A (Qwen4-35B) per trigger day | llama-server serializes per model anyway; portfolio ownership = one brain, many sensors |
| Position sizing | Max **2% of portfolio** per position; **max 20 positions (40% deployed)**; $100k paper portfolio | 20 slots × 2% ≈ 5 stop-outs to trip the trailing stop; coherent risk budget |
| Portfolio stop | **Trailing**: equity −10% from peak → close everything (next open), pause entries | Standard risk-off rule (owner confirmed option a) |
| Risk-off re-arm | **20 trading-day cooldown** after liquidation, then entries resume | Proposed default — tunable; flagged for review |
| Fundamentals PIT | **Fix the cache**: retain per-fiscal-year rows, lazy EDGAR backfill (10y) on first screen-pass/hold; PIT query = latest `filing_date ≤ as_of` | Owner: "we need to fix that" |
| PIT fundamentals scope | Margins/debt/FCF metrics are PIT (from table); **DCF fair value + EarningsPower stay today-advisory** in backtest (caveated in reports) | DCF inputs aren't in the table; rebuilding PIT DCF is a later phase |
| News | **SQLite cache** keyed (ticker, datetime); `as_of` param on `get_company_news`; lazy backfill for candidates/positions only | Owner: "Cache" |
| Execution | Paper portfolio, fills at **next open** from cached OHLCV; **no per-position stop in v1** (agent decides exits; global trailing stop only) | Deterministic layer stays dumb; agent owns decisions |
| Slippage/costs | **5 bps slippage** on fills, no commissions | Proposed default — flagged for review |
| Benchmark | Equal-weight buy-and-hold of the 34-ticker universe over the window | No index data cached; honest local baseline |
| Overfitting guard | Split window: **optimize on first 6 months, validate on last 6**; never tune on the same data twice | Plan's validation protocol extended to the agent loop |

## Related

- Builds on: `trade_desk_agent_plan.md` (v1 workflow, branch `feat/trade-desk-workflow`)
- Reuses: `src/backtest/engine.py` execution-rule vocabulary (vol-target, stops) —
  but this harness backtests **agent decisions**, not bare signals
- `src/screening/` (drawdown_3m screener, `screened_universe` contract)
- `src/finnhub_news/` (company news tooling)
- `src/fundamentals/` (EDGAR cache, valuation)

## Architecture

```
                 ┌────────────────────────────────────────────┐
                 │  backtest_agent.py harness (daily loop)    │
                 │  for each trading day t in [start, end]:   │
                 └───────────────┬────────────────────────────┘
                                 │ as-of = t
        ┌────────────────────────┼─────────────────────────────┐
        ▼                        ▼                             ▼
┌───────────────┐   ┌─────────────────────┐        ┌────────────────────┐
│ PIT screen    │   │ portfolio_state     │        │ trailing-stop check │
│ drawdown_3m   │   │ (SQLite: cash,      │        │ equity vs peak −10% │
│ over 34 names │   │ positions, equity)  │        │ → liquidate+risk-off│
└───────┬───────┘   └──────────┬──────────┘        └─────────┬──────────┘
        │ candidates           │ positions                    │
        └──────────┬───────────┴──────────────────────────────┘
                   ▼   (run only if candidates or positions exist)
        ┌─────────────────────────────┐
        │ orchestrator (portfolio     │
        │ agent loop — reuses         │
        │ trade_desk building blocks) │
        │                             │
        │ 1 fundamentals filter (B)   │  PIT margins/debt/FCF from cache;
        │    DISTRESS names blocked   │  lazy EDGAR backfill on first touch
        │ 2 sensors + quant (Python)  │  bands snapshot, quant cases
        │ 3 news (cache, per name)    │
        │ 4 allocate (Python)         │  2%/pos, 20 max, cash check,
        │                             │  risk-off gate
        │ 5 portfolio verdict (A)     │  ONE call: per-ticker actions
        │                             │  BUY/EXIT/HOLD + sizes ≤ caps
        └──────────────┬──────────────┘
                       ▼
        ┌─────────────────────────────┐
        │ paper execution (Python)    │  orders fill NEXT open, 5bps slip;
        │ mark-to-market daily        │  positions/cash/equity updated
        └──────────────┬──────────────┘
                       ▼
        ┌─────────────────────────────┐
        │ journal + daily report      │  decisions, equity, report per day
        │ score_outcomes (CLI)        │  30/90/180d grades, review report
        └─────────────────────────────┘
```

## Unit Operations

| # | Block | Input | Output | Description |
|---|-------|-------|--------|-------------|
| 1 | `fundamentals` PIT fix *(modify `src/ingest/db.py`)* | Fundamental objects | per-fiscal-year rows | `upsert_fundamental` keeps history (schema already allows); fix empty `fiscal_year_end` (derive from `period_end_date` when missing) |
| 2 | `backfill_fundamentals` CLI *(new, `src/fundamentals/cli_backfill.py`)* | tickers, years | EDGAR filing history rows | Enumerate 10-Ks via edgartools, upsert each fiscal year; rate-limit paced; lazy-triggered by orchestrator on first touch |
| 3 | `get_fundamental_as_of` *(new, `src/fundamentals/pit.py`)* | ticker, as_of | metrics row or None | Latest cached filing with `filing_date ≤ as_of`; returns margins/debt/FCF + period info; no EDGAR calls |
| 4 | `news_articles` table + cache-aware news *(modify `src/finnhub_news/`)* | ticker, as_of, days | articles from cache | Read-through cache; `get_company_news(ticker, days, as_of=None)`; probe call first to verify tier's historical reach |
| 5 | `backfill_news` CLI *(new)* | tickers, start, end | cached articles | Date-chunked finnhub fetch respecting rate limits |
| 6 | PIT screen CLI *(modify `src/screening/`)* | as_of date | `screened_universe` rows | Build 34-ticker candidate windows from `technical_data` ≤ as_of, run `drawdown_3m`, write with `screened_at=as_of` |
| 7 | `PaperPortfolio` *(new, `src/backtest/paper_portfolio.py`)* | orders, OHLCV | positions/cash/equity | Next-open fills, 5bps slip, mark-to-market, trailing-stop liquidation, exposure caps enforced |
| 8 | `allocator` *(new node)* | quant cases + caps + positions | per-ticker size envelopes | Hard caps: 2%/pos, 20 pos, cash available, risk-off → no entries |
| 9 | `portfolio_verdict` *(new node, Server A)* | formatted candidates + positions + quant | JSON actions[] | ONE call/day: {ticker, action BUY/EXIT/HOLD, size_pct, rationale, cited_inputs} |
| 10 | `orchestrator` *(new, `src/agents/portfolio/`)* | as_of date | decisions + state updates | Wires 3,4,6,7,8,9; trigger logic; reuses trade_desk sensors/quant |
| 11 | `backtest_agent.py` *(new, `scripts/`)* | start, end | journaled run | Daily loop; idempotent resume (skip journaled days); daily report + equity |
| 12 | `score_outcomes` CLI *(new)* | journal rows | graded decisions | 30/90/180d realized vs verdict; win rate; sector breakdown; equity vs benchmark |

## File Layout

```
src/fundamentals/
├── pit.py               # get_fundamental_as_of + lazy backfill trigger
└── cli_backfill.py      # EDGAR filing-history backfill

src/finnhub_news/
├── storage.py           # news_articles cache (read-through)
└── cli_backfill.py      # historical news backfill

src/screening/
└── pit_screen.py        # as-of screening from technical_data

src/backtest/
└── paper_portfolio.py   # PaperPortfolio: fills, marks, stop, caps

src/agents/portfolio/
├── __init__.py
├── state.py             # PortfolioState TypedDict + dataclasses
├── orchestrator.py      # the daily agent loop (reuses trade_desk nodes)
├── allocator.py         # sizing envelopes (pure Python)
├── prompts.py           # portfolio verdict prompt (Server A)
└── cli.py               # single-day live/replay run

src/agents/trade_desk/   # v1 stays; sensors/quant/fundamental-classifier
                         # reused as building blocks (imports, no rewrite)

scripts/
└── backtest_agent.py    # the year-long harness

data/stocks.db           # new tables: news_articles; modified: fundamentals
                         # (multi-year rows); new: portfolio_state,
                         # portfolio_orders, portfolio_equity
```

## Pseudocode Sketch (key components)

### 1. PIT fundamentals (`src/fundamentals/pit.py`)

```python
def get_fundamental_as_of(ticker: str, as_of: str, db_path) -> dict | None:
    """Latest cached filing filed on or before as_of. Pure SQL, no EDGAR."""
    row = SELECT * FROM fundamentals
          WHERE ticker = ? AND filing_date != '' AND filing_date <= as_of
          ORDER BY filing_date DESC LIMIT 1
    # returns margins, debt ratios, FCF margin, revenue, fiscal_year_end

def ensure_history(ticker: str, years: int = 10) -> None:
    """Lazy backfill: if cache holds < 3 filings for ticker, fetch history."""
    if cached_filing_count(ticker) >= 3: return
    for filing in edgar_10k_history(ticker, years): upsert_fundamental(filing)
```

Fix in `upsert_fundamental`: stop clobbering; derive `fiscal_year_end` from
`period_end_date` when the extractor leaves it empty (fixes AAPL/AMD/DIS/…).

### 2. News cache (`src/finnhub_news/storage.py`)

```python
# table: news_articles(id PK, ticker, datetime_utc, headline,
#                      source, summary, url, category, fetched_at,
#                      UNIQUE(ticker, datetime_utc, headline))

def get_company_news(ticker, days=5, as_of=None) -> FinnhubCompanyNews:
    if as_of is None:
        articles = finnhub_fetch(ticker, days)      # today's behavior
        cache_write(ticker, articles)               # write-through
    else:
        articles = cache_query(ticker, as_of - days, as_of)
        if not articles and cache_empty_for_window:  # one live top-up
            articles = finnhub_fetch_range(ticker, as_of - days, as_of)
            cache_write(ticker, articles)
    return articles
```

**Probe first:** one `company_news(AAPL, from=today-30d)` call to confirm the
API tier returns historical news; if not, backtest news = cache-empty and the
decline-cause prompt runs without news (degrades to UNCLEAR — honest).

### 3. PIT screening (`src/screening/pit_screen.py`)

```python
def screen_as_of(as_of: str, db_path) -> list[ScreenResult]:
    tickers = SELECT DISTINCT ticker FROM technical_data
    candidates = [Candidate(ticker, window(rows ≤ as_of)) for each]
    results = drawdown_3m.screen(candidates)
    ScreenedUniverseStorage.write_batch(passers, source="pit:drawdown_3m",
                                        screened_at=as_of)
```

### 4. Paper portfolio (`src/backtest/paper_portfolio.py`)

```python
@dataclass
class Position: ticker, shares, avg_entry, entry_date, sector

class PaperPortfolio:
    cash: float = 100_000
    positions: dict[str, Position]
    peak_equity: float
    risk_off_until: int | None      # trading-day index (cooldown)

    def mark_to_market(self, day_rows) -> float: ...        # equity @ close
    def check_trailing_stop(self) -> bool:
        """equity ≤ peak × 0.90 → queue full liquidation + set cooldown."""
    def execute_next_open(self, orders, next_day_rows):
        """Fills at open × (1 ± 0.0005); enforce 2%/pos + 20-pos caps
        at order-build time (allocator), re-verify at fill."""
    def can_enter(self, ticker) -> bool:
        """not risk-off, slots left, cash ≥ size."""
```

State persisted to SQLite (`portfolio_state`, `portfolio_orders`,
`portfolio_equity`) so the harness resumes idempotently.

### 5. Allocator (pure Python, hard caps)

```python
def allocate(candidates, positions, portfolio, day) -> dict[ticker, SizeEnvelope]:
    if portfolio.risk_off(day): return {}                    # no entries
    free_slots = 20 - len(positions)
    for cand in ranked_by_screen_score(candidates)[:free_slots]:
        if cand.ticker in positions: continue                # adds handled
                                                      # by verdict node
        env = SizeEnvelope(max_pct=2.0,
                           cash_cap=portfolio.cash_available,
                           blocked_by_distress=(cand.decline_cause == "DISTRESS"))
    return envelopes
```

### 6. Portfolio verdict (Server A — ONE call per trigger day)

```python
PORTFOLIO_VERDICT_SYSTEM = (
    "You are the portfolio manager. You receive screened candidates with "
    "quantified setups and your current book. Decide per ticker. Reply "
    "ONLY with JSON."
)

prompt = (
    format_candidates(quant_cases, decline_causes, news_digests)  # Server B outputs
    + format_book(positions, cash, equity, drawdown, risk_off)
    + format_caps("max 2% per position, 20 positions, "
                  + per-ticker envelopes from allocator)
    + """
Reply ONLY:
{"actions": [{"ticker": ..., "action": "BUY"|"ADD"|"EXIT"|"HOLD",
              "size_pct": <≤ envelope>, "conviction": 0-1,
              "target_price": n|null, "stop_price": n|null,
              "rationale": "...", "cited_inputs": [...]}],
 "portfolio_note": "<one line>"}
"""
)
# parse-guard → unparseable = all HOLD; DISTRESS gate re-checked in code;
# size_pct clamped to allocator envelope.
```

### 7. Orchestrator daily step (`src/agents/portfolio/orchestrator.py`)

```python
def run_day(as_of: str) -> DayResult:
    rows = technical_data(all 34, ≤ as_of)
    portfolio.mark_to_market(rows)
    if portfolio.check_trailing_stop():
        orders += portfolio.liquidate_all()          # fills next open

    candidates = screen_as_of(as_of)                  # op 6
    positions = portfolio.open_tickers()
    if not candidates and not positions:
        return DayResult(ran=False)                   # trigger: nothing to do

    ensure_history(...)                               # lazy EDGAR (op 2)
    for t in candidates + positions:
        fund = get_fundamental_as_of(t, as_of)        # PIT metrics (op 3)
        news = get_company_news(t, days=7, as_of=as_of)  # cache (op 4)
        cause = classify_decline_cause(Server B, fund, news)   # reuse trade_desk
        snaps = sensor_snapshot(t, rows[t])                     # reuse sensors
        qc    = build_quant_case(...)                            # reuse quant
    envelopes = allocate(candidates, positions, portfolio, day)  # op 8
    verdict   = portfolio_verdict(Server A, ...)                 # op 9
    orders    = to_orders(verdict, envelopes, portfolio)
    portfolio.execute_next_open(orders, next_day_rows)
    journal_day(as_of, verdict, portfolio, report_md)
```

### 8. Harness (`scripts/backtest_agent.py`)

```python
# python scripts/backtest_agent.py --start 2025-12-20 --end 2026-12-18
days = trading days from technical_data union
for d in days:
    if journaled(d): continue                         # idempotent resume
    result = run_day(d)
    print(equity, open_positions, actions)            # progress
# end: summary — equity curve, trade count, hit rate placeholder
```

### 9. Scoring (`score_outcomes` CLI)

```python
# For each journaled BUY/EXIT at date t with ticker k:
#   realized_30/90/180d = close(t+h)/close(t) - 1  (from technical_data)
# review report:
#   - equity vs equal-weight 34-ticker benchmark
#   - per-action grade: did the thesis (cited_inputs) play out?
#   - win rate by sector, by z-score bucket, by decline cause
#   - risk-off episodes: did the stop save us?
```

## Testing

1. **Unit** — PIT query (filing_date filter, empty-date rows excluded);
   news cache write/read/window query; PaperPortfolio fills (next-open,
   slippage), trailing-stop trigger, cap enforcement, cooldown; allocator
   envelopes; verdict parse-guard + DISTRESS gate + size clamp.
2. **Integration** — orchestrator over a 5-day window with stubbed LLM and
   synthetic OHLCV: trigger logic (quiet days skip), lazy backfill fires once,
   journal rows + daily reports written, resume skips journaled days.
3. **Smoke** — real run over 5 recent days on the 34-ticker universe with
   both servers up; eyeball the daily reports.
4. **Full backtest** — the year; graded only after the smoke pass.

## Validation Protocol / Overfitting Guard

- The year splits into **optimization half (first 6 months)** and
  **validation half (last 6)**. Any strategy/prompt/parameter change is
  tuned on the first half, then frozen and re-run on the second.
- Benchmark: equal-weight buy-and-hold of the universe — the agent must beat
  it *after* its 60% cash drag to justify complexity.
- Every parameter added (cooldown length, slippage, caps) is logged in the
  run metadata so reports are reproducible.

## Out of Scope (deferred)

- Wider universe / PIT index membership (Option B/C from discussion).
- PIT DCF and PIT EarningsPower (advisory-today in backtest, caveated).
- Per-position stops (agent exits + global trailing stop only, v1).
- Commissions, borrow, dividends, splits beyond Yahoo's adjusted prices.
- Per-industry strategy tuning (the journal captures sector data for it).
- Auto-execution (permanent per AGENTS.md).

## Open Items

- Finnhub tier historical reach — probe call before designing around it.
- Risk-off cooldown length (proposed 20 trading days) — confirm or tune.
- Slippage 5 bps — confirm or set to 0.
- Whether EXIT decisions should also manage partial exits (proposed:
  v1 is all-or-nothing per position).
```