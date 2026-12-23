# OpenInsider Scraper Plan

## Problem Statement

Build a simple CLI that queries http://openinsider.com for recent insider
stock purchases for a target ticker. OpenInsider serves static HTML, so a
plain `httpx` GET + BeautifulSoup parse of the `table.tinytable` results
table is sufficient — no Playwright/browser needed. Stateless tool, no DB.

## Unit Operations

| Block | Input | Output | Transform |
|---|---|---|---|
| `cli.parse_args` | argv | `argparse.Namespace` | tickers, --days, --limit, --latest, --json |
| `scraper.fetch_trades` | ticker str | raw HTML str | HTTP GET `search?q={T}&xp=1&cnt=N`, UA header, polite delay |
| `scraper.fetch_latest_purchases` | — | raw HTML str | HTTP GET `/insider-purchases` |
| `scraper.parse_table` | HTML str | `list[dict]` | bs4/lxml, tinytable rows → keyed cells |
| `models.parse_trade` | dict | `InsiderTrade` | "$55.23"→55.23, "+281"→281, "+$15,520"→15520, dates→date |
| `cli.main` | tickers | printed table/json | client-side filter trade_date >= today−days, sort desc |

## Flowchart

```
 CLI: python -m src.openinsider.cli AAPL --days 90 --limit 25
                    │
                    ▼
┌────────────────────────────────┐
│  cli.py (argparse)             │
└───────────────┬────────────────┘
                │ list[str] tickers + options
                ▼
┌────────────────────────────────┐
│  scraper.py                    │  GET ?q={T}&xp=1&cnt=250
│  fetch_trades / fetch_latest   │  UA header, httpx, ~1s delay
└───────────────┬────────────────┘
                │ raw HTML
                ▼
┌────────────────────────────────┐
│  models.py                     │  InsiderTrade (pydantic)
│  parse_trade + helpers         │  normalize money/qty/dates
└───────────────┬────────────────┘
                │ list[InsiderTrade]
                ▼
┌────────────────────────────────┐
│  filter + output (cli.py)      │  rich table or --json
└────────────────────────────────┘
```

## Decisions

- No Playwright — static HTML confirmed via live probe.
- No storage/DB — stateless query tool.
- Client-side date filtering (avoid finicky `tdr` URL param).
- `--latest` mode reuses parser against `/insider-purchases`.
- Politeness: custom UA, ~1s delay between tickers, no parallelism.