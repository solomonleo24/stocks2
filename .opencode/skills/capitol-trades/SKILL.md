---
name: capitol-trades
description: Pull politician stock trade data from capitoltrades.com
---

# Capitol Trades

Pull and analyze politician stock trade data from capitoltrades.com.

## Trigger

Use this skill when the user asks to:

- Look up stock trades by a specific politician (e.g., Nancy Pelosi, Mike Johnson)
- Look up trades by a stock ticker or company name
- Get trading statistics for a politician or asset
- See the most traded stocks by politicians
- Analyze buy momentum signals from politician activity
- Get party-level buy/sell breakdowns
- Query saved politician trade data from the local database

## Inputs

| Parameter | Required | Description | Example |
|-----------|----------|-------------|---------|
| `--politician` | Conditional | Politician name (used with `trades` or `stats` commands) | `"Nancy Pelosi"`, `"Mike Johnson"` |
| `--symbol` | Conditional | Ticker symbol or issuer name (used with `trades`, `stats`, or `query`) | `"AAPL"`, `"NVIDIA"` |
| `--days` | No | Lookback period in days (default: 90) | `30`, `90`, `180`, `365` |
| `--limit` | No | Max results to return (defaults vary by command) | `10`, `50` |
| `--action` | No | Filter by trade action (query command) | `"BUY"`, `"SELL"`, `"RECEIVE"`, `"EXCHANGE"` |
| `--party` | No | Filter by political party (query command) | `"DEMOCRAT"`, `"REPUBLICAN"` |
| `--start-date` | No | Filter trades on or after this date (query command) | `"2025-01-01"` |
| `--end-date` | No | Filter trades on or before this date (query command) | `"2025-06-30"` |
| `--json` | Conditional | Output file path (save-trades command) | `"capitol_trades.json"` |

## Commands

### `scrape` — Scrape latest trades

Fetches the most recent politician trades from capitoltrades.com.

```bash
python -m src.capitol.cli scrape --limit 50
```

Returns all trade details (politician, issuer, action, size, dates) for the latest filings. Saves to SQLite and ChromaDB by default.

### `trades` — Trades by politician or symbol

Fetches trades filtered by a specific politician or stock ticker.

```bash
# By politician
python -m src.capitol.cli trades --politician "Nancy Pelosi" --days 90

# By stock ticker
python -m src.capitol.cli trades --symbol AAPL --days 90
```

Returns filters applied and list of individual trades with politician/issuer details, action, size range, and dates.

### `stats` — Trading statistics

Gets aggregated trading statistics for a politician or asset.

```bash
# Politician stats
python -m src.capitol.cli stats --politician "Nancy Pelosi"

# Asset stats
python -m src.capitol.cli stats --symbol AAPL
```

Returns total trades, buy/sell/receive/exchange counts, buy-sell ratio, and top holdings or most active traders.

### `top-traded` — Most traded assets

Ranks assets by total politician trade count.

```bash
python -m src.capitol.cli top-traded --limit 10 --days 90
```

Returns ranked list of assets with issuer name, ticker, and trade count.

### `buy-momentum` — Net buyer assets

Identifies assets where politicians are net buyers (buys > sells).

```bash
python -m src.capitol.cli buy-momentum --limit 10 --days 90
```

Returns assets ranked by buy/sell ratio and net buy volume. Useful for spotting accumulation signals.

### `party-momentum` — Party buy breakdown

Categorizes assets into consensus (both parties), Democrat favorites, and Republican favorites.

```bash
python -m src.capitol.cli party-momentum --limit 5 --days 90
```

Returns three categories of assets with per-party buy/sell breakdowns.

### `query` — Query saved trades

Searches the local SQLite database for saved trades.

```bash
python -m src.capitol.cli query --symbol AAPL --action BUY --limit 50
python -m src.capitol.cli query --politician "Pelosi" --party DEMOCRAT
python -m src.capitol.cli query --start-date 2025-01-01 --end-date 2025-06-30
```

Returns matching trades with all fields (politician, party, ticker, action, size, dates).

### `metadata` — Database info

Shows total trades saved and scrape metadata.

```bash
python -m src.capitol.cli metadata
```

### `save-trades` — Export to JSON

Scrapes and writes trades to a JSON file.

```bash
python -m src.capitol.cli save-trades --json capitol_trades.json --limit 50
```

## Output

All commands output JSON to stdout. Key structures:

### Trade object
- `politician` — name, party, chamber, state
- `issuer` — name, ticker
- `dates` — disclosure_date, trade_date, reporting_gap_days
- `action` — BUY, SELL, RECEIVE, EXCHANGE
- `size_range` — e.g., "$1,000,001 - $5,000,000"
- `price` — optional executed price

### Stats response
- `total_trades`, `buys`, `sells`, `receives`, `exchanges`
- `buy_sell_ratio` — buys divided by sells
- `most_traded_assets` / `most_active_traders` — top holdings or traders

### Buy momentum / party momentum
- Ranked assets with buy/sell counts, net buys, ratio
- Party breakdown: consensus, democrat_favorites, republican_favorites

### Query response
- `count` — number of matching trades
- `trades` — list of trade dicts matching the filters

## Workflow

1. User specifies what they want (politician trades, stock trades, stats, momentum, etc.)
2. Call the CLI script with the appropriate command and flags
3. Parse the JSON output for structured data
4. Synthesize the results for the user — surface patterns, notable trades, or signals
5. Optionally save scraped data to SQLite/ChromaDB for later RAG retrieval

## Notes

- Data source: [capitoltrades.com](https://www.capitoltrades.com) — politician stock trade disclosures
- All network requests are rate-limited to avoid being blocked (1.5–3s delay between pages)
- Results are cached in-memory for ID resolution (30 min TTL)
- Trades are persisted to SQLite (durable) and ChromaDB (vector search) when scraped
- Use `--days` to control lookback: 30, 90, 180, or 365
- The skill uses the `src.capitol` library for all scraping, filtering, and analytics
- Cite the data source when surfacing politician trade findings to the user
- Trade sizes are reported in ranges, not exact amounts (per Stock Act reporting rules)
