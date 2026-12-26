# AGENTS.md — Stocks Trading Agent

## Project Overview

An autonomous stock trading agent that runs locally on Apple hardware. The agent performs **fundamental analysis**, **technical analysis**, **sentiment analysis**, and **temporal prediction** (based on historical data including fundamentals, price history, and volatility) to recommend stocks and build profitable trading strategies that maximize returns while minimizing risk.

## Current Status: Information Gathering (Knowledge Base Building)

We are in the **information gathering stage**. The priority is building a knowledge base for the agent using:

- **ChromaDB (local)** — Store vectorized chunks for RAG retrieval
- **SQLite (local)** — Store raw/full web pages and structured data

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ |
| Vector DB | ChromaDB (persistent, local) |
| Structured DB | SQLite (local) |
| Embeddings | sentence-transformers (local, e.g. all-MiniLM-L6-v2) |
| Data Sources | SEC EDGAR, Yahoo Finance, news APIs (TBD) |
| LLM Integration | (TBD) |

## Financial Libraries

| Purpose | Library | Use Case |
|---------|---------|----------|
| SEC EDGAR filings | `edgartools` | Parse 10-K, 10-Q filings for fundamental data |
| Stock market data | `yfinance` | Historical price data, market data, volatility metrics |
| Sentiment analysis | BART (TBD) | Fine-tuned for text classification; may score news/sentiment signals |

## Architecture

```
                ┌─────────────┐
                │  Data Ingest │
                │  Pipeline    │
                └──────┬───────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
    ┌──────────┐ ┌─────────┐ ┌──────────┐
    │Fundamentals│ │Technical│ │ Sentiment │
    │  (Chunks)  │ │ (Chunks)│ │ (Chunks)  │
    └─────┬──────┘ └────┬────┘ └────┬─────┘
          │             │           │
          └─────────────┼───────────┘
                        ▼
                ┌─────────────┐
                │ ChromaDB    │
                │ (Vectors)   │
                └──────┬──────┘
                       │
                ┌──────┴──────┐
                │  RAG Retriev │
                │   + Synthesis│
                └──────┬──────┘
                       │
                ┌──────┴──────┐
                │ Agent Reason │
                │  Strategy    │
                └─────────────┘
```

## Directory Structure

```
stocks/
├── AGENTS.md            # This file — agent instructions
├── pyproject.toml       # Python project config + dependencies
├── data/                # Persistent data (git-ignored)
│   ├── chroma/          # ChromaDB persistent storage
│   └── stocks.db        # SQLite database
├── src/                 # Source code
│   ├── ingest/          # Data ingestion pipelines
│   ├── rag/             # Retrieval, embedding, storage logic
│   ├── analysis/        # Fundamental, technical, sentiment analyzers
│   ├── strategy/        # Trading strategy generation
│   ├── agents/          # Agent orchestration
│   └── utils/           # Shared utilities
├── tests/               # Unit + integration tests
└── docs/                # Research notes, architecture docs
```

## Daily Trading Workflow (Pi orchestrates)

There is ONE agent: `src/agents/verdict/` — a compressed pipeline
(technical → fundamental → news → **one 7B LLM call** → report) that
produces an **INVEST / DISTRESSED / WATCH** verdict per ticker with a
fundamentals + news + projection analysis. Pi (the coding assistant)
is the orchestrator and makes the final decisions. See the
`stock-screen` skill.

1. **Screen** — `python -m src.screening --screener drawdown_3m` writes the
candidate list to `screened_universe`.
2. **Verdict** — `python -m src.agents.verdict --tickers X Y Z` writes a
markdown report to `src/agents/verdict/reports/`.
3. **Trade** — for INVEST tickers only, validate strategies in the
   options sandbox (`src/sandbox/`) and promote via the sandbox
   promotion bridge: `python -m src.sandbox.promote --tickers X Y
   --strategy drift [--execute]` (dry-run/review-only by default;
   single-leg only until the account reaches option_level_3).
   Build new sandbox strategies per the `strategy-creator` skill.
   (The walk-forward engine `src/backtest/`, `src/validation/`, the
   legacy `etf_regime` planner and the classic turtle strategy were
   deleted 2026-12-25.) For the oscillator breakout system
   (turtle_rev: breakout sleeves, ADX regime gates) and its background
   watchdog, see the `osc-breakout` skill.
4. **Intraday** — explore with the CLIs: `python -m src.ingest quote`,
   `python -m src.finnhub_news.cli_news`, `python -m src.finnhub_news.cli_metrics`,
   `python -m src.ingest fundamentals` (10-Ks). The `osc-breakout`
   watchdog (`/turtle-watch start`) runs the 5m state machine in the
   background and escalates triggers here as FlagFiles.

Model: Server B `:8081` = Qwen2.5-7B (the single verdict call).
Servers: `scripts/start_servers.sh`.

## Night / Morning Check-in

Two check-ins per trading day (night before, morning of). **A news pull is
part of every check-in.** Finnhub is the news source — the Robinhood MCP
has no news feed:

```bash
python -m src.finnhub_news.cli_news <tickers> --days 1 --market
```

Plus Robinhood MCP context: `get_earnings_calendar` (7d, high market cap)
for report risk. For the ETF program, each check-in runs the sandbox
promotion CLI (`python -m src.sandbox.promote --tickers SPY,QQQ,SPYM
--strategy drift`, dry-run) and cross-checks proposals against live
chains — see the `etf-regime` skill. **All option pricing presented
to the human (credits, marks, IV, deltas, POP) must come from live
Robinhood chain quotes via MCP — never the CLI's synthetic BS numbers.**

## Development Workflow

1. **Add data** — Run ingestion scripts in `src/ingest/` to pull and chunk data into ChromaDB
2. **Query knowledge** — Use `src/rag/` retrieval to fetch relevant context for a given query
3. **Analyze** — Run analysis modules (`src/analysis/`) with retrieved context
4. **Strategy** — Agent synthesizes results and proposes trades via `src/strategy/`
5. **Review** — Human in the loop approves/rejects recommendations (no auto-trading yet)

## Agent Rules

### What I can do:
- Read and write source code under `src/`, `tests/`
- Install/update dependencies
- Run data ingestion scripts
- Query the knowledge base
- Propose trading strategies with reasoning

### What I should NOT do:
- Place orders without the RH in-app approval gate being on. The
  broker (`human_must_approve_trades=true`) is the sole approval gate:
  `place_*` under it returns an approval request, not a fill. The
  promotion Executor fails closed if `get_trade_approval_setting`
  reads false or the account is not `agentic_allowed`, and is
  dry-run (review-only) unless `--execute` is passed.
- Modify data in `data/` directly — use ingestion pipelines
- Hardcode API keys or credentials
- Commit `data/` directory (git-ignored)

### Best practices:
- Always explain reasoning before making recommendations
- Cite which data sources informed a suggestion
- Surface uncertainty and confidence levels
- Prefer local/offline components to minimize external dependencies
- Log decisions and rationale for auditability

## Coding Conventions

- Python 3.11+ typing with type hints
- Docstrings for all public functions/classes (Google style)
- Modular, testable functions — avoid monolithic scripts
- Use `pydantic` for data models and config
- Environment variables via `.env` (never hardcode secrets)

## Key Concepts

### RAG Retrieval
- Documents are chunked, embedded with sentence-transformers, stored in ChromaDB
- Queries retrieve top-K relevant chunks by cosine similarity
- SQLite stores full raw pages for reference/audit

### Analysis Layers
- **Fundamental** — P/E, revenue, margins, debt, earnings growth from SEC filings
- **Technical** — Moving averages, RSI, MACD, Bollinger Bands from price history
- **Sentiment** — News and social signals scored positive/negative/neutral
- **Temporal** — Historical patterns, volatility regimes, regime detection

### Strategy Output
- Recommended action (Buy / Sell / Hold / Watch)
- Time horizon (short / medium / long)
- Confidence score
- Risk assessment
- Rationale (citing retrieved data)
