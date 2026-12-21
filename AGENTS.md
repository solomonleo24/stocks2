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

## Daily Trading Workflow (main agent drives)

The agent workflows in `src/agents/` are **jr analysts** — the main agent
(the coding assistant) is the driver and makes the final buy/sell/hold
decisions. Morning routine:

1. **Screen** — `python -m src.screening --screener drawdown_3m` writes the
candidate list to `screened_universe`.
2. **Trade desk** — `python -m src.agents.trade_desk` consumes the batch and
writes TWO files to `src/agents/trade_desk/reports/`:
   - `brief_<date>_<tickers>.md` — the trading brief; the main agent updates
     its "Market context", "Decisions & orders", and "Intraday log"
     sections throughout the day.
   - `analysts_<date>_<tickers>.md` — full output of every analyst agent;
     attached alongside the brief as context at the start of the day.
3. **Intraday** — explore with the CLIs: `python -m src.ingest quote`,
   `python -m src.finnhub_news.cli_news`, `python -m src.finnhub_news.cli_metrics`,
   `python -m src.ingest fundamentals` (10-Ks). See the `run-agent` skill.

Model split: Server A `:8080` = Qwen4-35B (deep reasoning), Server B
`:8081` = Qwen2.5-7B (decline-cause classification, **final verdict/brief**,
daily prep). Servers: `scripts/start_servers.sh`.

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
- Execute real trades or connect to broker APIs (no auto-trading yet)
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
