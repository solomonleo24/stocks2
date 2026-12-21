---
name: run-agent
description: Start the local llama-servers and execute the trading agent workflows (screener, trade desk, daily prep, portfolio). Use this skill to produce the morning candidate list and trading brief, or to explore the market intraday.
---

# Run Agent Skill — Trading Workflows

## Model Servers

Two llama-server instances, started via `scripts/start_servers.sh`:

| Server | Port | Model | Used for |
|--------|------|-------|----------|
| A | 8080 | Qwen4-35B-A3B (Q4_K_M) | Deep reasoning (trade desk `reason` node) |
| B | 8081 | Qwen2.5-7B-Instruct (Q4_K_M) | Fast work: decline-cause classification, final verdict/brief, daily prep |

```bash
scripts/start_servers.sh          # starts both, waits until ready
curl -s http://127.0.0.1:8080/v1/models | python -m json.tool   # verify A
curl -s http://127.0.0.1:8081/v1/models | python -m json.tool   # verify B
```

## Morning Routine (produce the candidate list + brief)

### 1. Screen the universe → candidate list

```bash
python -m src.screening --screener drawdown_3m
# optional filters: --sector technology --marketcap gt10b --min-volume 2000000
python -m src.screening --list-screeners
```

Writes ranked candidates to the `screened_universe` SQLite table.

### 2. Run the trade desk on the screened batch

```bash
python -m src.agents.trade_desk                    # latest screened batch
python -m src.agents.trade_desk --tickers MCD ADBE  # explicit tickers
python -m src.agents.trade_desk --as-of 2026-07-10  # replay mode (no lookahead)
```

Chain: intake → strategy sensors → fundamentals (7B) → quant → reason (35B) → **verdict (7B)** → journal.

Produces TWO readout files in `src/agents/trade_desk/reports/`:

- `brief_<date>_<tickers>.md` — the trading brief: candidates, verdict table,
  and empty sections the main agent fills in during the day
  (market context, decisions & orders, intraday log).
- `analysts_<date>_<tickers>.md` — full output of every analyst agent
  (sensor snapshots, quant cases, fundamentals + decline cause + evidence,
  reasoning narratives + flags, verdicts). Attach alongside the brief as
  main-agent context for the trading day.

Also appends one row per ticker to `trade_decisions` in SQLite.

### 3. Optional: daily prep brief for portfolio holdings

```bash
python -m src.agents.daily_prep --tickers AAPL MSFT GOOGL
python -m src.agents.daily_prep --portfolio        # from SQLite portfolio table
```

Runs on Server B (7B). Report lands next to `src/agents/daily_prep/`.

## Intraday Exploration CLIs (main agent toolbox)

```bash
# Real-time quotes / recent prices (yfinance)
python -m src.ingest quote --tickers AAPL,MSFT

# Real-time news (finnhub) — company and/or market
python -m src.finnhub_news.cli_news AAPL NVDA --days 1
python -m src.finnhub_news.cli_news --market --max 20

# Real-time secondary data (finnhub): quote, P/E, market cap, beta, recs, earnings
python -m src.finnhub_news.cli_metrics AAPL --recommendations --earnings
python -m src.finnhub_news.cli_metrics AAPL --fields peBasic,marketCapitalization,beta

# 10-K fundamentals (SEC EDGAR) — extract + cache
python -m src.ingest fundamentals --tickers AAPL,MSFT
python -m src.ingest query --ticker AAPL

# Price history sync (yfinance → SQLite)
python -m src.ingest technical --tickers AAPL,MSFT

# Valuation / DCF
python -m src.fundamentals.cli_valuation --help
```

## Programmatic Usage

```python
from src.agents.trade_desk.workflow import build_workflow
from src.config import settings

# Trade desk (defaults: A=:8080 reason, B=:8081 verdict + decline-cause)
graph = build_workflow()
result = graph.invoke({...})  # see src/agents/trade_desk/cli.py for state keys

# Daily prep (Server B / 7B)
from src.agents.daily_prep.workflow import build_workflow as build_daily
```

## Troubleshooting

- **Preflight fails** — servers not up; run `scripts/start_servers.sh`.
- **Port conflict** — `lsof -i :8080` / `lsof -i :8081`; kill stale with
  `kill $(lsof -ti:8080)`.
- **NEVER kill a llama-server serving the coding agent session** — check
  which port it's on first; the trading workflows need 8080/8081.
- **Slow reason node** — 35B on long prompts takes ~1-2 min/ticker; 12
  tickers ≈ 15-25 min total. Run in background if needed.
- **Base rates unavailable** — EV is None until the setup library is mined
  (`trade_desk_agent_plan.md` units #7/#8); size conservatively.

## Rules

- Advisory only — no auto-trading (AGENTS.md).
- The main agent (not the workflow) makes final buy/sell decisions; the
  brief's "Decisions & orders" and "Intraday log" sections are theirs.
- Cite the analysts file when explaining a verdict.