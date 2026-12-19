# Daily Pre-Market LangGraph Workflow — Plan

**Status:** Planning stage
**Created:** 2025-01-19
**Model:** Qwen3.6-35B-A3B (Server A) + Qwen2.5-7B (Server B)
**Hardware:** M1 Max 64GB

---

## Architecture Plan: Daily Pre-Market LangGraph Workflow

### What Exists (Your Building Blocks)

| Module | What It Provides | Server |
|--------|-----------------|--------|
| `src/technical/calculations.py` | RSI, MACD, ADX, ATR, Bollinger, pivots, stats | **B** (7B) — pure Python, no LLM needed |
| `src/fundamentals/dataclass.py` | FinancialRaw, Profitability, Solvency, Efficiency, FCF quality | **B** (7B) — structured extraction from raw numbers |
| `src/fundamentals/valuation.py` | ValuationMultiples (P/E, EV/EBITDA, P/FCF), DCF scenarios | **B** (7B) — math, no LLM needed |
| `src/web_search/searcher.py` | DDG news/analysis/investor-comms search | **B** (7B) — classify & summarize results |
| `src/capitol/` | Politician trade data, buy momentum, asset stats | Python only — no LLM needed |
| `src/ingest/` | ChromaDB + SQLite persistence | Python only |

**Key insight: Most of your existing modules are pure computation.** The LLM's job is **reasoning and synthesis**, not calculation. Push everything you can into Python.

### The Workflow: 5 Nodes, 1 Router

```
START
  │
  ▼
┌──────────────────────────────────┐
│ NODE 1: PortfolioStateNode       │
│ Input: ticker list (from cron)   │
│ Output: positions, overnight P&L │
│ Server: B (7B) — simple struct   │
└──────┬───────────────────────────┘
       │
       ▼
┌──────────────────┐  ┌──────────────────┐
│ NODE 2a:         │  │ NODE 2b:         │
│ TechnicalNode    │  │ FundamentalNode  │
│ Parallel exec    │  │ Parallel exec    │
│ Server: B (7B)   │  │ Server: B (7B)   │
└──────┬───────────┘  └──────┬───────────┘
       │                     │
       ▼                     ▼
┌──────────────────────────────────┐
│ NODE 3: SentimentNode            │
│ DDG news search + Capitol Trades │
│ Server: B (7B) — classify output │
└──────┬───────────────────────────┘
       │
       ▼
┌──────────────────────────────────┐
│ NODE 4: SynthesisNode            │
│ Combine ALL signals → decisions  │
│ Server: A (35B-A3B) — reasoning  │
└──────┬───────────────────────────┘
       │
       ▼
┌──────────────────────────────────┐
│ NODE 5: OutputNode               │
│ Write markdown report + stdout   │
│ Server: Python only              │
└──────────────────────────────────┘
```

### State TypedDict Design

```
class DailyState(TypedDict, total=False):
    # ── Input ──
    date: str                          # YYYY-MM-DD
    tickers: list[str]                 # Portfolio + watchlist

    # ── Node 1: Portfolio ──
    positions: dict                    # ticker → {shares, avg_cost, current_price}
    overnight_pnl: dict                # ticker → {change_pct, $change}
    watchlist_flags: dict              # ticker → {reason}

    # ── Node 2a: Technical ──
    technical: dict                    # ticker → {rsi, macd_signal, bb_position, atr, pivot_levels}

    # ── Node 2b: Fundamental ──
    fundamentals: dict                 # ticker → {multiples, dcf_fair_value, valuation_gap}

    # ── Node 3: Sentiment ──
    news_sentiment: dict               # ticker → {score, summary, key_catalysts}
    capitol_flow: dict                 # ticker → {net_buyers, politician_momentum}

    # ── Node 4: Decisions ──
    recommendations: list[dict]        # [{ticker, action, confidence, rationale, target, stop_loss}]

    # ── Infrastructure (added by nodes) ──
    base_url_a: str                    # http://localhost:8080/v1
    model_name_a: str                  # full GGUF path for Server A
    base_url_b: str                    # http://localhost:8081/v1
    model_name_b: str                  # full GGUF path for Server B
```

### Tool Definitions

Each tool wraps existing Python modules. LangGraph's `ToolNode` calls them:

| Tool | Wraps | Returns |
|------|-------|---------|
| `get_portfolio` | SQLite positions table | dict of current positions |
| `get_technicals` | `src/technical/calculations.py` + yfinance | dict of indicator values |
| `get_fundamentals` | `src/fundamentals/valuation.py` + edgartools | dict of multiples + DCF |
| `search_news` | `src/web_search/searcher.py` | SearchResponse → compact summary |
| `get_capitol_flow` | `src/capitol/` | dict of politician trading activity |

**Critical design decision:** Tools should return **compact, human-readable summaries**, not raw data structures. The LLM shouldn't parse 200-line JSON dicts. Tools format → LLM reasons.

Example tool output (technical):
```python
# Instead of this (raw):
{"rsi": 72.3, "macd": {"value": -0.45, "signal": -0.32, "histogram": -0.13}, ...}

# Tools produce this (formatted):
"RSI: 72 (overbought), MACD: bearish cross (histogram -0.13), Price at upper Bollinger Band, ATR: 3.21 (elevated volatility)"
```

### Server Routing Strategy

The key question: **which server does each LLM call hit?**

| LLM Call | Server | Reason |
|----------|--------|--------|
| Portfolio summary (what moved?) | B (7B) | Simple, structured, short context |
| Technical interpretation | B (7B) | Deterministic rules in prompt, structured output |
| Fundamental health check | B (7B) | Good at ratios and structured scoring |
| News sentiment classification | B (7B) | Simple positive/negative/neutral |
| Capitol flow summary | B (7B) | Pattern matching, not deep reasoning |
| **Final synthesis & decisions** | **A (35B-A3B)** | **Complex multi-factor reasoning** |

This keeps 90% of tokens on the cheap/fast 7B model and reserves the 35B for the one call that actually needs it.

### Prompt Strategy Per Node

**Node 1 (PortfolioStateNode) — Server B:**
- System: "You are a portfolio analyst. Output a JSON with current positions and overnight changes."
- User: Compact data from Python (already computed)
- Output: `action, hold, watch` classification per ticker

**Node 2a (TechnicalNode) — Server B:**
- System: "You are a technical analyst. Score each ticker's technical setup as bullish/neutral/bearish based on these indicators."
- User: Formatted indicator summary from `src/technical/calculations.py`
- Output: `{ticker: {signal: "bullish", strength: 0.7, key_levels: [...]}}`

**Node 2b (FundamentalNode) — Server B:**
- System: "You are a fundamental analyst. Evaluate whether the stock is fundamentally sound and whether current valuation is attractive."
- User: Multiples + DCF gap from `src/fundamentals/valuation.py`
- Output: `{ticker: {fundamental_score: 0.8, valuation_assessment: "expensive", risk_level: "low"}}`

**Node 3 (SentimentNode) — Server B:**
- System: "Classify the sentiment for each ticker based on recent news. Output JSON."
- User: News headlines + body snippets from DDG search
- Output: `{ticker: {sentiment_score: -0.3, summary: "mixed", key_catalysts: [...]}}`

**Node 4 (SynthesisNode) — Server A:** ⬅️ THE EXPENSIVE CALL
- System: "You are a portfolio manager. Given ALL the analysis below, make final trading recommendations."
- User: Full summary of every node's output combined
- Output: Structured trade recommendations with rationale
- Temperature: 0.1, max tokens: 4096

**Node 5 (OutputNode) — Python:**
- Write markdown report to `src/agents/daily_prep/{date}.md`
- Print summary to stdout
- Optional: write to SQLite for historical tracking

### Implementation Structure

```
src/agents/
├── server_manager.py          # LlamaServerManager (per skill)
├── daily_prep/
│   ├── __init__.py            # exports DailyWorkflow
│   ├── state.py               # DailyState TypedDict
│   ├── nodes.py               # All 5 node functions
│   ├── tools.py               # Tool definitions wrapping existing modules
│   ├── prompts.py             # System prompts per node
│   ├── workflow.py            # StateGraph build + compile
│   └── cli.py                 # argparse entry point
├── server_manager.py          # (or shared at src/agents/server_manager.py)
```

### Error Handling Plan

1. **Empty LLM output (7B)** — Node retries once with simpler prompt. If still empty, use default scores (neutral).
2. **Tool failure (yfinance, DDG, etc.)** — Node logs warning, sets `None` for that ticker's data. Synthesis node works with partial data.
3. **Server unavailable** — `LlamaServerManager` context raises, workflow aborts with clear error.
4. **Synthesis node failure** — Fall back to rule-based scoring (Python-only) as last resort.

### Cron Integration

```bash
# crontab -e
55 12 * * 1-5 cd /Users/sully/Documents/projects/stocks && \
  poetry run python -m src.agents.daily_prep.cli --date today >> logs/daily.log 2>&1
```

The CLI:
1. Starts both servers via `LlamaServerManager` (or checks if already running)
2. Loads portfolio from SQLite
3. Invokes the StateGraph
4. Writes report
5. Prints summary + waits for human approval (optional `--approve` flag)

### What's Missing (To-Build)

| Component | Effort | Depends On |
|-----------|--------|------------|
| `LlamaServerManager` | Medium | Skill patterns |
| Portfolio DB schema | Low | Existing SQLite |
| Tool wrappers | Low-Medium | Existing modules |
| Node implementations | Medium | Server routing logic |
| Prompt engineering | Medium | Model behavior testing |
| `StateGraph` workflow | Medium | All above |
| CLI entry point | Low | Workflow |
| Human approval checkpoint | Medium | LangGraph interrupt |

### Testing Plan

1. **Unit test each tool** — verify existing Python modules still work
2. **Test each node in isolation** — pass mock data, verify LLM output structure
3. **Integration test the full pipeline** — one ticker end-to-end
4. **Stress test with 10+ tickers** — verify both servers handle concurrent requests
5. **Regression test** — run same day, verify deterministic output (temperature 0.1)
