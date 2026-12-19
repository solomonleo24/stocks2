# Two-Flow Stock Research Agent

## Overview

Build two independent LangGraph agents that research a stock from different angles:

1. **Research Agent** — Why is the stock moving *right now*? (news, sentiment, catalysts)
2. **Fundamentals Agent** — Is the movement justified by fundamentals? (10-K data, price action, short interest)

Both leverage existing code in `src/`. No pipeline chaining yet — each runs independently on the same input (ticker symbol).

---

## Flow 1: Research Agent

### Purpose
Recent news and market sentiment analysis. Identifies catalysts driving current price action.

### Graph Structure

```
[START] ──▶ [search_news] ────┐
                 │              │
[START] ──▶ [search_analysis] ─┤──▶ [compile_news_summary] ──▶ [END]
                 │              │
[START] ──▶ [search_investor] ─┘
```

Three search nodes run in parallel, then converge on a single LLM compilation node.

### State Schema

```python
class ResearchState(TypedDict):
    company: str
    news_results: str
    analysis_results: str
    investor_results: str
    news_summary: str
```

### Nodes

| # | Node | Type | Input | Output | Data Source |
|---|------|------|-------|--------|-------------|
| 1 | `search_news` | tool call | `company` | `news_results` | `tool_web_search(company, mode="headlines")` |
| 2 | `search_analysis` | tool call | `company` | `analysis_results` | `tool_web_search(company, mode="analysis")` |
| 3 | `search_investor` | tool call | `company` | `investor_results` | `tool_web_search(company, mode="investor_comms")` |
| 4 | `compile_news_summary` | LLM call | all 3 search results | `news_summary: str` | local llama-cpp (`ChatOpenAI` compatible) |

### Implementation Details

- **File:** `src/agents/research_agent.py`
- **LLM:** `ChatOpenAI(model=settings.llama_cpp.model, base_url=settings.llama_cpp.base_url)`
- **Search:** Reuses `src.web_search.tool_web_search` with existing `SearchMode` enum
- **Prompts:** Defined in `src.agents.prompts`
- **Parallel execution:** Uses `add_edge(START, node)` for all three search nodes
- **Output:** ~300 word summary with recent catalysts, sentiment, key headlines
- **Entry point:** `START` → three parallel nodes → `compile_news_summary` → `END`

### Prompt Design

System prompt: "You are a financial research assistant. Produce a concise executive summary for an investor. Be factual, cite sources, flag contradictions. Under 300 words. Do NOT give investment advice."

User prompt: Assembles parsed headlines (title, source, date, snippet, URL) from all three search modes.

---

## Flow 2: Fundamentals Agent

### Purpose
Evaluate whether the stock's fundamentals support its current price action. Defines bull/bear/base cases as short bullet lists.

### Graph Structure

```
[START] ──▶ [fetch_10k] ──────┐
                 │              │
[START] ──▶ [fetch_market] ─────┤──▶ [compile_fundamentals] ──▶ [END]
                 │              │
[START] ──▶ [fetch_investor] ───┘
```

Three data-gathering nodes run in parallel, then converge on an LLM that synthesizes bull/bear/base cases.

### State Schema

```python
class FundamentalsState(TypedDict):
    company: str
    ticker: str                       # normalized uppercase
    investor_url: str | None          # from registry
    guidance: str | None              # from registry
    fundamentals_data: str            # 10-K parsed data
    market_data: str                  # yfinance price/volatility/short
    investor_data: str                # recent investor comms
    bull_case: str                    # bullet list
    bear_case: str                    # bullet list
    base_case: str                    # bullet list
```

### Nodes

| # | Node | Type | Input | Output | Data Source |
|---|------|------|-------|--------|-------------|
| 1 | `fetch_10k` | tool call | `company`, `ticker` | `fundamentals_data` | `edgartools` (10-K) |
| 2 | `fetch_market` | tool call | `company`, `ticker` | `market_data` | `yfinance` |
| 3 | `fetch_investor` | tool call | `company` | `investor_data` | `tool_web_search(mode="investor_comms")` |
| 4 | `compile_fundamentals` | LLM call | all 4 fields | bull/bear/base | local llama-cpp |

### Node Details

#### `fetch_10k(company, ticker)`
- Uses `edgartools` to download and parse the latest 10-K filing
- Extracts: revenue (last 3 years), gross/operating margins, EPS, total debt, cash & equivalents, free cash flow
- Parses MD&A section for management commentary
- Stores as structured text in `fundamentals_data`
- Falls back gracefully if EDGAR is unreachable

#### `fetch_market(company, ticker)`
- Uses `yfinance` to pull:
  - Current price and 52-week range
  - 30-day and 90-day volatility (annualized std dev of daily returns)
  - Average daily volume (30-day)
  - Short interest ratio (days to cover)
  - Short percent of float (if available)
- Stores as structured text in `market_data`

#### `fetch_investor(company)`
- Reuses `tool_web_search(company, mode="investor_comms")`
- Returns recent presentations, earnings materials, investor day decks
- Stores in `investor_data`

#### `compile_fundamentals`
- Receives: fundamentals data, market data, investor data, company context (investor URL + guidance from registry)
- Outputs three bullet lists:
  - **Bull case:** strongest positive fundamentals and catalysts
  - **Bear case:** strongest negative fundamentals and risks
  - **Base case:** most likely scenario given the evidence
- Each list: 4-6 bullets, concise, no fluff
- Includes a verdict: is the recent price action justified or overblown?

### Prompt Design

System prompt: "You are a fundamental analysis assistant. Given financial data, market metrics, and investor communications for a company, produce concise bull/bear/base cases. Each case should be 4-6 bullet points. Be factual and data-driven. Cite specific numbers."

User prompt: Assembles:
- 10-K fundamentals (revenue trend, margins, debt, cash flow)
- Market data (price, volatility, short interest)
- Recent investor comms highlights
- Company guidance context (from registry)

### Implementation Details

- **File:** `src/agents/fundamentals_agent.py`
- **EDGAR:** Reuses `settings.edgar.user_email` for EDGAR API identification
- **Registry:** Reuses `src.web_search.registry.get_ticker()` for investor URL and guidance
- **LLM:** Same local llama-cpp endpoint as research agent
- **Output:** `bull_case`, `bear_case`, `base_case` — each a bullet list of 4-6 items
- **Entry point:** `START` → three parallel nodes → `compile_fundamentals` → `END`

---

## Shared Components

### `src/agents/prompts.py`
Contains all prompt templates for both agents. Already created.

### `src/config.py`
Already has `settings.llama_cpp` configured for the local llama-cpp OpenAI-compatible endpoint.

### `src/web_search/`
Already provides:
- `SearchMode` enum (HEADLINES, ANALYSIS, INVESTOR_COMMS)
- `tool_web_search(query, mode, max_results)` — DuckDuckGo search
- `tool_fetch_url(url, max_content_chars)` — HTML/PDF fetching (not used in v1)
- `search(query, mode)` — direct function (bypasses MCP)

### `src/web_search/registry.json`
Already contains 12 tickers with investor URLs and guidance notes. Both agents can look up company context here.

---

## Dependencies

Already installed:
- `langgraph` (v1.3.3)
- `langchain` (v1.7.0)
- `langchain-openai` (v1.8.10)
- `tiktoken`
- `edgartools` (v5.58+)
- `yfinance` (v0.2.31+)

Added to `pyproject.toml`:
- `langchain>=1.0.0`
- `langchain-community>=0.4.0`
- `langchain-openai>=1.0.0`
- `langgraph>=1.0.0`

---

## Key Design Decisions

1. **Separate state schemas** — `ResearchState` and `FundamentalsState` are independent. No shared state.
2. **Parallel search/data nodes** — All three branches start from `START`, run concurrently, merge at the compile node.
3. **No URL fetching** — Research agent works with headlines/snippets only. Keeps prompts small (~5-10K chars total).
4. **Headline parser** — `_format_headlines()` extracts title, source, date, snippet from raw DDG output for clean LLM input.
5. **Concise outputs** — Bull/bear/base are bullet lists (4-6 items each), not prose essays. "Less is more."
6. **Graceful degradation** — If EDGAR/yfinance/web search fail, the agent logs a warning and continues with partial data. The LLM still runs.
7. **No pipeline yet** — Agents are independent. Chaining them comes later.

---

## File Structure

```
src/agents/
├── __init__.py          # Package init (already created)
├── prompts.py           # Shared prompts (already created)
├── research_agent.py    # Flow 1 — news/research agent
└── fundamentals_agent.py # Flow 2 — fundamentals agent

tests/
├── test_research_agent.py     # Unit + integration tests
└── test_fundamentals_agent.py # Unit + integration tests
```

---

## Testing Strategy

### Unit Tests (each agent)
- Test headline parsing (`_format_headlines`)
- Test state construction
- Test that graph builds and compiles without error
- Mock LLM and web search for deterministic tests

### Integration Tests (each agent)
- Run full graph against a real ticker (e.g., "AAPL")
- Validate output structure (keys exist, non-empty)
- Validate output quality (summary has > 100 chars, bull/bear each have > 3 bullets)
- Marked with `-k integration` so unit tests run fast

---

## LLM Endpoint

Local llama-cpp server running on `http://localhost:8080/v1` serving `Qwen3.6-35B-A3B`.

Configured via `settings.llama_cpp`:
- `base_url`: `http://localhost:8080/v1`
- `model`: `qwen3.6-35b-a3b`
- `api_key`: `no-key-required`

Both agents use `ChatOpenAI` with these settings.
