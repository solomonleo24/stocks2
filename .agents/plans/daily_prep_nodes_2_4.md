# Daily Pre-Market Workflow — Nodes 2-4 Design

**Status:** Approved for sketching
**Created:** 2025-01-19
**Scope:** Nodes 2a (Technical), 2b (Fundamental), 3 (Sentiment), 4a (Synthesis), 4b (Verdict), 5 (Output)
**Servers:** B (7B) for all LLM calls. Python for all computation.

---

## Problem Statement

Build a pre-market analysis pipeline that ingests technical indicators, fundamental valuations, and news sentiment for a portfolio of tickers, then produces a concise narrative and trading verdict for each. Nodes 2a and 2b compute in parallel, Node 3 synthesizes sentiment after both complete, then Nodes 4a and 4b run in parallel (same input, different jobs), and Node 5 merges everything into a report.

---

## Unit Operations

| # | Block | Server | Input Type | Output Type |
|---|-------|--------|-----------|-------------|
| 2a | TechnicalNode | Python | `ticker: str` | `dict[ticker, TechnicalResult]` |
| 2b | FundamentalNode | Python | `ticker: str` | `dict[ticker, FundamentalResult]` |
| 3 | SentimentNode | B (7B) | `tickers`, `technical`, `fundamentals` | `dict[ticker, SentimentResult]` |
| 4a | SynthesisNode | B (7B) | `technical` (formatted string), `fundamentals` (formatted string), `news_sentiment` (formatted string) | `dict[ticker, SynthesisResult]` |
| 4b | VerdictNode | B (7B) | `technical` (raw dataclass), `fundamentals` (ValuationMultiples+Summary), `news_sentiment` (score) | `dict[ticker, VerdictResult]` |
| 5 | OutputNode | Python | `synthesis` dict, `verdict` dict, `tickers` | markdown report + stdout summary |

---

## Flowchart Block Diagram

```
┌───────────────────────────────────────────────────────────────────┐
│                      CLI ENTRY POINT                               │
│   `python -m src.agents.daily_prep.cli --tickers AAPL MSFT GOOGL` │
│   Starts both servers via LlamaServerManager                      │
└───────────────────────┬───────────────────────────────────────────┘
                        │
                        ▼
┌────────────────────────────────────────────────────────────────────┐
│                     LangGraph StateGraph                           │
│                                                                    │
│  START ──┬────────────────────────────────────────────┐            │
│          │                                            │            │
│          ▼                                            │            │
│  ┌────────────────────────┐   ┌──────────────────────┐│            │
│  │ NODE 2a:               │   │ NODE 2b:             ││            │
│  │ TechnicalNode          │   │ FundamentalNode      ││            │
│  │ Input: ticker: str     │   │ Input: ticker: str   ││            │
│  │ Server: Python only    │   │ Server: Python only  ││            │
│  │                        │   │                      ││            │
│  │ SQLite → TechnicalRaw  │   │ EDGAR → Fundamental  ││            │
│  │ → Technical dataclass  │   │ → ValuationMultiples ││            │
│  │ → format summary       │   │ → ValuationSummary   ││            │
│  │ → formatted string     │   │ → formatted string   ││            │
│  └─────────┬──────────────┘   └──────────┬───────────┘│            │
│            │                             │            │            │
│            │  ┌──────────────────────────┘            │            │
│            │  │ LangGraph auto-waits for BOTH 2a+2b   │            │
│            │  ▼                                      │            │
│  ┌──────────────────────────────────────────────┐    │            │
│  │ NODE 3: SentimentNode                        │    │            │
│  │ Input: tickers, technical (formatted),      │    │            │
│  │        fundamentals (formatted)              │    │            │
│  │ Server: B (7B)                              │    │            │
│  │                                              │    │            │
│  │ DDG search (3 modes × N tickers)             │    │            │
│  │ Capitol trades API                           │    │            │
│  │ + LLM sentiment classification               │    │            │
│  └───────────────────────┬──────────────────────┘    │            │
│                          │                            │            │
│                          ▼                            │            │
│                  ┌───────┴───────┐                    │            │
│                  │               │                    │            │
│             NODE 4a:        NODE 4b:                 │            │
│             SynthesisNode   VerdictNode               │            │
│             (Server B, 7B)  (Server B, 7B)            │            │
│             ─────────────   ─────────────              │            │
│             JOB:            JOB:                       │            │
│             Compile         Verdict from               │            │
│             narrative:      multiples + valuation      │            │
│             - recent moves  - action rec               │            │
│             - news          - risk factors             │            │
│             - sentiment     - target/stop              │            │
│             - key risks                          │                    │
│                  │               │                    │            │
│                  │   ┌───────────┘                    │            │
│                  │   │ LangGraph waits for BOTH 4a+4b │            │
│                  │   ▼                              │            │
│             ┌──────────────────┐                    │            │
│             │ NODE 5: Output   │                    │            │
│             │ (Python)         │                    │            │
│             │ Merge 4a+4b →    │                    │            │
│             │ markdown report  │                    │            │
│             └──────────────────┘                    │            │
│                                                      │            │
└──────────────────────────────────────────────────────┘            │
│                     Parallel Execution Summary                     │
│                                                                    │
│  Phase 1:  2a + 2b run in parallel (Python, ~5-15s per ticker)   │
│  Phase 2:  3 runs after both complete (LLM, ~10-30s per ticker)  │
│  Phase 3:  4a + 4b run in parallel (both 7B, same input, ~10-30s)│
│  Phase 4:  5 merges everything (Python, instant)                  │
│                                                                    │
│  Wall time ≈ max(2a, 2b) + 3 + max(4a, 4b) + 5                   │
│  ≈ 15-45s (depending on ticker count and DDG latency)             │
└────────────────────────────────────────────────────────────────────┘
```

---

## State TypedDict

```python
class DailyState(TypedDict, total=False):
    # ── Input ──
    date: str                          # YYYY-MM-DD
    tickers: list[str]                 # Portfolio + watchlist

    # ── Node 2a: Technical ──
    technical: dict                    # ticker → TechnicalResult

    # ── Node 2b: Fundamental ──
    fundamentals: dict                 # ticker → FundamentalResult

    # ── Node 3: Sentiment ──
    news_sentiment: dict               # ticker → SentimentResult

    # ── Node 4a: Synthesis (narrative) ──
    synthesis: dict                    # ticker → SynthesisResult

    # ── Node 4b: Verdict (decision) ──
    verdict: dict                      # ticker → VerdictResult

    # ── Infrastructure ──
    base_url_b: str                    # Server B URL (http://localhost:8081/v1)
    model_name_b: str                  # Server B model (full GGUF path)
```

---

## Result Dataclasses

### Node 2a Output

```python
@dataclass
class TechnicalResult:
    signal: str          # "bullish", "neutral", "bearish"
    strength: float      # 0.0-1.0
    key_levels: list[str]
    raw_summary: str     # Formatted string for downstream nodes
```

### Node 2b Output

```python
@dataclass
class FundamentalResult:
    score: float             # 0.0-1.0 composite health
    valuation_assessment: str  # "expensive", "fair", "cheap"
    valuation_gap_pct: float   # DCF fair value vs current price
    risk_level: str          # "low", "medium", "high"
    raw_summary: str         # Formatted string for downstream nodes
```

### Node 3 Output

```python
@dataclass
class SentimentResult:
    sentiment_score: float       # -1.0 to +1.0
    summary: str                 # 1-line summary
    key_catalysts: list[str]     # 2-3 catalysts
    capitol_net_buys: int        # Net politician buy activity
    raw_summary: str             # Formatted string for downstream nodes
```

### Node 4a Output

```python
@dataclass
class SynthesisResult:
    ticker: str
    narrative: str            # 3-4 sentence summary
    recent_moves: str         # Price action + volume notes
    news_highlights: list[str]  # 2-3 bullet points
    sentiment_label: str      # "bullish", "neutral", "bearish"
    key_risks: list[str]      # 2-3 risks to watch
```

### Node 4b Output

```python
@dataclass
class VerdictResult:
    ticker: str
    action: str              # "BUY", "SELL", "HOLD", "WATCH"
    confidence: float        # 0.0-1.0
    target_price: Optional[float]
    stop_loss: Optional[float]
    risk_factors: list[str]  # 2-3 specific risk factors
    rationale: str           # 1-2 sentences
```

---

## File Structure

```
src/agents/daily_prep/
├── __init__.py            # exports DailyWorkflow
├── state.py               # DailyState TypedDict + all result dataclasses
├── nodes.py               # All 6 node functions
├── tools.py               # Python-only formatting functions:
│                          #   format_technical_summary, format_fundamental_summary,
│                          #   format_sentiment_input, build_synthesis_prompt
├── prompts.py             # System prompts per node (4a, 4b, 3)
├── workflow.py            # StateGraph build + compile
└── cli.py                 # argparse entry point
```

---

## Prompt Strategy

### Node 3 (SentimentNode) — Server B
**System:** "Classify news sentiment for each ticker. Consider technical context (is it overbought?) and fundamental context (is it undervalued?). Output JSON with sentiment_score, summary, and key_catalysts."
**User:** Headlines + body snippets + technical signal + fundamental score
**Output:** `{sentiment_score, summary, key_catalysts}`

### Node 4a (SynthesisNode) — Server B
**System:** "You are a market analyst compiling a daily briefing. For each ticker, produce a concise 3-4 sentence summary covering price action, technical setup, valuation, sentiment, and key risks."
**User:** Formatted technical string + fundamental string + sentiment string per ticker
**Output:** `{narrative, recent_moves, news_highlights, sentiment_label, key_risks}`

### Node 4b (VerdictNode) — Server B
**System:** "You are a quantitative trading assistant. Given the hard numbers, make a clear trading recommendation. BUY if undervalued + positive setup. SELL if overvalued + deteriorating. HOLD if fair/conflicting. WATCH if unclear. Be decisive."
**User:** Raw numbers: P/E, EV/EBITDA, P/FCF, DCF fair value, gap %, signal, strength, sentiment score, RSI, MACD
**Output:** `{action, confidence, target_price, stop_loss, risk_factors, rationale}`

---

## Token Budget

| Node | Server | Input/ticker | Output/ticker | N=5 | N=10 |
|------|--------|-------------|--------------|-----|------|
| 2a | Python | — | — | 0 | 0 |
| 2b | Python | — | — | 0 | 0 |
| 3 | B (7B) | ~300 | ~80 | 1500/400 | 3000/800 |
| 4a | B (7B) | ~400 | ~200 | 2000/1000 | 4000/2000 |
| 4b | B (7B) | ~400 | ~150 | 2000/750 | 4000/1500 |
| 5 | Python | — | — | 0 | 0 |

Nodes 4a and 4b run in parallel, so wall time = max(4a, 4b). Both prompts share ~400 tokens of common context, enabling potential KV cache reuse on Server B.

---

## Formatting Strategy (Python, not LLM)

Compact summaries keep Node 4a/4b prompts small:

```python
# Technical: ~60 chars
f"RSI {rsi:.0f} ({label}) | MACD {signal} | BB {bb_pct:.0%} | ATR {atr:.2f}"

# Fundamental: ~80 chars
f"P/E {pe:.1f} ({assessment}) | DCF gap {gap:+.1f}% | ROE {roe:.0f}% | D/E {de:.2f}"

# Sentiment: ~60 chars
f"Sentiment {label} ({score:+.1f}) | {catalysts_str}"
```

Each ticker = ~200 tokens in Node 4a/4b prompts. 10 tickers = ~2000 token input.

---

## Error Handling

| Failure | Handling |
|---------|----------|
| 2a SQLite fails | Default: `signal="neutral", strength=0.5` |
| 2b EDGAR fails | Use cache if available, else `score=0.5, assessment="unknown"` |
| 3 DDG fails | `sentiment_score=0.0, summary="no news data"` |
| 3 capitol API fails | `capitol_net_buys=0` |
| 4a LLM empty | Default: `narrative="No data available"`, `sentiment_label="neutral"` |
| 4b LLM empty | Default: `action="WATCH"`, `confidence=0.3` |
| Server unavailable | `LlamaServerManager` context manager raises, clean abort |

---

## CLI Usage

```bash
python -m src.agents.daily_prep.cli --tickers AAPL MSFT GOOGL
python -m src.agents.daily_prep.cli --tickers AAPL --debug
python -m src.agents.daily_prep.cli --portfolio                # load from SQLite
```

CLI flow:
1. Parse args
2. Start servers via `LlamaServerManager`
3. Build + compile workflow
4. Invoke with ticker list
5. Print summary to stdout
6. Save markdown report to `src/agents/daily_prep/{date}.md`
