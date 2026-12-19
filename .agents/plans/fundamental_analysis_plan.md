# Fundamental Analysis Agent — Plan

## Problem Statement

Build a LangGraph workflow for running fundamental analysis on a target stock. The agent pulls the target's 10-K, calculates derived metrics and valuation multiples, runs DCF + FCF multiple valuation across bear/base/bull scenarios, compares its multiples against sector+industry peers (10-K data only, no peer valuation), incorporates recent news sentiment, and synthesizes everything into a structured trading recommendation.

## Unit Operations

| # | Block Name | Input Type | Output Type | Description |
|---|-----------|-----------|------------|-------------|
| 1 | `fetch_stock_price` | `str` ticker | `float` price, `float` beta, `str` sector, `str` industry | yfinance lookup for current price, beta, sector, industry |
| 2 | `identify_peers` | ticker, sector, industry | `list[str]` peer tickers | yfinance sector+industry search → tickers filtered by market cap proximity |
| 3 | `extract_target_fundamentals` | ticker, price | `Fundamental`, `ValuationMultiples` | 10-K extraction via `FundamentalExtractor.from_company()` (raw + derived + `StrategySummary` NLP bullets) + market multiples |
| 4 | `extract_peer_fundamentals` | peer tickers list | `dict[ticker, Fundamental]` | `FundamentalExtractor.from_company()` for each peer (raw + derived only; no NLP, no valuation) |
| 5 | `run_research_agent` | ticker | `str` news_summary | Reuses existing `run_research_agent` (`ResearchState` graph) for recent news + market sentiment |
| 6 | `compare_peer_multiples` | target `ValuationMultiples`, peer `Fundamental`s dict | `PeerComparison` (structured dataclass) | Local model (port 8080) LLM computes peer medians, target ranks, premium/discount, 2–3 sentence conclusion |
| 7 | `run_valuation` | target `Fundamental` | `ValuationSummary` | DCF + FCF multiple across bear/base/bull scenarios via `ValuationSummary.from_fundamental()` |
| 8 | `synthesize_recommendation` | all accumulated results | `FundamentalAnalysisResult` (structured dataclass) | Local model (port 8080) synthesizes everything into structured recommendation with reasoning sections |

## Flowchart Block Diagram

```
                           ┌──────────────────────┐
                           │  Input: ticker       │
                           └──────────┬───────────┘
                                      │
                          ┌───────────▼───────────┐
                          │ fetch_stock_price     │
                          │ (yfinance)            │
                          │ price, beta, sector,  │
                          │ industry              │
                          └───────────┬───────────┘
                                      │ ticker, price,
                                      │ sector, industry
                          ┌───────────▼───────────┐
                          │ identify_peers        │
                          │ (yfinance sector+     │
                          │  industry → peers by  │
                          │  market cap proximity)│
                          │                       │
                          │ Proceeds with any     │
                          │ peer count ≥ 1        │
                          └───────────┬───────────┘
                                      │ ticker, peer_list
                     ┌────────────────┼──────────────────┐
                     │                │                  │
         ┌───────────▼──────────┐    │    ┌─────────────▼──────────┐
         │ extract_target_fund  │    │    │ extract_peer_fund()    │
         │ (LangGraph parallel) │    │    │ (LangGraph parallel)   │
         │                      │    │    │                        │
         │ FundamentalExtractor │    │    │ FundamentalExtractor   │
         │ → Fundamental        │    │    │ → Fundamental (each)   │
         │   (raw+derived+      │    │    │ (no NLP, no valuation) │
         │    StrategySummary)  │    │    │                        │
         │ + ValuationMultiples │    │    │                        │
         └───────────┬──────────┘    │    └───────────┬────────────┘
                     │                │                │
                     │ TargetFund +   │    PeerDict    │
                     │ TargetMult     │                │
         ┌───────────▼──────────┐    │    ┌───────────▼───────────┐
         │ run_research_agent   │    │    │ compare_peer_multiples│
         │ REUSES ResearchState │    │    │ (LLM, port 8080)      │
         │ graph for news       │    │    │ PeerComparison        │
         │                      │    │    │ (structured)          │
         └───────────┬──────────┘    │    └───────────┬───────────┘
                     │ NewsSummary    │                │
                     └───────┬────────┘                │
                             │                         │
                     ┌───────▼─────────────────────────▼───────┐
                     │  run_valuation                           │
                     │  (pure calc, no LLM)                     │
                     │  ValuationSummary                        │
                     │  (bear/base/bull DCF+FCF)               │
                     └───────────┬─────────────────────────────┘
                                 │
                    ┌─────────────▼───────────────────────────────┐
                    │  synthesize_recommendation                   │
                    │  (LLM, port 8080)                            │
                    │                                               │
                    │  Inputs:                                      │
                    │    - Fundamental (raw+derived+StrategySummary │
                    │      bullet summaries from 10-K NLP)          │
                    │    - ValuationMultiples                       │
                    │    - ValuationSummary (bear/base/bull)        │
                    │    - PeerComparison (structured)              │
                    │    - NewsSummary                              │
                    │                                               │
                    │  Output: FundamentalAnalysisResult (structured)│
                    └───────────────────────┬─────────────────────┘
                                             │
                                    ┌────────▼─────────┐
                                    │  Output:         │
                                    │  FundamentalAnalysisResult {
                                    │    ticker, company
                                    │    action: "Buy"|"Sell"|"Hold"|"Watch"
                                    │    confidence: 0.0–1.0
                                    │    target_fair_value: float
                                    │    upside_pct: float
                                    │    valuation_summary: {
                                    │      bear: {fair_value, upside}
                                    │      base: {fair_value, upside}
                                    │      bull: {fair_value, upside}
                                    │    }
                                    │    peer_comparison: PeerComparison
                                    │    key_metrics: {
                                    │      revenue, net_margin, fcf_margin,
                                    │      roic, debt_to_equity, pe_ratio, pfcf,
                                    │      ev_ebitda
                                    │    }
                                    │    reasoning: {
                                    │      bull_case: str
                                    │      bear_case: str
                                    │      catalysts: str
                                    │      risks: str
                                    │      valuation_summary: str
                                    │      peer_position: str
                                    │      news_sentiment: str
                                    │    }
                                    │  }
                                    └──────────────────┘
```

## Data Models

### PeerComparison

```python
@dataclass
class PeerComparison:
    peer_count: int
    metric_medians: dict[str, float]      # P/E, EV/EBITDA, P/FCF, EV/Revenue, FCF Yield
    target_values: dict[str, float]       # same metrics for target
    target_ranks: dict[str, int]          # rank within peers (1=lowest/cheapest)
    target_vs_median: dict[str, float]    # premium/discount % vs peer median
    conclusion: str                        # 2–3 sentence narrative
```

### FundamentalAnalysisResult

```python
@dataclass
class FundamentalAnalysisResult:
    ticker: str
    company_name: str
    action: str                             # "Buy" | "Sell" | "Hold" | "Watch"
    confidence: float                       # 0.0 – 1.0
    target_fair_value: float
    upside_pct: float
    valuation_summary: dict                 # bear/base/bull fair values + upside
    peer_comparison: PeerComparison
    key_metrics: dict                       # curated revenue, margins, FCF, debt
    reasoning: dict[str, str]               # 7 reasoning sections
```

## Implementation Notes

- **LLM endpoint**: Port 8080 (main model) for `compare_peer_multiples` and `synthesize_recommendation` nodes. Uses `ChatOpenAI` with `base_url="http://localhost:8080/v1"`.
- **Peer discovery**: `yf.Ticker(ticker).info` → sector + industry. Search other tickers in same sector+industry via yfinance or web search. Filter by market cap within ±50% of target. Proceed with whatever peers found (≥ 1).
- **10-K NLP reuse**: `FundamentalExtractor.from_company()` already produces `StrategySummary` with bullet summaries (business, risks, MDA) via `StrategyExtractor`. This feeds directly into the synthesizer — no separate 10-K summary LLM call.
- **No peer valuation**: Peers only contribute raw fundamentals for multiples comparison. DCF/FCF runs only on the target stock.
- **Output**: Saved to `src/agents/ticker_news/<TICKER>_fundamental_analysis.md` as formatted markdown, with structured JSON alongside.

## Pseudocode

### File layout
```
src/fundamentals/
├── analysis_state.py        # FundamentalAnalysisState TypedDict, PeerComparison, FundamentalAnalysisResult
├── analysis_nodes.py        # All 8 node functions
├── analysis_graph.py        # StateGraph construction + run_fundamental_analysis() + save_analysis_report()
└── analysis_cli.py          # CLI entry point (argparse)
```

### Node pseudocode

**fetch_stock_price** (`analysis_nodes.py`)
```python
def fetch_stock_price(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    stock = yf.Ticker(state["ticker"])
    info = stock.info
    return {
        "stock_price": float(info.get("currentPrice") or info.get("regularMarketPrice")),
        "beta": float(info.get("beta", 1.0)),
        "sector": str(info.get("sector", "")),
        "industry": str(info.get("industry", "")),
    }
```

**identify_peers** — multi-query retry (3 attempts max)
```python
def identify_peers(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    price = state["stock_price"]
    target_stock = yf.Ticker(state["ticker"])
    target_shares = target_stock.info.get("sharesOutstanding", 0)
    target_cap = price * target_shares
    lower, upper = target_cap * 0.5, target_cap * 1.5

    # Query variations: narrow → broad
    queries = [
        f"{sector} {industry} companies stock tickers",
        f"top {industry} companies in {sector} sector",
        f"largest {sector} companies by market cap",
    ]

    peer_list, seen = [], set()
    for query in queries:
        results = tool_web_search(query, mode=SearchMode.ANALYSIS.value, max_results=20)
        candidates = re.findall(r'\b[A-Z]{1,5}\b', results)
        for cand in candidates:
            if cand in seen or cand == ticker.upper():
                continue
            c_info = yf.Ticker(cand).info
            c_cap = c_info.get("marketCap", 0) or 0
            if not (lower <= c_cap <= upper): continue
            if not c_info.get("longName"): continue
            if attempt_idx < 2 and c_info.get("industry") != industry: continue
            seen.add(cand)
            peer_list.append(cand)
            if len(peer_list) >= 3: break
    return {"target_market_cap": target_cap, "peer_list": peer_list[:10]}
```

**extract_target_fundamentals**
```python
def extract_target_fundamentals(state): -> FundamentalAnalysisState:
    fundamental = FundamentalExtractor.from_company(state["ticker"])
    multiples = ValuationMultiples.from_fundamental(fundamental, state["stock_price"])
    return {"target_fundamental": fundamental, "target_multiples": multiples}
```

**extract_peer_fundamentals**
```python
def extract_peer_fundamentals(state): -> FundamentalAnalysisState:
    peer_fund = {}
    for pticker in state.get("peer_list", []):
        try:
            peer_fund[pticker] = FundamentalExtractor.from_company(pticker)
        except Exception as e:
            logger.warning("Peer %s failed: %s", pticker, e)
    return {"peer_fundamentals": peer_fund}
```

**run_research_agent_node** — reuses existing `run_research_agent` graph
```python
def run_research_agent_node(state): -> FundamentalAnalysisState:
    result = run_research_agent(state["ticker"], base_url=state["llm_base_url"])
    return {"news_summary": result.get("news_summary", "")}
```

**compare_peer_multiples** — compute medians/ranks in Python, LLM writes conclusion
```python
def compare_peer_multiples(state): -> FundamentalAnalysisState:
    target_mult = state["target_multiples"]
    peer_fund = state.get("peer_fundamentals", {})
    if not peer_fund or not target_mult:
        return {"peer_comparison": PeerComparison(peer_count=0, ...)}

    metrics = ["pe_ratio", "ev_ebitda", "pfcf", "ev_revenue", "fcf_yield"]
    # Build peer valuation multiples dict + add target
    all_values = {m: [("TARGET", getattr(target_mult, m)) for m in metrics]}
    for pticker, pf in peer_fund.items():
        pm = ValuationMultiples.from_fundamental(pf, state["stock_price"])
        for m in metrics:
            v = getattr(pm, m, None)
            if v and v > 0: all_values[m].append((pticker, v))

    # Compute medians, ranks, premium/discount in Python
    medians, ranks, vs_median = {}, {}, {}
    for metric, entries in all_values.items():
        vals = [v for _, v in entries]
        medians[metric] = np.median(vals)
        sorted_entries = sorted(entries, key=lambda x: x[1])
        for rank, (ticker, _) in enumerate(sorted_entries, 1):
            if ticker == "TARGET": ranks[metric] = rank
        target_val = next((v for t, v in entries if t == "TARGET"), None)
        vs_median[metric] = round((target_val - medians[metric]) / medians[metric] * 100, 1)

    # LLM writes only the 2-3 sentence conclusion
    llm = ChatOpenAI(base_url=state["llm_base_url"], model=state["model_name"], temperature=0.2)
    response = llm.invoke([HumanMessage(content=f"Compare target {target_mult.ticker} vs peers. Medians: {medians}. Ranks: {ranks}. Conclusion:")])
    return {"peer_comparison": PeerComparison(peer_count=len(peer_fund), metric_medians=medians, target_ranks=ranks, target_vs_median=vs_median, conclusion=response.content)}
```

**run_valuation** — pure calculation, no LLM
```python
def run_valuation(state): -> FundamentalAnalysisState:
    fund = state["target_fundamental"]
    if not fund: return {"valuation_summary": None}
    return {"valuation_summary": ValuationSummary.from_fundamental(fund, state["stock_price"], horizons=[5, 10])}
```

**synthesize_recommendation** — LLM with focused context (~20K chars)
```python
def synthesize_recommendation(state): -> FundamentalAnalysisState:
    fund = state["target_fundamental"]
    mults = state["target_multiples"]
    val = state["valuation_summary"]
    peer = state["peer_comparison"]
    news = state.get("news_summary", "")

    # Extract base/bull/bear fair values
    base_fv = bull_fv = bear_fv = wacc = None
    if val:
        for name, horizons in val.scenarios.items():
            if 5 not in horizons: continue
            dcf = horizons[5].get("dcf")
            if dcf:
                if name == "base": base_fv = dcf.fair_value_per_share; wacc = dcf.wacc * 100
                elif name == "bull": bull_fv = dcf.fair_value_per_share
                elif name == "bear": bear_fv = dcf.fair_value_per_share

    # 10-K NLP bullets — focused on risks, outlook, competition
    strat = fund.strategy
    risk_bullets = strat.risk_factors_summary if strat else ""
    key_risks = strat.key_risks if strat else ""
    outlook = strat.mda_summary if strat else ""
    capex = strat.capex_outlook if strat else ""
    competition = strat.competitive_position if strat else ""

    # Build prompt: overview + risks + outlook + competition + valuation highlights + peer comparison + news
    prompt = f"""You are a senior equity research analyst...
    === COMPANY === Revenue: ${raw.revenue/1e9:.2f}B, Net Margin: {fund.profitability.net_margin:.1%}, ROIC: {fund.profitability.roic:.1%}
    === RISKS === {risk_bullets[:3000]} Key: {key_risks[:3000]}
    === OUTLOOK === {outlook[:3000]} Capex: {capex[:3000]}
    === COMPETITION === {competition[:3000]}
    === VALUATION === Base: ${base_fv:,.2f} ({(base_fv-price)/price:+.1f}%). Bear: ${bear_fv:,.2f} Bull: ${bull_fv:,.2f}. WACC: {wacc}
    === PEERS === {peer.peer_count} peers. Medians: {peer.metric_medians}. Ranks: {peer.target_ranks}. Premium/discount: {peer.target_vs_median}. {peer.conclusion}
    === NEWS === {news[:3000]}
    Return JSON: action, confidence (0-1), target_fair_value, upside_pct, reasoning: {{bull_case, bear_case, catalysts, risks, valuation_summary, peer_position, news_sentiment}}
    """

    llm = ChatOpenAI(base_url=state["llm_base_url"], model=state["model_name"], temperature=0.2, max_tokens=2048)
    response = llm.invoke([SystemMessage("Return valid JSON with exact structure."), HumanMessage(prompt)])
    data = json.loads(re.search(r'\{.*\}', response.content, re.DOTALL).group())
    return {"result": FundamentalAnalysisResult(ticker, company, data["action"], data["confidence"], data["target_fair_value"], ...)}
```

**save_analysis_report** — markdown + JSON output
```python
def save_analysis_report(result: FundamentalAnalysisResult) -> Path:
    output_dir = Path(__file__).parent.parent / "agents" / "ticker_news"
    # Build markdown table of key metrics, valuation scenarios, peer comparison, reasoning sections
    md_path = output_dir / f"{result.ticker}_fundamental_analysis.md"
    json_path = output_dir / f"{result.ticker}_fundamental_analysis.json"
    md_path.write_text(markdown_content)
    json_path.write_text(json.dumps(result.__dict__, indent=2, default=str))
    return md_path
```

### Graph construction (`analysis_graph.py`)
```python
workflow = StateGraph(FundamentalAnalysisState)
workflow.add_node("fetch_stock_price", fetch_stock_price)
workflow.add_node("identify_peers", identify_peers)
workflow.add_node("extract_target_fundamentals", extract_target_fundamentals)
workflow.add_node("extract_peer_fundamentals", extract_peer_fundamentals)
workflow.add_node("run_research_agent_node", run_research_agent_node)
workflow.add_node("compare_peer_multiples", compare_peer_multiples)
workflow.add_node("run_valuation", run_valuation)
workflow.add_node("synthesize_recommendation", synthesize_recommendation)

workflow.add_edge(START, "fetch_stock_price")
workflow.add_edge("fetch_stock_price", "identify_peers")
workflow.add_edge("identify_peers", "extract_target_fundamentals")
workflow.add_edge("identify_peers", "extract_peer_fundamentals")
workflow.add_edge("identify_peers", "run_research_agent_node")
workflow.add_edge("extract_target_fundamentals", "compare_peer_multiples")
workflow.add_edge("extract_peer_fundamentals", "compare_peer_multiples")
workflow.add_edge("extract_target_fundamentals", "run_valuation")
workflow.add_edge("compare_peer_multiples", "synthesize_recommendation")
workflow.add_edge("run_valuation", "synthesize_recommendation")
workflow.add_edge("run_research_agent_node", "synthesize_recommendation")
workflow.add_edge("synthesize_recommendation", END)
```

### Trade-offs & Decisions
- **Peer ranking in Python, not LLM** — numpy median/rank computation is deterministic and cheaper
- **Peer discovery via web search** — DDGS + yfinance validation. 3 query attempts, stops early at ≥3 peers
- **NLP bullets reused** — `FundamentalExtractor` already produces `StrategySummary`; feeds directly to synthesizer
- **Context budget ~20K chars** — Risks (6K), Outlook (6K), Competition (3K), Valuation highlights (~300), Peers (~1K), News (3K)
- **Graceful degradation** — each node catches exceptions; graph continues with defaults
- **LLM endpoint** — port 8080 for both LLM-dependent nodes
- **Output** — markdown report + JSON sidecar in `src/agents/ticker_news/`

### Rough Edges
- DDGS peer search may return false positives; validated via yfinance but not 100%
- If all peers have negative earnings, peer comparison medians may be empty
- JSON parsing fallback: regex `\{.*\}` is best-effort; may need retry for small models
- Synthesis prompt still ~20K chars; monitor for context window limits on the port 8080 model
