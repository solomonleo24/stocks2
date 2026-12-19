# Daily Prep Workflow — Pseudocode

Focus: data passing between nodes, error handling, retries.

---

## 0. State Definition

```python
class DailyState(TypedDict, total=False):
    date: str
    tickers: list[str]
    technical: dict          # ticker → TechnicalResult
    fundamentals: dict       # ticker → FundamentalResult
    news_sentiment: dict     # ticker → SentimentResult
    synthesis: dict          # ticker → SynthesisResult
    verdict: dict            # ticker → VerdictResult
    base_url_b: str          # Server B URL
    model_name_b: str        # Server B model path
    errors: dict             # ticker → list[str] (accumulate failures)
```

---

## 1. Workflow Builder

```python
def build_workflow() -> CompiledGraph:
    graph = StateGraph(DailyState)

    graph.add_node("technical", technical_node)
    graph.add_node("fundamental", fundamental_node)
    graph.add_node("sentiment", sentiment_node)
    graph.add_node("synthesize", synthesis_node)    # 4a
    graph.add_node("verdict", verdict_node)          # 4b
    graph.add_node("output", output_node)

    # Phase 1: 2a + 2b parallel
    graph.add_edge(START, "technical")
    graph.add_edge(START, "fundamental")

    # Phase 2: 3 waits for both 2a + 2b
    graph.add_edge("technical", "sentiment")
    graph.add_edge("fundamental", "sentiment")

    # Phase 3: 4a + 4b parallel (same input, different jobs)
    graph.add_edge("sentiment", "synthesize")
    graph.add_edge("sentiment", "verdict")

    # Phase 4: 5 waits for both 4a + 4b
    graph.add_edge("synthesize", "output")
    graph.add_edge("verdict", "output")

    return graph.compile()
```

---

## 2. Node 2a: TechnicalNode (Pure Python)

**Input:** `tickers` list from state
**Output:** `technical` dict — keyed by ticker
**Errors:** None expected (SQLite is local, fast). If fails, skip ticker.

```python
def technical_node(state: DailyState) -> dict:
    tickers = state["tickers"]
    results = {}
    errors = state.get("errors", {}).copy()

    storage = TechnicalStorage(state.get("sqlite_path", DEFAULT_DB))

    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            ticker: pool.submit(_process_one_technical, ticker, storage)
            for ticker in tickers
        }
        for ticker, future in future_map.items():
            try:
                results[ticker] = future.result(timeout=30)
            except TimeoutError:
                logger.warning("TechnicalNode: %s timed out", ticker)
                results[ticker] = _default_technical(ticker)
                errors.setdefault(ticker, []).append("technical timeout")
            except Exception as e:
                logger.warning("TechnicalNode: %s failed: %s", ticker, e)
                results[ticker] = _default_technical(ticker)
                errors.setdefault(ticker, []).append(f"technical: {e}")

    return {"technical": results, "errors": errors}


def _process_one_technical(ticker: str, storage: TechnicalStorage) -> TechnicalResult:
    """Compute all indicators for one ticker. No LLM involved."""
    raw = TechnicalRaw.from_storage(storage, ticker)
    tech = Technical.from_raw(raw)

    # Format compact string for downstream nodes (4a + 4b)
    formatted = format_technical_summary(tech, raw.close[-1])

    # Interpret with LLM (Server B) — simple bullish/neutral/bearish
    prompt = TECHNICAL_INTERPRETATION_PROMPT.format(summary=formatted)
    interpretation = _llm_call(state["base_url_b"], state["model_name_b"], prompt)

    return TechnicalResult(
        signal=interpretation.get("signal", "neutral"),
        strength=interpretation.get("strength", 0.5),
        key_levels=_extract_key_levels(tech, raw.close[-1]),
        raw_summary=formatted,
    )


def _default_technical(ticker: str) -> TechnicalResult:
    """Fallback when technical data unavailable."""
    return TechnicalResult(
        signal="neutral",
        strength=0.5,
        key_levels=[],
        raw_summary=f"{ticker}: no technical data available",
    )
```

---

## 3. Node 2b: FundamentalNode (EDGAR + Math + LLM)

**Input:** `tickers` list from state
**Output:** `fundamentals` dict — keyed by ticker
**Errors:** EDGAR fetch may fail → use cache. LLM may return empty → fallback.

```python
def fundamental_node(state: DailyState) -> dict:
    tickers = state["tickers"]
    results = {}
    errors = state.get("errors", {}).copy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            ticker: pool.submit(_process_one_fundamental, ticker, state)
            for ticker in tickers
        }
        for ticker, future in future_map.items():
            try:
                results[ticker] = future.result(timeout=60)
            except TimeoutError:
                logger.warning("FundamentalNode: %s timed out", ticker)
                results[ticker] = _default_fundamental(ticker)
                errors.setdefault(ticker, []).append("fundamental timeout")
            except Exception as e:
                logger.warning("FundamentalNode: %s failed: %s", ticker, e)
                results[ticker] = _default_fundamental(ticker)
                errors.setdefault(ticker, []).append(f"fundamental: {e}")

    return {"fundamentals": results, "errors": errors}


def _process_one_fundamental(ticker: str, state: DailyState) -> FundamentalResult:
    """Fetch EDGAR data, compute multiples/DCF, interpret with LLM."""
    # Step 1: Get fundamental data (try cache first, then EDGAR)
    fund = _get_fundamental_data(ticker)  # returns Fundamental or raises
    if fund is None:
        # Try loading from cache/storage
        fund = _load_cached_fundamental(ticker)
        if fund is None:
            raise ValueError(f"No fundamental data for {ticker}")

    # Step 2: Compute multiples and DCF (pure Python)
    current_price = _get_current_price(ticker)  # yfinance or cached
    multiples = ValuationMultiples.from_fundamental(fund, current_price)
    valuation = ValuationSummary.from_fundamental(fund, current_price)

    # Step 3: Format compact string for downstream nodes
    formatted = format_fundamental_summary(multiples, valuation, fund)

    # Step 4: LLM interpretation (Server B) — retry logic
    prompt = FUNDAMENTAL_INTERPRETATION_PROMPT.format(summary=formatted)
    interpretation = _llm_with_retry(
        state["base_url_b"],
        state["model_name_b"],
        prompt,
        max_retries=2,          # initial + 2 retries = 3 total attempts
        fallback={
            "score": 0.5,
            "valuation_assessment": "unknown",
            "valuation_gap_pct": 0.0,
            "risk_level": "medium",
        },
    )

    return FundamentalResult(
        score=interpretation.get("score", 0.5),
        valuation_assessment=interpretation.get("valuation_assessment", "unknown"),
        valuation_gap_pct=interpretation.get("valuation_gap_pct", 0.0),
        risk_level=interpretation.get("risk_level", "medium"),
        raw_summary=formatted,
    )
```

---

## 4. Node 3: SentimentNode (LLM + Web Search)

**Input:** `tickers`, `technical` dict, `fundamentals` dict
**Output:** `news_sentiment` dict — keyed by ticker
**Errors:** DDG search may fail → partial data. LLM may return empty → fallback.
**Retries:** LLM call retries up to 3 times (initial + 2 retries).

```python
def sentiment_node(state: DailyState) -> dict:
    tickers = state["tickers"]
    technical = state["technical"]
    fundamentals = state["fundamentals"]
    results = {}
    errors = state.get("errors", {}).copy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            ticker: pool.submit(
                _process_one_sentiment,
                ticker, technical[ticker], fundamentals[ticker], state,
            )
            for ticker in tickers
        }
        for ticker, future in future_map.items():
            try:
                results[ticker] = future.result(timeout=60)
            except TimeoutError:
                logger.warning("SentimentNode: %s timed out", ticker)
                results[ticker] = _default_sentiment(ticker)
                errors.setdefault(ticker, []).append("sentiment timeout")
            except Exception as e:
                logger.warning("SentimentNode: %s failed: %s", ticker, e)
                results[ticker] = _default_sentiment(ticker)
                errors.setdefault(ticker, []).append(f"sentiment: {e}")

    return {"news_sentiment": results, "errors": errors}


def _process_one_sentiment(
    ticker: str,
    tech_result: TechnicalResult,
    fund_result: FundamentalResult,
    state: DailyState,
) -> SentimentResult:
    """Search news, get capitol trades, classify sentiment with LLM."""
    # Step 1: DDG news search (3 modes)
    news_headlines = _search_news(ticker, SearchMode.HEADLINES, max_results=10)
    news_analysis = _search_news(ticker, SearchMode.ANALYSIS, max_results=5)
    investor_comms = _search_news(ticker, SearchMode.INVESTOR_COMMS, max_results=5)

    # Step 2: Capitol trades
    capitol_stats = _get_capitol_stats(ticker)  # returns AssetStats or None

    # Step 3: Combine into formatted prompt (Python, not LLM)
    prompt_input = format_sentiment_input(
        headlines=news_headlines.hits,
        analysis=news_analysis.hits,
        investor_comms=investor_comms.hits,
        capitol=capitol_stats,
        tech_signal=tech_result.signal,
        fund_score=fund_result.score,
    )

    # Step 4: LLM sentiment classification (Server B) — with retries
    prompt = SENTIMENT_PROMPT.format(input=prompt_input)
    sentiment = _llm_with_retry(
        state["base_url_b"],
        state["model_name_b"],
        prompt,
        max_retries=2,
        fallback={
            "sentiment_score": 0.0,
            "summary": "no sentiment data available",
            "key_catalysts": [],
        },
    )

    # Step 5: Parse capitol net buys
    capitol_net = 0
    if capitol_stats:
        capitol_net = capitol_stats.buys - capitol_stats.sells

    return SentimentResult(
        sentiment_score=sentiment.get("sentiment_score", 0.0),
        summary=sentiment.get("summary", "no data"),
        key_catalysts=sentiment.get("key_catalysts", []),
        capitol_net_buys=capitol_net,
        raw_summary=format_sentiment_summary(
            sentiment.get("sentiment_score", 0.0),
            sentiment.get("summary", ""),
            capitol_net,
        ),
    )


def _search_news(ticker: str, mode: SearchMode, max_results: int) -> SearchResponse:
    """Wrapper around src.web_search.searcher.search with error handling."""
    try:
        return search(ticker, mode=mode, max_results=max_results)
    except Exception as e:
        logger.warning("News search failed for %s (mode=%s): %s", ticker, mode, e)
        return SearchResponse(query=ticker, mode=mode, hits=[])  # empty but valid
```

---

## 5. Node 4a: SynthesisNode (LLM — Narrative)

**Input:** `technical` dict, `fundamentals` dict, `news_sentiment` dict
**Output:** `synthesis` dict — keyed by ticker
**Retries:** 2 retries with progressively simpler prompts.

```python
def synthesis_node(state: DailyState) -> dict:
    technical = state["technical"]
    fundamentals = state["fundamentals"]
    news_sentiment = state["news_sentiment"]
    results = {}
    errors = state.get("errors", {}).copy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            ticker: pool.submit(
                _process_one_synthesis,
                ticker, technical[ticker], fundamentals[ticker],
                news_sentiment[ticker], state,
            )
            for ticker in state["tickers"]
        }
        for ticker, future in future_map.items():
            try:
                results[ticker] = future.result(timeout=45)
            except TimeoutError:
                logger.warning("SynthesisNode 4a: %s timed out", ticker)
                results[ticker] = _default_synthesis(ticker)
                errors.setdefault(ticker, []).append("synthesis timeout")
            except Exception as e:
                logger.warning("SynthesisNode 4a: %s failed: %s", ticker, e)
                results[ticker] = _default_synthesis(ticker)
                errors.setdefault(ticker, []).append(f"synthesis: {e}")

    return {"synthesis": results, "errors": errors}


def _process_one_synthesis(
    ticker: str,
    tech: TechnicalResult,
    fund: FundamentalResult,
    sent: SentimentResult,
    state: DailyState,
) -> SynthesisResult:
    """Build narrative from formatted summaries (Server B, 7B)."""
    # Step 1: Combine formatted strings into one prompt
    combined = format_synthesis_input(tech.raw_summary, fund.raw_summary, sent.raw_summary)
    prompt = SYNTHESIS_PROMPT.format(ticker=ticker.upper(), combined=combined)

    # Step 2: LLM call with retry (2 retries = 3 total attempts)
    response = _llm_with_retry(
        state["base_url_b"],
        state["model_name_b"],
        prompt,
        max_retries=2,
        temperature=0.1,          # deterministic — same input = same output
        fallback={
            "narrative": f"{ticker}: no synthesis data available",
            "recent_moves": "N/A",
            "news_highlights": [],
            "sentiment_label": "neutral",
            "key_risks": [],
        },
    )

    return SynthesisResult(
        ticker=ticker,
        narrative=response.get("narrative", ""),
        recent_moves=response.get("recent_moves", ""),
        news_highlights=response.get("news_highlights", []),
        sentiment_label=response.get("sentiment_label", "neutral"),
        key_risks=response.get("key_risks", []),
    )
```

---

## 6. Node 4b: VerdictNode (LLM — Decision)

**Input:** Same tickers, same state as 4a (runs in parallel)
**Output:** `verdict` dict — keyed by ticker
**Retries:** 2 retries with structured output enforcement.

```python
def verdict_node(state: DailyState) -> dict:
    technical = state["technical"]
    fundamentals = state["fundamentals"]
    news_sentiment = state["news_sentiment"]
    results = {}
    errors = state.get("errors", {}).copy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            ticker: pool.submit(
                _process_one_verdict,
                ticker, technical[ticker], fundamentals[ticker],
                news_sentiment[ticker], state,
            )
            for ticker in state["tickers"]
        }
        for ticker, future in future_map.items():
            try:
                results[ticker] = future.result(timeout=45)
            except TimeoutError:
                logger.warning("VerdictNode 4b: %s timed out", ticker)
                results[ticker] = _default_verdict(ticker)
                errors.setdefault(ticker, []).append("verdict timeout")
            except Exception as e:
                logger.warning("VerdictNode 4b: %s failed: %s", ticker, e)
                results[ticker] = _default_verdict(ticker)
                errors.setdefault(ticker, []).append(f"verdict: {e}")

    return {"verdict": results, "errors": errors}


def _process_one_verdict(
    ticker: str,
    tech: TechnicalResult,
    fund: FundamentalResult,
    sent: SentimentResult,
    state: DailyState,
) -> VerdictResult:
    """Make trading decision from hard numbers (Server B, 7B)."""
    # Step 1: Extract structured numbers (NOT formatted strings)
    current_price = _get_current_price(ticker)
    numbers = format_verdict_input(
        price=current_price,
        pe=fund.score,                  # placeholder — should use actual multiples
        ev_ebitda=None,                 # placeholder
        dcf_gap_pct=fund.valuation_gap_pct,
        signal=tech.signal,
        strength=tech.strength,
        sentiment_score=sent.sentiment_score,
        rsi=None,                       # placeholder — extract from tech dataclass
    )

    prompt = VERDICT_PROMPT.format(ticker=ticker.upper(), numbers=numbers)

    # Step 2: LLM call with retry (2 retries)
    response = _llm_with_retry(
        state["base_url_b"],
        state["model_name_b"],
        prompt,
        max_retries=2,
        temperature=0.1,
        fallback={
            "action": "WATCH",
            "confidence": 0.3,
            "target_price": None,
            "stop_loss": None,
            "risk_factors": ["insufficient data for verdict"],
            "rationale": "Not enough data to make a recommendation",
        },
    )

    return VerdictResult(
        ticker=ticker,
        action=response.get("action", "WATCH"),
        confidence=response.get("confidence", 0.3),
        target_price=response.get("target_price"),
        stop_loss=response.get("stop_loss"),
        risk_factors=response.get("risk_factors", []),
        rationale=response.get("rationale", ""),
    )
```

---

## 7. Node 5: OutputNode (Python — Merge & Write)

**Input:** `synthesis` dict, `verdict` dict
**Output:** markdown report + stdout summary
**No LLM, no retries needed.**

```python
def output_node(state: DailyState) -> dict:
    synthesis = state["synthesis"]
    verdict = state["verdict"]
    tickers = state["tickers"]
    date = state["date"]

    # Collect any errors that occurred during processing
    errors = state.get("errors", {})
    failed_tickers = [t for t in tickers if t in errors and errors[t]]

    # Build markdown report
    report_lines = [f"# Daily Pre-Market Brief — {date}\n"]

    if failed_tickers:
        report_lines.append(f"\n## ⚠️ Tickers with data issues:\n")
        for ticker in failed_tickers:
            report_lines.append(f"- **{ticker}**: {'; '.join(errors[ticker])}")
        report_lines.append("")

    # Write each ticker's combined report
    for ticker in tickers:
        syn = synthesis.get(ticker)
        vrd = verdict.get(ticker)

        report_lines.extend([
            f"\n## {ticker}",
            f"\n### Narrative\n{syn.narrative if syn else 'N/A'}",
            f"\n### Action: {vrd.action if vrd else 'N/A'} | Confidence: {vrd.confidence if vrd else 'N/A'}",
        ])

        if vrd and vrd.target_price:
            report_lines.append(f"Target: ${vrd.target_price:.2f}")
        if vrd and vrd.stop_loss:
            report_lines.append(f"Stop Loss: ${vrd.stop_loss:.2f}")

        if syn and syn.news_highlights:
            report_lines.append(f"\n### News Highlights")
            for h in syn.news_highlights:
                report_lines.append(f"- {h}")

        all_risks = []
        if syn and syn.key_risks:
            all_risks.extend(syn.key_risks)
        if vrd and vrd.risk_factors:
            all_risks.extend(vrd.risk_factors)
        if all_risks:
            report_lines.append(f"\n### Risks")
            for r in all_risks:
                report_lines.append(f"- {r}")

        if vrd and vrd.rationale:
            report_lines.append(f"\n### Rationale\n{vrd.rationale}")

    # Write report to file
    output_dir = Path(__file__).parent
    report_path = output_dir / f"{date}.md"
    report_path.write_text("\n".join(report_lines))
    logger.info("Report written to %s", report_path)

    # Print summary to stdout
    print(f"\n{'='*60}")
    print(f"DAILY PRE-MARKET BRIEF — {date}")
    print(f"{'='*60}")
    for ticker in tickers:
        vrd = verdict.get(ticker)
        if vrd:
            print(f"  {ticker}: {vrd.action} (confidence {vrd.confidence:.0%})")
    print(f"{'='*60}\n")

    return {}
```

---

## 8. Core Retry Logic (`_llm_with_retry`)

This is the shared utility all LLM nodes use.

```python
def _llm_with_retry(
    base_url: str,
    model_name: str,
    prompt: str,
    max_retries: int = 2,
    temperature: float = 0.1,
    fallback: dict = None,
) -> dict:
    """Call LLM with retry logic.

    Retry strategy:
      Attempt 1: Full prompt (original)
      Attempt 2: Shorter prompt, simpler instructions
      Attempt 3: Simplest prompt, bare minimum

    Args:
        base_url: Server URL (http://.../v1)
        model_name: Model name (full GGUF path)
        prompt: System + user prompt string
        max_retries: Number of retries after initial attempt (2 = 3 total)
        temperature: LLM temperature
        fallback: Default dict if all attempts fail

    Returns:
        Parsed JSON dict from LLM response, or fallback dict.
    """
    last_error = None

    for attempt in range(1 + max_retries):
        try:
            # Build the OpenAI-compatible request
            client = OpenAI(base_url=base_url, api_key="no-key-required")
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=1024,
                timeout=30,
            )

            content = response.choices[0].message.content
            if not content or content.strip() == "":
                logger.warning("LLM returned empty response (attempt %d/%d)",
                               attempt + 1, 1 + max_retries)
                last_error = "empty_response"
                continue

            # Parse JSON from the response
            parsed = _parse_llm_json(content)
            if parsed:
                return parsed

            logger.warning("LLM JSON parse failed (attempt %d/%d): %s",
                           attempt + 1, 1 + max_retries, content[:100])
            last_error = "parse_failed"

        except TimeoutError:
            logger.warning("LLM timeout (attempt %d/%d)", attempt + 1, 1 + max_retries)
            last_error = "timeout"
            # Wait before retry (exponential backoff)
            if attempt < max_retries:
                time.sleep(2 ** attempt)

        except Exception as e:
            logger.warning("LLM call failed (attempt %d/%d): %s",
                           attempt + 1, 1 + max_retries, e)
            last_error = str(e)

    # All attempts exhausted — use fallback
    logger.warning("LLM exhausted %d attempts, using fallback: %s",
                   1 + max_retries, last_error)
    return fallback or {}


def _parse_llm_json(content: str) -> dict:
    """Try to extract JSON from LLM response.

    Handles:
    - Pure JSON: {"action": "BUY", ...}
    - Markdown code blocks: ```json\n{...}\n```
    - Surrounding text: "Here's the output:\n```json\n{...}\n```"
    """
    # Try direct parse first
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try extracting from code blocks
    import re
    match = re.search(r'```(?:json)?\s*\n(.*?)\n```', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Last resort: try to find any JSON-like object
    match = re.search(r'\{.*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None
```

---

## 9. Data Flow Summary

```
START
  │
  ├─[tickers]─────────────────────────────────────┐
  │                                               ▼
  │                                       ┌─────────────────┐
  │                                       │ NODE 2a:        │
  │                                       │ TechnicalNode   │
  │                                       │ (pure Python)   │
  │                                       └───────┬─────────┘
  │                                               │
  │                                               │ technical: dict[ticker, TechnicalResult]
  │                                               │   .signal, .strength, .raw_summary
  │                                               ▼
  │                                       ┌─────────────────┐
  │                                       │ NODE 2b:        │
  │                                       │ FundamentalNode │
  │                                       │ (EDGAR + math)  │
  │                                       └───────┬─────────┘
  │                                               │
  │                                               │ fundamentals: dict[ticker, FundamentalResult]
  │                                               │   .score, .valuation_gap_pct, .raw_summary
  │                                               ▼
  │                                       ┌─────────────────┐
  │       technical (formatted) ──────────┤                 │
  │       fundamentals (formatted) ───────┤  NODE 3:        │
  │                                       │  SentimentNode  │
  │                                       │  (LLM + search) │
  │                                       └───────┬─────────┘
  │                                               │
  │                                               │ news_sentiment: dict[ticker, SentimentResult]
  │                                               │   .sentiment_score, .raw_summary
  │                                               ▼
  │                                       ┌─────────────────┐
  │  technical (formatted) ───────────────┤                 │
  │  fundamentals (formatted) ────────────┤  NODE 4a:       │──── parallel ────┐
  │  news_sentiment (formatted) ──────────┤  SynthesisNode  │                   │
  │                                       │  (LLM, 7B)      │                   │
  │                                       └───────┬─────────┘                   │
  │                                               │                             │
  │  technical (formatted) ───────────────────────┤                             │
  │  fundamentals (formatted) ────────────────────┤                             │
  │  news_sentiment (formatted) ──────────────────┤  NODE 4b:                   │
  │                                               │  VerdictNode                │
  │                                               │  (LLM, 7B)                  │
  │                                               │                             │
  │                                               ▼                             │
  │                                       ┌─────────────────┐                   │
  │  synthesis (formatted) ───────────────┤                 │                   │
  │  verdict (formatted)   ───────────────┤  NODE 5:        │◄──────────────────┘
  │                                       │  OutputNode     │
  │                                       │  (Python)       │
  │                                       └─────────────────┘
  │                                               │
  ▼                                               ▼
  markdown report + stdout summary
```

### What Each Node Receives vs Produces

| Node | Receives (from state) | Produces (to state) | Format |
|------|----------------------|---------------------|--------|
| 2a | `tickers: list[str]` | `technical: dict[ticker, TechnicalResult]` | `TechnicalResult` has `.raw_summary` (string) + `.signal`, `.strength` (for 4b) |
| 2b | `tickers: list[str]` | `fundamentals: dict[ticker, FundamentalResult]` | `FundamentalResult` has `.raw_summary` (string) + `.score`, `.valuation_gap_pct` (for 4b) |
| 3 | `tickers`, `technical`, `fundamentals` | `news_sentiment: dict[ticker, SentimentResult]` | `SentimentResult` has `.raw_summary` (string) + `.sentiment_score` (for 4b) |
| 4a | `technical`, `fundamentals`, `news_sentiment` | `synthesis: dict[ticker, SynthesisResult]` | Uses `.raw_summary` from all upstream nodes |
| 4b | `technical`, `fundamentals`, `news_sentiment` | `verdict: dict[ticker, VerdictResult]` | Uses `.signal`, `.strength`, `.score`, `.valuation_gap_pct`, `.sentiment_score` (structured fields, NOT strings) |
| 5 | `synthesis`, `verdict`, `tickers`, `errors` | markdown file + stdout | Merges 4a narrative + 4b verdict |

### Key Design: Two Formats, Two Purposes

Node 4a (narrative) uses `.raw_summary` — the human-readable strings. It's writing prose.

Node 4b (verdict) uses the structured fields — `.signal`, `.score`, `.valuation_gap_pct`, `.sentiment_score`. It's making a decision from numbers.

Both receive the same upstream data, but extract different parts of it.
