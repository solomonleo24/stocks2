"""LangGraph node functions for the fundamental analysis workflow.

Each function receives the shared FundamentalAnalysisState and returns
a partial dict that merges into the state. Nodes are designed to be
fault-tolerant -- they log warnings on failure and return defaults
that allow the graph to continue.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

import numpy as np
import yfinance as yf
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .analysis_state import (
    FundamentalAnalysisState,
    FundamentalAnalysisResult,
    PeerMultipleComparison,
)
from .analysis_data import FundamentalData, ValuationData, SynthesisData

from ..fundamentals.dataclass import Fundamental, FinancialRaw
from ..fundamentals.extraction import FundamentalExtractor
from ..fundamentals.cache import (
    get_cached_or_fresh,
    get_cached_or_fresh_year,
)
from ..fundamentals.valuation import ValuationMultiples, ValuationSummary
from ..fundamentals.scenarios import bear_scenario, base_scenario, bull_scenario

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Node 1: fetch_stock_price
# ---------------------------------------------------------------------------

def fetch_stock_price(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Fetch current stock price, beta, sector, and industry from yfinance."""
    ticker = state["ticker"]
    logger.info("fetch_stock_price: fetching data for '%s'", ticker)

    try:
        stock = yf.Ticker(ticker)
        info = stock.info
    except Exception as e:
        logger.error("yfinance lookup failed for '%s': %s", ticker, e)
        return {"stock_price": 0.0, "beta": 1.0, "sector": "", "industry": ""}

    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0.0
    beta = info.get("beta", 1.0) or 1.0
    sector = str(info.get("sector", "") or "")
    industry = str(info.get("industry", "") or "")

    return {
        "stock_price": float(price),
        "beta": float(beta),
        "sector": sector,
        "industry": industry,
    }


# ---------------------------------------------------------------------------
# Node 2: identify_peers
# ---------------------------------------------------------------------------

def identify_peers(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Discover peer tickers by market cap proximity using web search.
    
    If peer_list is already set (via --peers flag), returns immediately
    without performing any discovery.
    """
    ticker = state["ticker"].upper()
    sector = state.get("sector", "")
    industry = state.get("industry", "")
    price = state["stock_price"]

    # Passthrough: if peers already specified, skip discovery
    if state.get("peer_list"):
        logger.info(
            "identify_peers: skipping auto-discovery — %d peer(s) provided via --peers",
            len(state["peer_list"]),
        )
        return {}

    target_stock = yf.Ticker(ticker)
    target_shares = target_stock.info.get("sharesOutstanding", 0) or 0
    target_cap = price * target_shares
    lower, upper = target_cap * 0.2, target_cap * 3.0

    queries = [
        f"{ticker} competitors peers list",
        f"largest {sector} companies by market cap",
        f"top {industry} companies stock list",
    ]

    KNOWN_PEERS: dict[str, list[str]] = {
        "AAPL": ["MSFT", "GOOGL", "AMZN", "META", "SONY", "NVDA"],
        "MSFT": ["AAPL", "GOOGL", "AMZN", "ORCL", "IBM", "DELL"],
        "GOOGL": ["AAPL", "MSFT", "AMZN", "META", "SNAP"],
        "AMZN": ["MSFT", "GOOGL", "WMT", "AAPL", "BABA", "EBAY"],
        "META": ["GOOGL", "SNAP", "PINS", "MSFT", "AMZN"],
        "NVDA": ["AMD", "INTC", "TSM", "AVGO", "QCOM", "MU"],
        "TSLA": ["RIVN", "LCID", "NIO", "F", "GM", "TM"],
        "JPM": ["BAC", "WFC", "C", "GS", "MS", "USB"],
        "JNJ": ["PFE", "UNH", "MRK", "ABBV", "LLY", "BMY"],
        "V": ["MA", "AXP", "PYPL", "SQ", "DFS"],
        "WMT": ["COST", "TGT", "AMZN", "DLTR"],
        "PG": ["KO", "PEP", "UL", "CL", "KMB"],
        "NFLX": ["DIS", "PARA", "WBD", "CMCSA", "ROKU", "SONY", "EA", "TTWO", "FOX", "FOXA", "LYV", "AMC"],
    }

    peer_list: list[str] = []
    seen: set[str] = set()
    seen.add(ticker)

    for attempt_idx, query in enumerate(queries):
        try:
            from src.web_search import SearchMode, tool_web_search
            raw_results = tool_web_search(query, mode=SearchMode.HEADLINES.value, max_results=20)
        except Exception as e:
            logger.warning("Web search failed for query '%s': %s", query, e)
            continue

        _SKIP_WORDS = {"THE", "AND", "FOR", "BUT", "NOT", "YOU", "ALL", "ANY", "WHO", "HOW", "BIG", "TOP", "NEW", "OLD", "USE", "GET", "TSMC", "GTC", "IPO", "A", "I", "IN", "IS", "IT", "TO", "OF", "OR", "AN", "AS", "AT"}
        candidates = [w.upper() for w in re.findall(r'\b[A-Z]{1,4}\b', raw_results)
                      if w.upper() not in _SKIP_WORDS]

        for cand in candidates:
            if cand in seen or cand == ticker:
                continue
            try:
                c_info = yf.Ticker(cand).info
            except Exception:
                continue

            c_cap = c_info.get("marketCap", 0) or 0
            if not (lower <= c_cap <= upper) or not c_info.get("longName"):
                continue
            if attempt_idx < 2 and c_info.get("industry") != industry:
                continue

            seen.add(cand)
            peer_list.append(cand)
            logger.info("identify_peers: found peer %s (cap=%.1fB)", cand, c_cap / 1e9 if c_cap else 0)
            if len(peer_list) >= 3:
                break
        if len(peer_list) >= 3:
            break

    # Also try KNOWN_PEERS to supplement web search results
    for cand in KNOWN_PEERS.get(ticker, []):
        if cand in seen:
            continue
        try:
            c_info = yf.Ticker(cand).info
        except Exception:
            continue
        c_cap = c_info.get("marketCap", 0) or 0
        if not (lower <= c_cap <= upper) or not c_info.get("longName"):
            continue
        seen.add(cand)
        peer_list.append(cand)
        logger.info("identify_peers: found peer %s (cap=%.1fB)", cand, c_cap / 1e9 if c_cap else 0)
        if len(peer_list) >= 5:
            break

    logger.info("identify_peers: found %d peers for '%s'", len(peer_list), ticker)
    return {"target_market_cap": target_cap, "peer_list": peer_list[:10]}


# ---------------------------------------------------------------------------
# Node 3: extract_target_fundamentals
# ---------------------------------------------------------------------------

def extract_target_fundamentals(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Extract target stock fundamentals from 10-K and calculate valuation multiples.

    Uses cache-aware lookup (12-month filing date window) for both the
    current year and previous year filings. Falls through to EDGAR on miss.
    """
    ticker = state["ticker"]
    price = state["stock_price"]

    logger.info("extract_target_fundamentals: extracting 10-K for '%s'", ticker)

    try:
        fundamental = get_cached_or_fresh(ticker)
    except Exception as e:
        logger.error("Fundamental extraction failed for '%s': %s", ticker, e)
        return {"target_fundamental": None, "previous_financials": None, "target_multiples": None}

    previous_financials: Optional[FinancialRaw] = None
    try:
        fiscal_year = fundamental.fiscal_year_end
        if fiscal_year:
            prev_year = int(fiscal_year) - 1
            logger.info("extract_target_fundamentals: fetching %s 10-K for FY%d", ticker, prev_year)
            prev_fund = get_cached_or_fresh_year(ticker, year=prev_year)
            if prev_fund is not None:
                previous_financials = prev_fund.financials
    except Exception as e:
        logger.warning("Failed to fetch previous year's data for '%s': %s", ticker, e)

    try:
        multiples = ValuationMultiples.from_fundamental(fundamental, price)
    except ValueError as e:
        logger.warning("Valuation multiples failed for '%s': %s", ticker, e)
        multiples = None

    return {
        "target_fundamental": fundamental,
        "previous_financials": previous_financials,
        "target_multiples": multiples,
    }


# ---------------------------------------------------------------------------
# Node 4: extract_peer_fundamentals
# ---------------------------------------------------------------------------

def extract_peer_fundamentals(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Extract fundamentals for all discovered peer tickers.

    Uses cache-aware lookup (12-month filing date window) for each peer.
    Falls through to EDGAR on miss, caching the result for future calls.
    """
    peer_list = state.get("peer_list", [])
    logger.info("extract_peer_fundamentals: extracting fundamentals for %d peers", len(peer_list))

    peer_fund: dict[str, Fundamental] = {}
    for pticker in peer_list:
        try:
            peer_fund[pticker] = get_cached_or_fresh(pticker)
        except Exception as e:
            logger.warning("Peer fundamental extraction failed for %s: %s", pticker, e)

    return {"peer_fundamentals": peer_fund}


# ---------------------------------------------------------------------------
# Node 5: run_research_agent_node
# ---------------------------------------------------------------------------

def run_research_agent_node(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Run research agent for news + sentiment."""
    ticker = state["ticker"]
    base_url = state.get("base_url", "http://localhost:8080/v1")
    model_name = state.get("model_name", "")

    logger.info("run_research_agent_node: running research for '%s'", ticker)

    try:
        from src.agents.research_agent import run_research_agent
        result = run_research_agent(ticker, base_url=base_url, model_name=model_name)
        news_summary = result.get("news_summary", "")
    except Exception as e:
        logger.error("Research agent failed for '%s': %s", ticker, e)
        news_summary = ""

    return {"news_summary": news_summary}


# ---------------------------------------------------------------------------
# Node 6: compare_peer_multiples
# ---------------------------------------------------------------------------

def _parse_peer_json(raw: str, required_fields: list[str]) -> tuple[dict, str | None]:
    """Parse and validate LLM JSON output."""
    try:
        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[3:].strip()
        data = json.loads(raw)
        missing = [k for k in required_fields if k not in data]
        if missing:
            return {}, f"Missing fields: {missing}"
        return data, None
    except json.JSONDecodeError as e:
        return {}, f"JSON parse error: {e}"


def _call_llm(llm, system_msg, user_msg, max_retries=3):
    """Call LLM and attempt to parse JSON. Retry on failure.
    Returns (parsed_dict, error_string_or_None).
    """
    last_error = None
    for attempt in range(max_retries):
        try:
            response = llm.invoke([system_msg, user_msg])
            raw = response.content.strip()
            # llama.cpp reasoning models put output in reasoning_content
            if not raw:
                rc = getattr(response, "reasoning_content", "")
                if rc:
                    raw = rc.strip()
            # Strip markdown fences
            if raw.startswith("```"):
                raw = raw.strip("`").strip()
                if raw.startswith("json"):
                    raw = raw[3:].strip()
            data = json.loads(raw)
            return data, None
        except (json.JSONDecodeError, TypeError) as e:
            last_error = str(e)
            logger.debug("JSON parse attempt %d/3 failed: %s", attempt+1, e)
            if attempt < max_retries - 1:
                logger.info("Retrying LLM call (attempt %d/3)...", attempt+2)
    return None, f"All {max_retries} attempts failed: {last_error}"


def _call_llm_with_retry(llm, prompt, max_retries=2):
    """Call LLM and retry on malformed JSON."""
    for attempt in range(max_retries + 1):
        response = llm.invoke(prompt)
        yield response.content


def _call_llm_with_summary(
    llm: ChatOpenAI,
    summary_keys: list[str],
    user_msg: HumanMessage,
    system_msg: SystemMessage | None = None,
    max_retries: int = 3,
) -> tuple[dict[str, Any], str, str | None]:
    """Call LLM, extract a SUMMARY: block, and return structured data + prose.

    The LLM is instructed to produce a SUMMARY: block with key=value pairs
    at the top, followed by prose explanations.

    Returns:
        (summary_dict, full_response_text, error_string_or_None)
    """
    summary: dict[str, Any] = {}
    for attempt in range(max_retries):
        try:
            response = llm.invoke([system_msg, user_msg] if system_msg else [user_msg])
            raw = response.content.strip()

            # llama.cpp reasoning models put output in reasoning_content
            if not raw:
                rc = getattr(response, "reasoning_content", "")
                if rc:
                    raw = rc.strip()
                    logger.debug("LLM output in reasoning_content (attempt %d/3): %d chars", attempt+1, len(raw))
                else:
                    logger.debug("LLM returned empty content (attempt %d/3)", attempt+1)

            # Strip markdown fences
            cleaned = raw
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`").strip()
                if cleaned.startswith("summary") or cleaned.startswith("markdown"):
                    cleaned = cleaned[7:].strip()

            # Extract SUMMARY: block
            summary_match = re.search(
                r"SUMMARY:\s*-\s*\n(.*?)(?:\n\n|\n#{1,3}\s|---|$)",
                cleaned,
                re.DOTALL,
            )
            if not summary_match:
                # Try alternate SUMMARY format: SUMMARY: on its own line, then key: value lines
                summary_match = re.search(
                    r"SUMMARY:\s*\n(.*?)(?:\n\n|\n#{1,3}\s|---|$)",
                    cleaned,
                    re.DOTALL,
                )

            # Debug: log raw response length and first 200 chars
            raw_chars = len(raw)
            logger.debug("LLM raw response [%d chars] → cleaned [%d chars]: %s...", raw_chars, len(cleaned), cleaned[:200].replace("\n", " ").replace("\r", " "))

            summary.clear()
            if summary_match:
                summary_text = summary_match.group(1).strip()
                # Parse key: value or - key: value lines
                for line in summary_text.split("\n"):
                    line = line.strip().lstrip("- ")
                    if ":" in line:
                        key, _, val = line.partition(":")
                        key = key.strip().lower()
                        val = val.strip()
                        # Try to convert numeric
                        try:
                            val = float(val)
                            if val == int(val) and key not in ("confidence", "upside_pct"):
                                val = int(val)
                        except (ValueError, TypeError):
                            pass
                        summary[key] = val

            # Check all required keys present
            missing = [k for k in summary_keys if k not in summary]
            if missing:
                logger.debug("Summary missing keys %s (attempt %d/3), found: %s", missing, attempt+1, list(summary.keys()))
                if attempt < max_retries - 1:
                    logger.info("Retrying LLM call (attempt %d/3)...", attempt+2)
                    continue

            # Extract prose (everything after the SUMMARY block)
            prose = summary_match.end() if summary_match else 0
            prose = cleaned[prose:].strip()
            # Remove SUMMARY block text if we found it
            if summary_match:
                prose = cleaned[:summary_match.start()].rstrip() + "\n\n" + cleaned[summary_match.end():].strip()
            else:
                prose = cleaned

            logger.info("LLM summary extraction succeeded (keys: %s)", list(summary.keys()))
            return summary, prose, None

        except Exception as e:
            logger.debug("Summary extraction attempt %d/3 failed: %s", attempt+1, e)
            if attempt < max_retries - 1:
                logger.info("Retrying LLM call (attempt %d/3)...", attempt+2)
    return summary, "", f"All {max_retries} attempts failed: summary extraction failed"


def compare_peer_multiples(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Compare target valuation multiples against peer medians. Returns JSON dict."""
    target_mult = state.get("target_multiples")
    peer_fund = state.get("peer_fundamentals", {})
    ticker = state["ticker"]

    logger.info("compare_peer_multiples: comparing %d peers for '%s'", len(peer_fund), ticker)

    if not peer_fund or not target_mult:
        logger.warning("compare_peer_multiples: missing target_multiples or peer_fundamentals")
        return {"peer_comparison": json.dumps({
            "peer_count": 0, "metric_medians": {}, "target_vs_median": {},
            "target_values": {}, "conclusion": "No peers available."
        })}

    metrics = ["pe_ratio", "ev_ebitda", "pfcf", "ev_revenue", "fcf_yield"]
    all_values: dict[str, list[tuple[str, float]]] = {m: [] for m in metrics}

    for m in metrics:
        v = getattr(target_mult, m, None)
        if v is not None and v > 0:
            all_values[m].append(("TARGET", v))

    for pticker, pf in peer_fund.items():
        try:
            pm = ValuationMultiples.from_fundamental(pf, state["stock_price"])
            for m in metrics:
                val = getattr(pm, m, None)
                if val is not None and val > 0:
                    all_values[m].append((pticker, val))
        except Exception as e:
            logger.warning("compare_peer_multiples: failed for peer %s: %s", pticker, e)

    medians: dict[str, float] = {}
    ranks: dict[str, int] = {}
    vs_median: dict[str, float] = {}
    target_values: dict[str, float] = {}

    for metric, entries in all_values.items():
        vals = [v for _, v in entries]
        if not vals:
            continue
        medians[metric] = float(np.median(vals))
        target_val = next((v for t, v in entries if t == "TARGET"), None)
        if target_val is not None:
            target_values[metric] = target_val
            sorted_entries = sorted(entries, key=lambda x: x[1])
            for rank, (t, _) in enumerate(sorted_entries, 1):
                if t == "TARGET":
                    ranks[metric] = rank
                    break
            med_val = medians[metric]
            if med_val and med_val != 0:
                vs_median[metric] = round((target_val - med_val) / med_val * 100, 1)

    # LLM writes a narrative conclusion — parsed from a SUMMARY: block
    try:
        base_url = state.get("base_url", "http://localhost:8080/v1")
        model_name = state.get("model_name", "")
        llm = ChatOpenAI(
            model=model_name, base_url=base_url, api_key="no-key-required",
            temperature=0.2, max_tokens=1024,
        )

        conclusion_prompt = (
            f"You are a senior equity research analyst. "
            f"Compare {ticker} against {len(peer_fund)} peers using valuation multiples.\n\n"
            f"Peer medians: {medians}\n"
            f"Ranks (1=cheapest): {ranks}\n"
            f"Target vs median (%): {vs_median}\n"
            f"Target values: {target_values}\n\n"
            f"Produce a SUMMARY: block at the top with these keys:\n"
            f"  - conclusion: 1-2 sentence overall takeaway\n\n"
            f"Then add prose sections with headings for deeper analysis.\n"
            f"Keep it concise and data-driven."
        )

        summary, prose, err = _call_llm_with_summary(
            llm,
            summary_keys=["conclusion"],
            user_msg=HumanMessage(content=conclusion_prompt),
            max_retries=3,
        )

        conclusion = summary.get("conclusion", "")
        if not conclusion:
            # Data-driven fallback
            if vs_median:
                conclusion = f"Target trades at {list(vs_median.values())[0]:+.1f}% vs peer median."
            else:
                conclusion = "Peer comparison unavailable."

        if err:
            logger.warning("compare_peer_multiples: LLM summary failed: %s", err)

        logger.info("compare_peer_multiples: conclusion = %s", conclusion[:200])
        return {"peer_comparison": json.dumps({
            "peer_count": len(peer_fund),
            "metric_medians": medians,
            "target_vs_median": vs_median,
            "target_values": target_values,
            "conclusion": conclusion,
        })}

    except Exception as e:
        logger.error("LLM conclusion failed for %s: %s", ticker, e)
        return {"peer_comparison": json.dumps({
            "peer_count": len(peer_fund),
            "metric_medians": medians,
            "target_vs_median": vs_median,
            "target_values": target_values,
            "conclusion": f"Target trades at {list(vs_median.values())[0]:+.1f}% vs peer median." if vs_median else "Peer comparison unavailable.",
        })}


def peer_comparison_to_dict(peer_comparison_json: str) -> dict:
    """Convert peer comparison JSON string to dict."""
    try:
        return json.loads(peer_comparison_json)
    except (json.JSONDecodeError, TypeError):
        return {
            "peer_count": 0, "metric_medians": {}, "target_vs_median": {},
            "target_values": {}, "conclusion": "Peer comparison unavailable.",
        }


# ---------------------------------------------------------------------------
# Node 7: run_valuation
# ---------------------------------------------------------------------------

def run_valuation(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Run simplified DCF for bear/base/bull (EPS + FCF/share each).

    Uses the m=∞ perpetual-terminal formula with smooth g1→g2 transition.
    Historical EPS/FCF CAGRs feed the scenarios.
    """
    fund = state.get("target_fundamental")
    price = state["stock_price"]

    logger.info("run_valuation: running DCF for '%s'", state["ticker"])

    if not fund:
        logger.warning("run_valuation: no target fundamental available")
        return {"valuation_summary": json.dumps({"error": "No fundamental data"})}

    try:
        valuation = ValuationSummary.from_fundamental(
            fund, price,
            previous_financials=state.get("previous_financials"),
            stock_price=price,
        )

        # Flatten to dict for JSON serialization
        result = {}
        for name, methods in valuation.scenarios.items():
            result[name] = {}
            for method, res in methods.items():
                result[name][method] = {
                    "fair_value_per_share": res.fair_value_per_share,
                    "upside_percent": res.upside_percent,
                    "g1_pct": res.g1_pct,
                    "g2_pct": res.g2_pct,
                    "d_pct": res.d_pct,
                    "n_years": res.n_years,
                    "current_e0": res.current_e0,
                }

        base_eps = result.get("base", {}).get("eps", {})
        logger.info(
            "run_valuation: base EPS DCF fair value = $%.2f (g1=%.1f%%, g2=%.1f%%, d=%.1f%%)",
            base_eps.get("fair_value_per_share", 0),
            base_eps.get("g1_pct", 0),
            base_eps.get("g2_pct", 0),
            base_eps.get("d_pct", 0),
        )
        return {"valuation_summary": json.dumps(result)}

    except Exception as e:
        logger.error("Valuation calculation failed for '%s': %s", state["ticker"], e)
        return {"valuation_summary": json.dumps({"error": str(e)})}


# ---------------------------------------------------------------------------
# Node 8: synthesize_recommendation
# ---------------------------------------------------------------------------

SYNTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["Buy", "Sell", "Hold", "Watch"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "target_fair_value": {"type": "number"},
        "upside_pct": {"type": "number"},
        "bull_case": {"type": "string"},
        "bear_case": {"type": "string"},
        "catalysts": {"type": "string"},
        "risks": {"type": "string"},
        "valuation_summary": {"type": "string"},
        "peer_position": {"type": "string"},
        "news_sentiment": {"type": "string"},
    },
    "required": [
        "action", "confidence", "target_fair_value", "upside_pct",
        "bull_case", "bear_case", "catalysts", "risks",
        "valuation_summary", "peer_position", "news_sentiment",
    ],
}


def _validate_synthesis(output: dict) -> tuple[dict, str | None]:
    """Validate and normalize LLM synthesis output."""
    errors: list[str] = []
    normalized: dict[str, Any] = {}

    action = output.get("action", "")
    if action not in ("Buy", "Sell", "Hold", "Watch"):
        errors.append(f"Invalid action: {action!r}")
        action = "Hold"
    normalized["action"] = action

    try:
        confidence = max(0.0, min(1.0, float(output.get("confidence", 0.5))))
    except (TypeError, ValueError):
        errors.append(f"Invalid confidence: {output.get('confidence')!r}")
        confidence = 0.5
    normalized["confidence"] = confidence

    try:
        target_fair_value = float(output.get("target_fair_value"))
        if target_fair_value <= 0:
            errors.append(f"Non-positive target_fair_value: {target_fair_value}")
            target_fair_value = None
    except (TypeError, ValueError):
        errors.append(f"Invalid target_fair_value: {output.get('target_fair_value')!r}")
        target_fair_value = None
    normalized["target_fair_value"] = target_fair_value

    try:
        normalized["upside_pct"] = float(output.get("upside_pct", 0.0))
    except (TypeError, ValueError):
        errors.append(f"Invalid upside_pct: {output.get('upside_pct')!r}")
        normalized["upside_pct"] = 0.0

    for key in ("bull_case", "bear_case", "catalysts", "risks",
                "valuation_summary", "peer_position", "news_sentiment"):
        val = output.get(key, "")
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing or empty: {key}")
            val = "(Not provided)"
        normalized[key] = val.strip()

    return normalized, errors if errors else None


def _normalize_pct(val: float, key: str) -> float:
    """Normalize LLM percentage values to decimal 0-1 range.
    
    LLMs often return percentages like 330.0 instead of 3.30.
    If val > 1.0 and key contains 'pct', divide by 100.
    """
    if val is None:
        return 0.0
    try:
        val = float(val)
    except (TypeError, ValueError):
        return 0.0
    if "pct" in key.lower() and val > 1.0 and val < 10000:
        return val / 100.0
    return max(0.0, min(1.0, val)) if "pct" not in key.lower() else val


def _valuation_to_table(valuation_data: dict) -> str:
    """Convert nested valuation dict to compact markdown table.
    
    Input: {"bear": {"eps": {"fair_value_per_share": 53.34, ...}, ...}, ...}
    Output: Markdown table with scenario/method/fair_value/g1/g2/d
    """
    lines = ["| Scenario | Method | Fair Value | g1 | g2 | d |"]
    lines.append("|----------|--------|-----------|-----|-----|-----|")
    for scenario in ("bear", "base", "bull"):
        sdata = valuation_data.get(scenario, {})
        if not isinstance(sdata, dict):
            continue
        for method, mdata in sdata.items():
            if not isinstance(mdata, dict):
                continue
            fv = mdata.get("fair_value_per_share", 0)
            g1 = mdata.get("g1_pct", 0)
            g2 = mdata.get("g2_pct", 0)
            d = mdata.get("d_pct", 0)
            if fv:
                lines.append(f"| {scenario} | {method} | ${fv:,.2f} | {g1:.1f}% | {g2:.1f}% | {d:.1f}% |")
    return "\n".join(lines)


def _peer_summary(peer_data: dict) -> str:
    """Convert peer comparison dict to compact summary string."""
    conclusion = peer_data.get("conclusion", "")
    vs = peer_data.get("target_vs_median", {})
    if not vs:
        return conclusion or "No peer data."
    parts = [conclusion] if conclusion else []
    for metric, pct in vs.items():
        if isinstance(pct, (int, float)):
            sign = "+" if pct >= 0 else ""
            parts.append(f"  {metric}: {sign}{pct:.1f}% vs peer median")
    return "\n".join(parts) if parts else "No peer data."


def _truncate_news(news: str, max_chars: int = 600) -> str:
    """Truncate news summary to keep prompt manageable."""
    if not news:
        return ""
    if len(news) <= max_chars:
        return news
    return news[:max_chars] + "... (truncated)"


def _extract_valuation_summary(valuation_data: dict) -> str:
    """Extract a short summary string from valuation data for the prompt."""
    parts = []
    for scenario in ("bear", "base", "bull"):
        sdata = valuation_data.get(scenario, {})
        if not isinstance(sdata, dict):
            continue
        for method, mdata in sdata.items():
            if not isinstance(mdata, dict):
                continue
            fv = mdata.get("fair_value_per_share")
            g1 = mdata.get("g1_pct", 0)
            g2 = mdata.get("g2_pct", 0)
            d = mdata.get("d_pct", 0)
            if fv is not None:
                parts.append(f"{scenario} {method}: ${fv:,.2f} (g1={g1:.1f}%, g2={g2:.1f}%, d={d:.1f}%)")
    return "; ".join(parts) if parts else "N/A"


SYNTHESIS_PROMPT = """\
You are a senior equity research analyst. Return your output starting with:
SUMMARY:
  - action: Buy, Sell, Hold, or Watch
  - confidence: a number between 0.0 and 1.0
  - target_fair_value: a dollar amount (use the data)
  - upside_pct: a decimal (e.g. 0.035 for 3.5%, -0.15 for -15%%)

Then add prose sections with markdown headings (###) for:
- Bull Case, Bear Case, Catalysts, Risks
- Valuation Summary, Peer Position, News Sentiment

Use the numbers provided — do NOT make up values."""


def _synthesize_one_shot(
    llm: ChatOpenAI,
    ticker: str,
    fundamental: "FundamentalData",
    key_metrics: dict,
    valuation_data: dict,
    peer_data: dict,
    price: float,
    base_fv: float,
    bear_val: float | None,
    bull_val: float | None,
    upside: float,
    peer_conclusion: str,
    truncated_news: str,
    base_url: str,
    model_name: str,
) -> tuple[dict, str, str | None]:
    """Single LLM call producing SUMMARY: block + prose.
    
    Returns (summary_dict, prose_text, error_string_or_None).
    """
    # Build compact key=value data (no JSON — model confuses it)
    kv_lines = [
        f"ticker: {ticker}",
        f"company: {fundamental.company_name}",
        f"sector: {fundamental.sector}",
        f"stock_price: {price}",
        f"revenue_b: {key_metrics.get('revenue', 'N/A')}",
        f"net_margin: {key_metrics.get('net_margin', 'N/A')}%%",
        f"fcf_margin: {key_metrics.get('fcf_margin', 'N/A')}%%",
        f"roic: {key_metrics.get('roic', 'N/A')}%%",
        f"debt_to_equity: {key_metrics.get('debt_to_equity', 'N/A')}",
        f"pe_ratio: {key_metrics.get('pe_ratio', 'N/A')}",
        f"ev_ebitda: {key_metrics.get('ev_ebitda', 'N/A')}",
        f"base_fv: ${base_fv:,.2f}",
        f"bear_fv: ${bear_val:,.2f}" if bear_val else "bear_fv: N/A",
        f"bull_fv: ${bull_val:,.2f}" if bull_val else "bull_fv: N/A",
        f"upside_pct: {upside:+.1f}%%",
        f"peer_conclusion: {peer_conclusion}",
    ]
    if fundamental.key_risks:
        kv_lines.append(f"key_risks: {fundamental.key_risks[:100]}")
    if truncated_news:
        kv_lines.append(f"news: {truncated_news[:150]}")

    prompt = (
        f"{SYNTHESIS_PROMPT}\n\n"
        f"Here is the data:\n"
        + "\n".join(kv_lines)
    )

    return _call_llm_with_summary(
        llm,
        summary_keys=["action", "confidence", "target_fair_value", "upside_pct"],
        user_msg=HumanMessage(content=prompt),
        system_msg=SystemMessage(content=SYNTHESIS_PROMPT),
        max_retries=3,
    )


def synthesize_recommendation(state: FundamentalAnalysisState) -> FundamentalAnalysisState:
    """Synthesize all results into a recommendation using chunked LLM calls.
    
    Strategy:
    1. Shrink inputs — only send key numbers, truncate news/text
    2. Split into 3 independent chunks (valuation + thesis, risks + catalysts, sentiment)
    3. Aggressive validation — retry malformed chunks 3x, fallback per chunk
    """
    fund = state.get("target_fundamental")
    mults = state.get("target_multiples")
    val_json = state.get("valuation_summary")
    peer_json = state.get("peer_comparison")
    news = state.get("news_summary", "")
    ticker = state["ticker"]
    price = state["stock_price"]

    logger.info("synthesize_recommendation: synthesizing for '%s'", ticker)

    if not fund:
        logger.warning("synthesize_recommendation: no target fundamental available")
        return {
            "result": FundamentalAnalysisResult(
                ticker=ticker, company_name="", action="Hold", confidence=0.0,
                target_fair_value=0.0, upside_pct=0.0, valuation_summary={},
                peer_comparison=PeerMultipleComparison.empty(), key_metrics={},
                reasoning={k: "No data available." for k in [
                    "bull_case", "bear_case", "catalysts", "risks",
                    "valuation_summary", "peer_position", "news_sentiment",
                ]},
            )
        }

    company_name = fund.company_name
    raw = fund.financials
    strat = fund.strategy

    fundamental = FundamentalData(
        company_name=company_name, ticker=ticker, stock_price=price,
        beta=float(state.get("beta", 1.0)),
        sector=state.get("sector", ""), industry=state.get("industry", ""),
        revenue=float(raw.revenue) if raw.revenue else None,
        gross_margin=float(fund.profitability.gross_margin) if fund.profitability.gross_margin else None,
        operating_margin=float(fund.profitability.operating_margin) if fund.profitability.operating_margin else None,
        net_margin=float(fund.profitability.net_margin) if fund.profitability.net_margin else None,
        roic=float(fund.profitability.roic) if fund.profitability.roic else None,
        roe=float(fund.profitability.roe) if fund.profitability.roe else None,
        roa=float(fund.profitability.roa) if fund.profitability.roa else None,
        debt_to_equity=float(fund.solvency.debt_to_equity) if fund.solvency.debt_to_equity else None,
        current_ratio=float(fund.solvency.current_ratio) if fund.solvency.current_ratio else None,
        fcf_margin=float(fund.cash_flow_quality.fcf_margin) if fund.cash_flow_quality.fcf_margin else None,
        fcf_conversion=float(fund.cash_flow_quality.fcf_conversion) if fund.cash_flow_quality.fcf_conversion else None,
        risk_factors_summary=strat.risk_factors_summary if strat else "",
        key_risks=strat.key_risks if strat else "",
        mda_summary=strat.mda_summary if strat else "",
        capex_outlook=strat.capex_outlook if strat else "",
        competitive_position=strat.competitive_position if strat else "",
        news_summary=news,
    )

    # Parse JSON from parallel nodes
    peer_data = peer_comparison_to_dict(peer_json) if peer_json else {}
    valuation_data = json.loads(val_json) if val_json else {}

    key_metrics = {
        "revenue": raw.revenue / 1e9 if raw.revenue else None,
        "net_margin": round((fund.profitability.net_margin or 0) * 100, 1),
        "fcf_margin": round((fund.cash_flow_quality.fcf_margin or 0) * 100, 1),
        "roic": round((fund.profitability.roic or 0) * 100, 1),
        "debt_to_equity": round(fund.solvency.debt_to_equity or 0, 2),
        "pe_ratio": round(mults.pe_ratio or 0, 2) if mults else None,
        "pfcf": round(mults.pfcf or 0, 2) if mults else None,
        "ev_ebitda": round(mults.ev_ebitda or 0, 2) if mults else None,
        "beta": round(state.get("beta", 1.0), 2),
    }

    # Extract key numbers for focused prompts (coerce to float)
    base_val = valuation_data.get("base", {})
    base_eps = base_val.get("eps", {}) if isinstance(base_val, dict) else {}
    try:
        base_fv = float(base_eps.get("fair_value_per_share", 0)) if isinstance(base_eps, dict) else 0.0
    except (TypeError, ValueError):
        base_fv = 0.0
    try:
        bear_val = float(valuation_data.get("bear", {}).get("eps", {}).get("fair_value_per_share")) if isinstance(base_val, dict) else None
    except (TypeError, ValueError):
        bear_val = None
    try:
        bull_val = float(valuation_data.get("bull", {}).get("eps", {}).get("fair_value_per_share")) if isinstance(base_val, dict) else None
    except (TypeError, ValueError):
        bull_val = None
    upside = (base_fv - price) / price if price and base_fv else 0

    valuation_summary_text = _extract_valuation_summary(valuation_data)
    truncated_news = _truncate_news(news, max_chars=400)

    # Peer info: only key numbers
    peer_medians = peer_data.get("metric_medians", {})
    peer_vs = peer_data.get("target_vs_median", {})
    peer_conclusion = peer_data.get("conclusion", "")

    action = "Hold"
    confidence = 0.5
    target_fair_value: float = base_fv or price
    upside_pct = upside
    reasoning: dict = {}

    try:
        base_url = state.get("base_url", "http://localhost:8080/v1")
        model_name = state.get("model_name", "")

        llm = ChatOpenAI(
            model=model_name, base_url=base_url, api_key="no-key-required",
            temperature=0.2, max_tokens=1024,
        )

        # Single one-shot call
        summary, prose, err = _synthesize_one_shot(
            llm=llm,
            ticker=ticker,
            fundamental=fundamental,
            key_metrics=key_metrics,
            valuation_data=valuation_data,
            peer_data=peer_data,
            price=price,
            base_fv=base_fv,
            bear_val=bear_val,
            bull_val=bull_val,
            upside=upside,
            peer_conclusion=peer_conclusion,
            truncated_news=truncated_news,
            base_url=base_url,
            model_name=model_name,
        )

        # Extract structured values from summary block
        if summary:
            action = summary.get("action", "Hold")
            if action not in ("Buy", "Sell", "Hold", "Watch"):
                action = "Hold"
            try:
                confidence = float(summary.get("confidence", 0.5))
                confidence = min(1.0, max(0.0, confidence))
            except (TypeError, ValueError):
                confidence = 0.5
            try:
                target_fair_value = float(summary.get("target_fair_value", base_fv or price))
            except (TypeError, ValueError):
                target_fair_value = base_fv or price
            try:
                raw_upside = summary.get("upside_pct", upside)
                upside_pct = _normalize_pct(raw_upside, "upside_pct")
            except (TypeError, ValueError):
                upside_pct = upside
            logger.info("synthesize one-shot succeeded for %s: action=%s confidence=%.2f", ticker, action, confidence)
        else:
            logger.warning("synthesize: one-shot failed for %s, using data-driven defaults", ticker)

        # Extract prose sections by heading
        if prose:
            def _extract_section(text: str, heading: str) -> str:
                match = re.search(rf'###\s*{heading}\s*\n(.*?)(?=###\s|$)', text, re.DOTALL)
                return match.group(1).strip() if match else ""

            reasoning = {
                "bull_case": _extract_section(prose, "Bull Case") or f"Bull case fair value: ${bull_val:,.2f}" if bull_val else "Bull scenario not available.",
                "bear_case": _extract_section(prose, "Bear Case") or f"Bear case fair value: ${bear_val:,.2f}" if bear_val else "Bear scenario not available.",
                "catalysts": _extract_section(prose, "Catalysts") or "LLM synthesis failed — catalysts not available.",
                "risks": _extract_section(prose, "Risks") or "LLM synthesis failed — risks not available.",
                "valuation_summary": _extract_section(prose, "Valuation Summary") or f"Base DCF EPS fair value: ${target_fair_value:,.2f} (upside {upside:+.1f}%).",
                "peer_position": _extract_section(prose, "Peer Position") or peer_conclusion or "Peer comparison not available.",
                "news_sentiment": _extract_section(prose, "News Sentiment") or truncated_news or "No recent news available.",
            }
        else:
            reasoning = {
                "bull_case": f"Bull case: ${bull_val:,.2f}" if bull_val else "N/A",
                "bear_case": f"Bear case: ${bear_val:,.2f}" if bear_val else "N/A",
                "catalysts": "LLM synthesis failed — check endpoint.",
                "risks": "LLM synthesis failed — check endpoint.",
                "valuation_summary": f"Price ${price:,.2f}, DCF base EPS ${base_fv:,.2f}, upside {upside:+.1f}%.",
                "peer_position": peer_conclusion or "Peer comparison unavailable.",
                "news_sentiment": truncated_news or "No news available.",
            }

        # Ensure target_fair_value is valid
        if not target_fair_value or target_fair_value <= 0:
            target_fair_value = base_fv or price
            upside_pct = (target_fair_value - price) / price if price else 0.0
            logger.info("synthesize: fallback target=$%.2f", target_fair_value)

        logger.info("synthesize_recommendation: %s confidence=%.2f target=$%.2f (%+.1f%%)",
                    action, confidence, target_fair_value, upside_pct * 100)

    except Exception as e:
        logger.error("LLM synthesis failed for '%s': %s", ticker, e, exc_info=True)
        target_fair_value = price
        upside_pct = 0.0
        action = "Hold"
        confidence = 0.3
        reasoning = {k: "LLM synthesis failed -- check LLM endpoint." for k in [
            "bull_case", "bear_case", "catalysts", "risks",
            "valuation_summary", "peer_position", "news_sentiment",
        ]}
        reasoning["valuation_summary"] = f"Price: ${price:,.2f}"

    # Convert peer JSON to PeerMultipleComparison if available
    peer_comparison = PeerMultipleComparison.empty()
    if peer_json:
        try:
            pd_ = json.loads(peer_json)
            peer_comparison = PeerMultipleComparison(
                peer_count=pd_.get("peer_count", 0),
                metric_medians=pd_.get("metric_medians", {}),
                target_values=pd_.get("target_values", {}),
                target_ranks={},
                target_vs_median=pd_.get("target_vs_median", {}),
                conclusion=pd_.get("conclusion", "No peers available."),
            )
        except (json.JSONDecodeError, TypeError):
            pass

    return {
        "result": FundamentalAnalysisResult(
            ticker=ticker,
            company_name=fund.company_name,
            action=action,
            confidence=float(confidence),
            target_fair_value=float(target_fair_value),
            upside_pct=float(upside_pct),
            valuation_summary=valuation_data,
            peer_comparison=peer_comparison,
            key_metrics=key_metrics,
            reasoning=reasoning,
        ),
    }
