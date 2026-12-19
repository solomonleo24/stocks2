"""LangGraph workflow: Research Agent — recent news and market activity.

Scrapes aggregator sites and news sources for the latest information
about a company. Produces a concise summary of what's happening now.

Graph structure::

    [START] ──▶ [fetch_aggregator_news] ──┐
                       │                   │
    [START] ──▶ [fetch_analysis_news] ────┤──▶ [compile_summary] ──▶ [END]

Two search nodes run in parallel, then converge on a single LLM
compilation node.

Slot Architecture
-----------------

This agent does NOT manage its own llama-server.  Instead, it receives
a ``base_url`` from the orchestrator (via ``LlamaServerManager``) and
sends its request to the shared server.  The server's cont-batching
engine automatically assigns the request to an available slot.

Usage::

    from src.agents.server_manager import LlamaServerManager
    from src.agents.research_agent import run_research_agent

    manager = LlamaServerManager()  # 2 slots default
    base_url = manager.base_url

    result = run_research_agent("AAPL", base_url=base_url)
    print(result["news_summary"])

    manager.stop()
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.agents.prompts import RESEARCH_SYSTEM_PROMPT, RESEARCH_USER_PROMPT
from src.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ResearchState(TypedDict, total=False):
    """State flowing through the research agent graph."""

    ticker: str
    news_results: str
    analysis_results: str
    news_summary: str
    base_url: str
    model_name: str


# ---------------------------------------------------------------------------
# Search nodes
# ---------------------------------------------------------------------------

def fetch_aggregator_news(state: ResearchState) -> ResearchState:
    """Search for recent news headlines about the ticker.

    Uses DuckDuckGo News engine for time-sensitive, headline-focused results.
    Also searches Yahoo Finance and MarketWatch for ticker-specific news.
    """
    from src.web_search import SearchMode, tool_web_search

    ticker = state["ticker"]
    logger.info("fetch_aggregator_news: fetching headlines for '%s'", ticker)

    # DuckDuckGo news
    raw = tool_web_search(ticker, mode=SearchMode.HEADLINES.value, max_results=10)

    # Yahoo Finance news
    yf_news = tool_web_search(
        f"{ticker} site:finance.yahoo.com news",
        mode=SearchMode.HEADLINES.value,
        max_results=5,
    )

    # MarketWatch
    mw_news = tool_web_search(
        f"{ticker} site:marketwatch.com",
        mode=SearchMode.HEADLINES.value,
        max_results=5,
    )

    combined = f"=== DUCKDUCKGO NEWS ({raw.count('  [')} results) ===\n{raw}\n\n"
    combined += f"=== YAHOO FINANCE ({yf_news.count('  [')} results) ===\n{yf_news}\n\n"
    combined += f"=== MARKETWATCH ({mw_news.count('  [')} results) ===\n{mw_news}"

    return {"news_results": combined}


def fetch_analysis_news(state: ResearchState) -> ResearchState:
    """Search for financial analysis and equity research about the ticker.

    Uses DuckDuckGo web search with analysis-specific query construction
    (includes "financial analysis", "equity research", "deep dive").
    """
    from src.web_search import SearchMode, tool_web_search

    ticker = state["ticker"]
    logger.info("fetch_analysis_news: fetching analysis for '%s'", ticker)
    raw = tool_web_search(ticker, mode=SearchMode.ANALYSIS.value, max_results=8)

    # Also search for recent earnings updates
    earnings = tool_web_search(
        f"{ticker} earnings latest quarter revenue",
        mode=SearchMode.HEADLINES.value,
        max_results=5,
    )

    combined = f"=== ANALYSIS ({raw.count('  [')} results) ===\n{raw}\n\n"
    combined += f"=== EARNINGS NEWS ({earnings.count('  [')} results) ===\n{earnings}"

    return {"analysis_results": combined}


# ---------------------------------------------------------------------------
# Compile node
# ---------------------------------------------------------------------------

def compile_summary(
    state: ResearchState, **kwargs
) -> ResearchState:
    """Call the local LLM to compile search results into a concise news summary.

    The LLM client connects to the shared server via ``base_url`` provided
    by the orchestrator's ``LlamaServerManager``.  The server's cont-batching
    engine assigns this request to an available slot.

    Falls back gracefully: if a search branch returned empty results,
    the prompt includes a "(No results)" marker and the LLM still runs.

    Args:
        state: Graph state with search results, base_url, and model_name.

    Returns:
        Graph state with compiled news summary.
    """
    ticker = state["ticker"]
    base_url = state.get("base_url", settings.llama_cpp.base_url)
    model_name = state.get("model_name", settings.llama_cpp.model)
    news = state.get("news_results", "") or "(No results)"
    analysis = state.get("analysis_results", "") or "(No results)"

    user_prompt = RESEARCH_USER_PROMPT.format(
        ticker=ticker,
        news_count=_count_hits(news),
        analysis_count=_count_hits(analysis),
        news_results=_format_headlines(news),
        analysis_results=_format_headlines(analysis),
    )

    # Use shared server — model name must match what the server registered
    llm = ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=settings.llama_cpp.api_key,
        temperature=0.2,
        max_tokens=2048,
    )

    response = llm.invoke([
        SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    logger.info(
        "compile_summary: compiled for '%s' (%d chars)",
        ticker, len(response.content),
    )
    return {"news_summary": response.content}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_hits(raw: str) -> int:
    """Count the number of result entries in raw search output."""
    return raw.count("  [")


def _format_headlines(raw: str) -> str:
    """Extract title, URL, snippet from raw search output.

    Each result in the raw output looks like::

        [1] Some Headline
            URL: https://...
            Snippet: Some text...
            Source: Reuters
            Date: 2026-12-15

    Returns formatted headline text, or "(No results)" if input is empty.
    """
    lines = raw.splitlines()
    entries: list[str] = []
    current: dict[str, str] = {}

    entry_pattern = re.compile(r"^\[(\d+)\]\s*(.*)")

    for line in lines:
        stripped = line.strip()

        match = entry_pattern.match(stripped)
        if match:
            if current:
                entries.append(_render_entry(current))
            current = {
                "title": match.group(2),
                "url": "",
                "snippet": "",
                "source": "",
                "date": "",
            }
        elif stripped.startswith("URL:"):
            current["url"] = stripped.split("URL:", 1)[1].strip()
        elif stripped.startswith("Snippet:"):
            current["snippet"] = stripped.split("Snippet:", 1)[1].strip()
        elif stripped.startswith("Source:"):
            current["source"] = stripped.split("Source:", 1)[1].strip()
        elif stripped.startswith("Date:"):
            current["date"] = stripped.split("Date:", 1)[1].strip()

    if current and any(current.values()):
        entries.append(_render_entry(current))

    return "\n".join(entries) if entries else "(No results)"


def _render_entry(entry: dict[str, str]) -> str:
    """Format a single search result entry for the LLM prompt."""
    parts = [entry.get("title", "")]
    if entry.get("source"):
        parts.append(f"[{entry['source']}]")
    if entry.get("date"):
        parts.append(f"({entry['date']})")
    line = " ".join(parts)
    if entry.get("snippet"):
        line += f"\n  → {entry['snippet']}"
    if entry.get("url"):
        line += f"\n  URL: {entry['url']}"
    return line


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    """Construct the LangGraph state machine.

    Graph layout::

        fetch_aggregator_news  ──┐
                                  ├──▶ compile_summary ──▶ END
        fetch_analysis_news  ───┘

    The ``base_url`` and ``model_name`` fields are part of
    ``ResearchState`` and flow through the graph via state.

    Returns:
        Compiled LangGraph workflow.
    """
    workflow = StateGraph(ResearchState)

    workflow.add_node("fetch_aggregator_news", fetch_aggregator_news)
    workflow.add_node("fetch_analysis_news", fetch_analysis_news)
    workflow.add_node("compile_summary", compile_summary)

    # Two parallel branches converge on compile_summary
    workflow.add_edge(START, "fetch_aggregator_news")
    workflow.add_edge(START, "fetch_analysis_news")
    workflow.add_edge("fetch_aggregator_news", "compile_summary")
    workflow.add_edge("fetch_analysis_news", "compile_summary")
    workflow.add_edge("compile_summary", END)

    return workflow


_graph = _build_graph().compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_research_agent(
    ticker: str,
    base_url: str = settings.llama_cpp.base_url,
    model_name: str = "",  # empty = use settings.llama_cpp.model
    recursion_limit: int = 25,
) -> dict:
    """Run the research agent for a given ticker.

    The agent connects to the shared llama-server (managed by the
    orchestrator via ``LlamaServerManager``) and receives a slot
    automatically via cont-batching.

    Args:
        ticker: Ticker symbol (e.g. "AAPL", "NVDA").
        base_url: Shared server URL. Defaults to ``settings.llama_cpp.base_url``
            (current default: http://localhost:8080/v1).  Pass
            ``manager.base_url`` from ``LlamaServerManager`` for slot-based
            parallel execution.
        model_name: Model name to send in the request. For slot-based
            execution, use ``manager.model_name`` (the full model path).
            Falls back to ``settings.llama_cpp.model`` if empty.
        recursion_limit: LangGraph safety limit (default 25).

    Returns:
        Dict with keys:
            - ticker: the input ticker symbol
            - news_results: raw aggregated search output
            - analysis_results: raw analysis search output
            - news_summary: compiled executive summary (str)
    """
    if not model_name:
        model_name = settings.llama_cpp.model

    initial_state: ResearchState = {
        "ticker": ticker,
        "news_results": "",
        "analysis_results": "",
        "news_summary": "",
        "base_url": base_url,
        "model_name": model_name,
    }

    return _graph.invoke(initial_state, {
        "recursion_limit": recursion_limit,
    })


def print_research_agent_output(
    ticker: str,
    base_url: str = settings.llama_cpp.base_url,
    model_name: str = "",
    debug: bool = False,
) -> str:
    """Run the research agent and save results to markdown.

    By default writes a markdown report to ``src/agents/ticker_news/<TICKER>_research.md``
    and prints only a brief summary to stdout.  When ``debug=True``, all
    search results and server logs are printed as well.

    Args:
        ticker: Ticker symbol.
        base_url: Shared server URL (same default as ``run_research_agent``).
        model_name: Model name (same default as ``run_research_agent``).
        debug: If True, print full search results to stdout.

    Returns:
        Path to the saved markdown file.
    """
    from datetime import datetime

    result = run_research_agent(ticker, base_url=base_url, model_name=model_name)
    ticker_upper = result["ticker"].upper()

    # Build markdown content
    lines: list[str] = []
    lines.append(f"# Research Report — {ticker_upper}")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Model:** {result.get('model_name', 'N/A')}")
    lines.append("")

    for label, key in [
        ("## Recent News", "news_results"),
        ("## Analysis & Earnings", "analysis_results"),
    ]:
        text = result.get(key, "")
        count = text.count("  [") if text else 0
        lines.append(f"{label} ({count} results)")
        lines.append("")
        if text:
            lines.append(text)
        else:
            lines.append("*No results.*")
        lines.append("")

    lines.append("## Executive Summary")
    lines.append("")
    lines.append(result.get("news_summary", "*No summary available.*"))
    lines.append("")

    # Save to file
    output_dir = Path(__file__).parent / "ticker_news"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{ticker_upper}_research.md"
    output_path.write_text("\n".join(lines))

    # Stdout — brief summary
    summary = result.get("news_summary", "")
    word_count = len(summary.split()) if summary else 0
    print(f"[{ticker_upper}] Summary: {word_count} words → {output_path}")

    if debug:
        print(f"\n{'='*70}")
        print(f"  RESEARCH AGENT — {ticker_upper}")
        print(f"{'='*70}")

        for label, key in [
            ("RECENT NEWS", "news_results"),
            ("ANALYSIS & EARNINGS", "analysis_results"),
        ]:
            text = result.get(key, "")
            count = text.count("  [") if text else 0
            print(f"\n── {label} ({count} results) ──")
            print(text[:2000] if len(text) > 2000 else text)
            print(f"{'─'*70}")

        print(f"\n  SUMMARY")
        print(f"{'─'*70}")
        print(f"\n{summary}\n")

    return str(output_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Research Agent — recent news and market activity")
    parser.add_argument("ticker", nargs="?", default="NFLX", help="Ticker symbol (default: NFLX)")
    parser.add_argument("--debug", action="store_true", help="Print full search results to stdout")
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    from src.agents.server_manager import LlamaServerManager

    with LlamaServerManager() as manager:
        print_research_agent_output(
            args.ticker.upper(),
            base_url=manager.base_url,
            model_name=manager.model_name,
            debug=args.debug,
        )
