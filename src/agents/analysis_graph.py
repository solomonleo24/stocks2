"""LangGraph workflow construction and public API for fundamental analysis.

Builds a StateGraph with 8 nodes that orchestrate the full fundamental
analysis pipeline: fetch price → identify peers → extract fundamentals →
research → peer comparison → valuation → synthesize recommendation.

Public API:
    from src.agents.analysis_graph import run_fundamental_analysis, save_analysis_report
    result = run_fundamental_analysis("AAPL", base_url="...")
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from langgraph.graph import END, START, StateGraph

from .analysis_nodes import (
    compare_peer_multiples,
    extract_peer_fundamentals,
    extract_target_fundamentals,
    fetch_stock_price,
    identify_peers,
    run_research_agent_node,
    run_valuation,
    synthesize_recommendation,
)
from .analysis_state import (
    FundamentalAnalysisState,
    FundamentalAnalysisResult,
)

logger = logging.getLogger(__name__)

# Default LLM endpoint — overridden by run_fundamental_analysis() caller
DEFAULT_LLM_BASE_URL = "http://localhost:8080/v1"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    """Construct the LangGraph state machine for fundamental analysis.

    Graph layout::

        START ──▶ fetch_stock_price ──▶ identify_peers ──┬──▶ extract_target_fundamentals ──┐
                                                         │                               │
                                                         │                               ├──▶ compare_peer_multiples ──┐
                                                         │                               │                                │
                                                         │                               │                                │
                                                         ├──▶ extract_peer_fundamentals ─┘                                │
                                                         │                                                                      │
                                                         └──▶ run_research_agent_node ─────────────────────────────────────────┤
                                                                                                                                │
                                                                                                                         synthesize_recommendation ──▶ END
                                                                                                                                │
                                                                                                                     run_valuation ────────┘

    The workflow has two convergence points (barriers):

    1. compare_peer_multiples waits for BOTH:
       - extract_target_fundamentals
       - extract_peer_fundamentals
    2. synthesize_recommendation waits for ALL three parallel branches:
       - compare_peer_multiples (target + peer fundamentals)
       - run_valuation (DCF/FCF calculation)
       - run_research_agent_node (news/sentiment)

    Returns:
        Compiled LangGraph workflow.
    """
    workflow = StateGraph(FundamentalAnalysisState)

    # Add all 8 nodes
    workflow.add_node("fetch_stock_price", fetch_stock_price)
    workflow.add_node("identify_peers", identify_peers)
    workflow.add_node("extract_target_fundamentals", extract_target_fundamentals)
    workflow.add_node("extract_peer_fundamentals", extract_peer_fundamentals)
    workflow.add_node("run_research_agent_node", run_research_agent_node)
    workflow.add_node("compare_peer_multiples", compare_peer_multiples)
    workflow.add_node("run_valuation", run_valuation)
    workflow.add_node("synthesize_recommendation", synthesize_recommendation)

    # Define edges
    workflow.add_edge(START, "fetch_stock_price")
    workflow.add_edge("fetch_stock_price", "identify_peers")
    workflow.add_edge("identify_peers", "extract_target_fundamentals")
    workflow.add_edge("identify_peers", "extract_peer_fundamentals")
    workflow.add_edge("identify_peers", "run_research_agent_node")
    workflow.add_edge("extract_target_fundamentals", "run_valuation")

    # Barrier 1: compare_peer_multiples waits for BOTH target + peer fundamentals
    workflow.add_edge(["extract_target_fundamentals", "extract_peer_fundamentals"],
                      "compare_peer_multiples")

    # Barrier 2: synthesize_recommendation waits for ALL three parallel branches
    workflow.add_edge(["compare_peer_multiples", "run_valuation",
                       "run_research_agent_node"],
                      "synthesize_recommendation")

    workflow.add_edge("synthesize_recommendation", END)

    return workflow


_graph = _build_graph().compile()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_fundamental_analysis(
    ticker: str,
    base_url: str = DEFAULT_LLM_BASE_URL,
    model_name: str = "",
    recursion_limit: int = 50,
    peer_list: Optional[list[str]] = None,
) -> FundamentalAnalysisResult:
    """Run the complete fundamental analysis workflow for a ticker.

    This is the main entry point. It initializes the graph state with
    the ticker and LLM configuration, then invokes the compiled LangGraph.

    Args:
        ticker: Stock ticker symbol (e.g., "AAPL", "MSFT").
        base_url: LLM server base URL for LangChain ChatOpenAI clients.
            Defaults to http://localhost:8080/v1.
        model_name: Model name for the LLM. Empty string uses the
            default model configured in settings.
        recursion_limit: LangGraph safety limit (default 50 for the
            larger fundamental analysis graph).
        peer_list: Optional list of peer tickers. If provided,
            skips the web-search peer discovery step.

    Returns:
        FundamentalAnalysisResult with action, confidence, valuation,
        peer comparison, key metrics, and reasoning sections.

    Raises:
        ValueError: If the ticker is empty.
    """
    if not ticker:
        raise ValueError("Ticker symbol is required")

    initial_state: FundamentalAnalysisState = {
        "ticker": ticker.upper(),
        "stock_price": 0.0,
        "beta": 1.0,
        "sector": "",
        "industry": "",
        "target_market_cap": 0.0,
        "peer_list": peer_list or [],
        "target_fundamental": None,
        "target_multiples": None,
        "peer_fundamentals": {},
        "news_summary": "",
        "peer_comparison": None,
        "valuation_summary": None,
        "result": None,
        "base_url": base_url,
        "model_name": model_name,
    }

    logger.info("run_fundamental_analysis: starting for '%s'", ticker.upper())
    result = _graph.invoke(initial_state, {
        "recursion_limit": recursion_limit,
    })

    final_result = result.get("result")
    if final_result is None:
        logger.error("run_fundamental_analysis: graph completed but no result produced")
        raise RuntimeError("Fundamental analysis graph completed without producing a result")

    logger.info(
        "run_fundamental_analysis: %s %s action=%s confidence=%.2f target=$%.2f (%+.1f%%)",
        ticker.upper(), final_result.company_name,
        final_result.action, final_result.confidence,
        final_result.target_fair_value, final_result.upside_pct * 100,
    )

    return final_result


def save_analysis_report(
    result: FundamentalAnalysisResult,
    output_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    """Save the analysis result as markdown + JSON sidecar files.

    Creates a formatted markdown report with tables for key metrics,
    valuation scenarios, and peer comparison. Also saves a JSON
    sidecar for programmatic access.

    Args:
        result: The FundamentalAnalysisResult to save.
        output_dir: Output directory. Defaults to
            ``src/agents/ticker_news/``.

    Returns:
        Tuple of (markdown_path, json_path).
    """
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "agents" / "ticker_news"

    output_dir.mkdir(parents=True, exist_ok=True)

    ticker = result.ticker
    md_path = output_dir / f"{ticker}_fundamental_analysis.md"
    json_path = output_dir / f"{ticker}_fundamental_analysis.json"

    # Build markdown content
    lines: list[str] = []
    lines.append(f"# Fundamental Analysis — {ticker}")
    lines.append("")
    lines.append(f"**Company:** {result.company_name}")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Action:** {result.action}  |  **Confidence:** {result.confidence:.0%}  |  **Target:** ${result.target_fair_value:,.2f}  |  **Upside:** {result.upside_pct:+.1%}")
    lines.append("")

    # Key Metrics — stock multiples vs peer medians
    lines.append("## Key Metrics")
    lines.append("")
    km = result.key_metrics

    # Financial health metrics
    health_labels = {
        "revenue": ("Revenue ($B)", lambda v: f"${v:,.2f}B"),
        "net_margin": ("Net Margin (%)", lambda v: f"{v:.1f}%"),
        "fcf_margin": ("FCF Margin (%)", lambda v: f"{v:.1f}%"),
        "roic": ("ROIC (%)", lambda v: f"{v:.1f}%"),
        "debt_to_equity": ("Debt / Equity", lambda v: f"{v}"),
        "beta": ("Beta", lambda v: f"{v}"),
    }
    if health_labels:
        lines.append("### Financial Profile")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for key, (label, fmt) in health_labels.items():
            val = km.get(key)
            if val is not None:
                lines.append(f"| {label} | {fmt(val)} |")
        lines.append("")

    # Valuation multiples vs peers
    peer = result.peer_comparison
    if peer.metric_medians:
        lines.append("### Valuation Multiples")
        lines.append("")
        lines.append("| Metric | Stock | Peer Median | Premium / Discount |")
        lines.append("|--------|-------|-------------|-------------------|")
        for metric in ["pe_ratio", "ev_ebitda", "pfcf", "ev_revenue"]:
            target = peer.target_values.get(metric)
            median = peer.metric_medians.get(metric)
            vs_med = peer.target_vs_median.get(metric)
            if target is not None and median is not None:
                if metric == "fcf_yield":
                    lines.append(f"| {metric} | {target:.2f} | {median:.2f} | {vs_med:+.1f}% |")
                else:
                    lines.append(f"| {metric} | {target:.2f} | {median:.2f} | {vs_med:+.1f}% |")
        lines.append("")

    # Valuation Scenarios
    lines.append("## Valuation Scenarios (m=∞, smooth g1→g2 transition)")
    lines.append("")
    lines.append("| Scenario | Method | Fair Value | Upside/Downside | g1 | g2 | d |")
    lines.append("|----------|--------|-----------|-----------------|-----|-----|-----|")
    vs_data = result.valuation_summary
    if isinstance(vs_data, dict):
        for scenario in ("bear", "base", "bull"):
            sdata = vs_data.get(scenario, {})
            if isinstance(sdata, dict):
                for method, mdata in sdata.items():
                    if isinstance(mdata, dict):
                        fv = mdata.get("fair_value_per_share", 0)
                        ups = mdata.get("upside_percent", 0)
                        g1 = mdata.get("g1_pct", 0)
                        g2 = mdata.get("g2_pct", 0)
                        d = mdata.get("d_pct", 0)
                        lines.append(f"| {scenario.title()} | {method} | ${fv:,.2f} | {ups:+.1%} | {g1:.1f}% | {g2:.1f}% | {d:.1f}% |")
    else:
        # Legacy flat format
        for scenario in ("bear", "base", "bull"):
            sdata = vs_data.get(scenario, {})
            fv = sdata.get("fair_value_per_share", 0)
            ups = sdata.get("upside_pct", 0)
            lines.append(f"| {scenario.title()} | - | ${fv:,.2f} | {ups:+.1f}% | - | - | - |")
    lines.append("")

    # Peer Comparison
    lines.append("## Peer Comparison")
    lines.append("")
    peer = result.peer_comparison
    lines.append(f"**{peer.peer_count} peers** analyzed.")
    lines.append("")

    if peer.metric_medians:
        lines.append("### Valuation Multiples")
        lines.append("")
        lines.append("| Metric | Peer Median | Target | Premium/Discount |")
        lines.append("|--------|------------|--------|------------------|")
        for metric, median in peer.metric_medians.items():
            target = peer.target_values.get(metric, 0)
            vs_med = peer.target_vs_median.get(metric, 0)
            lines.append(f"| {metric} | {median:.2f} | {target:.2f} | {vs_med:+.1f}% |")
        lines.append("")

    lines.append(f"> {peer.conclusion}")
    lines.append("")

    # Reasoning
    lines.append("## Analysis")
    lines.append("")

    reasoning = result.reasoning
    if reasoning.get("bull_case"):
        lines.append(f"### Bull Case\n{reasoning['bull_case']}\n")
    if reasoning.get("bear_case"):
        lines.append(f"### Bear Case\n{reasoning['bear_case']}\n")
    if reasoning.get("catalysts"):
        lines.append(f"### Catalysts\n{reasoning['catalysts']}\n")
    if reasoning.get("risks"):
        lines.append(f"### Risks\n{reasoning['risks']}\n")
    if reasoning.get("valuation_summary"):
        lines.append(f"### Valuation Summary\n{reasoning['valuation_summary']}\n")
    if reasoning.get("peer_position"):
        lines.append(f"### Peer Position\n{reasoning['peer_position']}\n")
    if reasoning.get("news_sentiment"):
        lines.append(f"### News Sentiment\n{reasoning['news_sentiment']}\n")

    # Save
    md_content = "\n".join(lines)
    md_path.write_text(md_content)
    json_path.write_text(json.dumps(result.to_dict(), indent=2, default=str))

    logger.info("save_analysis_report: %s (%d chars)", md_path, len(md_content))
    return md_path, json_path
