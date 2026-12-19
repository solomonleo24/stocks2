"""State and data models for the fundamental analysis LangGraph workflow.

Defines the state schema flowing through the analysis graph, plus
structured output models for peer comparison and final recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TypedDict

import numpy as np

from ..fundamentals.dataclass import Fundamental, FinancialRaw
from ..fundamentals.valuation import ValuationMultiples, ValuationSummary


class FundamentalAnalysisState(TypedDict, total=False):
    """State flowing through the fundamental analysis graph.

    Each node returns a partial dict that merges into the overall state.
    Keys not returned by a node retain their prior value.

    Attributes:
        ticker: Target stock ticker symbol.
        stock_price: Current/share price from yfinance.
        beta: Stock beta from yfinance.
        sector: GICS sector classification.
        industry: GICS industry classification.
        target_market_cap: Calculated market cap (price * shares outstanding).
        peer_list: List of peer ticker symbols (discovered via web search).
        target_fundamental: Extracted Fundamental for the target stock.
        target_multiples: ValuationMultiples for the target stock.
        peer_fundamentals: Dict of peer ticker → Fundamental.
        news_summary: Compiled news/market sentiment summary string.
        peer_comparison: PeerMultipleComparison dataclass or None.
        valuation_summary: ValuationSummary (bear/base/bull DCF+FCF) or None.
        result: Final FundamentalAnalysisResult or None.
        base_url: LLM server base URL for LangChain ChatOpenAI clients.
        model_name: LLM model name for LangChain ChatOpenAI clients.
    """

    ticker: str
    stock_price: float
    beta: float
    sector: str
    industry: str
    target_market_cap: float
    peer_list: list[str]
    target_fundamental: Optional[Fundamental]
    previous_financials: Optional[FinancialRaw]  # Previous year's FinancialRaw for ΔWC calculation
    target_multiples: Optional[ValuationMultiples]
    peer_fundamentals: dict[str, Fundamental]
    news_summary: str
    peer_comparison: Optional["PeerMultipleComparison"]
    valuation_summary: Optional[ValuationSummary]
    result: Optional["FundamentalAnalysisResult"]
    base_url: str
    model_name: str


@dataclass
class PeerMultipleComparison:
    """Structured peer multiple comparison.

    Computed by comparing the target's valuation multiples against
    medians of peer multiples. Ranks and premiums/discounts are
    calculated in Python (numpy) for deterministic results.
    The LLM writes only the 2–3 sentence conclusion.

    Attributes:
        peer_count: Number of peers used for comparison.
        metric_medians: Median valuation multiple across peers.
            Keys: pe_ratio, ev_ebitda, pfcf, ev_revenue, fcf_yield.
        target_values: Target's valuation multiples for the same metrics.
        target_ranks: Rank of target within the peer set (1=lowest/cheapest).
        target_vs_median: Premium/discount vs. peer median in percent.
        conclusion: 2–3 sentence narrative from the LLM.
    """

    peer_count: int
    metric_medians: dict[str, float]
    target_values: dict[str, float]
    target_ranks: dict[str, int]
    target_vs_median: dict[str, float]
    conclusion: str = ""

    def to_dict(self) -> dict:
        """Return as a plain dictionary for JSON serialization."""
        return {
            "peer_count": self.peer_count,
            "metric_medians": {k: round(v, 2) for k, v in self.metric_medians.items()},
            "target_values": {k: round(v, 2) for k, v in self.target_values.items()},
            "target_ranks": self.target_ranks,
            "target_vs_median": {k: round(v, 1) for k, v in self.target_vs_median.items()},
            "conclusion": self.conclusion,
        }

    @staticmethod
    def empty() -> "PeerMultipleComparison":
        """Return an empty PeerMultipleComparison for graceful degradation."""
        return PeerMultipleComparison(
            peer_count=0,
            metric_medians={},
            target_values={},
            target_ranks={},
            target_vs_median={},
            conclusion="No peers available for comparison.",
        )


@dataclass
class FundamentalAnalysisResult:
    """Structured output of the complete fundamental analysis.

    Produced by the synthesize_recommendation node after the LLM
    has evaluated all accumulated context (fundamentals, valuation,
    peer comparison, news sentiment).

    Attributes:
        ticker: Stock ticker symbol.
        company_name: Company display name.
        action: Trading recommendation — "Buy" | "Sell" | "Hold" | "Watch".
        confidence: Confidence score from 0.0 to 1.0.
        target_fair_value: Base-case fair value per share (float).
        upside_pct: Percentage upside/downside from current price.
        valuation_summary: Dict of bear/base/bull scenarios, each with
            fair_value_per_share and upside_pct for 5-year horizon.
        peer_comparison: PeerMultipleComparison dataclass.
        key_metrics: Curated dict of revenue, margins, FCF, debt ratios,
            and market multiples.
        reasoning: Dict of 7 reasoning sections — bull_case, bear_case,
            catalysts, risks, valuation_summary, peer_position, news_sentiment.
    """

    ticker: str
    company_name: str
    action: str
    confidence: float
    target_fair_value: float
    upside_pct: float
    valuation_summary: dict
    peer_comparison: PeerMultipleComparison
    key_metrics: dict
    reasoning: dict

    def to_dict(self) -> dict:
        """Return as a plain dictionary for JSON serialization."""
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "action": self.action,
            "confidence": self.confidence,
            "target_fair_value": round(self.target_fair_value, 2),
            "upside_pct": round(self.upside_pct * 100, 1),
            "valuation_summary": self.valuation_summary,
            "peer_comparison": self.peer_comparison.to_dict(),
            "key_metrics": self.key_metrics,
            "reasoning": self.reasoning,
        }
