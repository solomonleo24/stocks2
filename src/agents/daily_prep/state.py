"""State and result types for the Daily Pre-Market Workflow.

Defines the LangGraph state TypedDict and all per-node result dataclasses
that flow between nodes in the analysis pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from operator import add
from typing import Annotated, Optional, TypedDict


# ====================================================================
# LangGraph State
# ====================================================================

def _merge_errors(left: list, right: list) -> list:
    """Merge error lists (append right to left).

    In sequential mode the graph always concatenates lists. Handles
    legacy state dicts (from the old parallel implementation) for
    backward compatibility.
    """
    if isinstance(right, dict):
        # Legacy format: convert dict to list
        for ticker, msgs in right.items():
            if isinstance(msgs, list):
                left.extend((ticker, msg) for msg in msgs)
            else:
                left.append((ticker, str(msgs)))
    else:
        left.extend(right)
    return left


class DailyState(TypedDict, total=False):
    """Shared state flowing through the daily prep workflow graph.

    Attributes:
        date: Current date string (YYYY-MM-DD).
        tickers: Portfolio tickers to analyze.
        technical: Ticker → TechnicalResult from Node 2a.
        fundamentals: Ticker → FundamentalResult from Node 2b.
        news_sentiment: Ticker → SentimentResult from Node 3.
        synthesis: Ticker → SynthesisResult from Node 4a.
        verdict: Ticker → VerdictResult from Node 4b.
        base_url_b: Server B URL (e.g. http://localhost:8081/v1).
        model_name_b: Server B model path.
        errors: List of (ticker, error_msg) tuples — accumulated by all nodes.
    """

    date: str
    tickers: list[str]
    technical: dict[str, "TechnicalResult"]
    fundamentals: dict[str, "FundamentalResult"]
    news_sentiment: dict[str, "SentimentResult"]
    synthesis: dict[str, "SynthesisResult"]
    verdict: dict[str, "VerdictResult"]
    base_url_b: str
    model_name_b: str
    errors: Annotated[list, _merge_errors]


# ====================================================================
# Node 2a Result — Technical
# ====================================================================

@dataclass
class TechnicalResult:
    """Result of technical analysis for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        signal: "bullish", "neutral", or "bearish".
        strength: Signal strength 0.0-1.0.
        key_levels: Important price levels (supports/resistances).
        raw_summary: Formatted string for downstream nodes.
    """

    ticker: str
    signal: str
    strength: float
    key_levels: list[str]
    raw_summary: str


# ====================================================================
# Node 2b Result — Fundamental
# ====================================================================

@dataclass
class FundamentalResult:
    """Result of fundamental analysis for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        score: Composite health score 0.0-1.0.
        valuation_assessment: "expensive", "fair", "cheap", or "unknown".
        valuation_gap_pct: DCF fair value vs current price (%).
        risk_level: "low", "medium", or "high".
        base_eps_fair_value: Base scenario EPS DCF fair value per share.
        base_eps_upside_pct: Upside from current price (base EPS).
        base_fcf_fair_value: Base scenario FCF DCF fair value per share.
        base_fcf_upside_pct: Upside from current price (base FCF).
        bear_eps_fair_value: Bear scenario EPS DCF fair value.
        bull_eps_fair_value: Bull scenario EPS DCF fair value.
        fcf_yield: Free cash flow yield (%).
        ttm_eps: Trailing twelve months EPS (from yfinance).
        eps_5y_avg: 5-year historical average EPS.
        ttm_vs_avg: TTM EPS vs 5-year average ratio.
        peak_indicator: "HIGH" if TTM >> avg, "NORMAL", "LOW".
        raw_summary: Formatted string for downstream nodes.
    """

    ticker: str
    score: float
    valuation_assessment: str
    valuation_gap_pct: float
    risk_level: str
    base_eps_fair_value: Optional[float] = None
    base_eps_upside_pct: Optional[float] = None
    base_fcf_fair_value: Optional[float] = None
    base_fcf_upside_pct: Optional[float] = None
    bear_eps_fair_value: Optional[float] = None
    bull_eps_fair_value: Optional[float] = None
    fcf_yield: Optional[float] = None
    ttm_eps: Optional[float] = None
    eps_5y_avg: Optional[float] = None
    ttm_vs_avg: Optional[float] = None
    peak_indicator: str = "NORMAL"
    raw_summary: str = ""


# ====================================================================
# Node 3 Result — Sentiment
# ====================================================================

@dataclass
class SentimentResult:
    """Result of sentiment analysis for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        sentiment_score: -1.0 (very bearish) to +1.0 (very bullish).
        summary: One-line summary of sentiment.
        key_catalysts: 2-3 key catalysts or events.
        capitol_net_buys: Net politician buy activity (buys - sells).
        news_source: Source used for news data ("finnhub" or "web_search").
        raw_summary: Formatted string for downstream nodes.
    """

    ticker: str
    sentiment_score: float
    summary: str
    key_catalysts: list[str]
    capitol_net_buys: int
    news_source: str = "finnhub"
    raw_summary: str = ""


# ====================================================================
# Node 4a Result — Synthesis (Narrative)
# ====================================================================

@dataclass
class SynthesisResult:
    """Narrative synthesis for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        narrative: 3-4 sentence summary.
        recent_moves: Price action + volume notes.
        news_highlights: 2-3 news bullet points.
        sentiment_label: "bullish", "neutral", "bearish".
        key_risks: 2-3 risks to watch.
    """

    ticker: str
    narrative: str
    recent_moves: str
    news_highlights: list[str]
    sentiment_label: str
    key_risks: list[str]


# ====================================================================
# Node 4b Result — Verdict (Decision)
# ====================================================================

@dataclass
class VerdictResult:
    """Trading verdict for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        action: "BUY", "SELL", "HOLD", or "WATCH".
        confidence: Decision confidence 0.0-1.0.
        target_price: Recommended target price or None.
        stop_loss: Recommended stop-loss price or None.
        risk_factors: 2-3 specific risk factors.
        rationale: 1-2 sentence rationale for the decision.
    """

    ticker: str
    action: str
    confidence: float
    target_price: Optional[float]
    stop_loss: Optional[float]
    risk_factors: list[str]
    rationale: str
