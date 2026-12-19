"""Formatting utilities for the Daily Pre-Market Workflow.

These functions convert result objects into compact, human-readable
strings that are used as inputs to LLM prompts in downstream nodes.
All formatting is pure Python — no LLM calls here.
"""

from __future__ import annotations

from typing import Optional

from src.capitol.models import AssetStats

from .state import FundamentalResult, SentimentResult, TechnicalResult


# ====================================================================
# Node 2a formatting
# ====================================================================

def format_technical_summary(result: TechnicalResult, current_price: Optional[float] = None) -> str:
    """Format a TechnicalResult into a compact summary string.

    Produces ~60 chars:
        RSI {rsi:.0f} ({label}) | MACD {signal} | BB {bb_pct:.0%} | ATR {atr:.2f}

    Args:
        result: TechnicalResult from Node 2a.
        current_price: Current stock price (optional, for context).

    Returns:
        Compact formatted string for downstream nodes.
    """
    signal = result.signal.capitalize() if result.signal else "Neutral"
    price_str = f" @ ${current_price:.2f}" if current_price else ""
    levels_str = ""
    if result.key_levels:
        levels_str = f" | Levels: {', '.join(result.key_levels[:3])}"

    return f"[{result.ticker}] Signal: {signal} ({result.strength:.0%}){price_str}{levels_str}"


# ====================================================================
# Node 2b formatting
# ====================================================================

def format_fundamental_summary(result: FundamentalResult) -> str:
    """Format a FundamentalResult into a compact summary string.

    Produces ~80 chars:
        P/E {pe:.1f} ({assessment}) | DCF gap {gap:+.1f}% | ROE {roe:.0f}% | D/E {de:.2f}

    Args:
        result: FundamentalResult from Node 2b.

    Returns:
        Compact formatted string for downstream nodes.
    """
    assessment = result.valuation_assessment.capitalize() if result.valuation_assessment else "Unknown"
    gap = result.valuation_gap_pct
    risk = result.risk_level.capitalize() if result.risk_level else "Medium"

    return (
        f"[{result.ticker}] Score: {result.score:.0%} | "
        f"Valuation: {assessment} (gap {gap:+.1f}%) | "
        f"Risk: {risk}"
    )


# ====================================================================
# Node 3 formatting
# ====================================================================

def format_sentiment_result(result: SentimentResult) -> str:
    """Format a SentimentResult into a compact summary string.

    Produces ~60 chars:
        Sentiment {label} ({score:+.1f}) | {catalysts_str}

    Args:
        result: SentimentResult from Node 3.

    Returns:
        Compact formatted string for downstream nodes.
    """
    if result.sentiment_score > 0.2:
        label = "Bullish"
    elif result.sentiment_score < -0.2:
        label = "Bearish"
    else:
        label = "Neutral"

    catalysts_str = ""
    if result.key_catalysts:
        catalysts_str = f" | Cats: {'; '.join(result.key_catalysts[:2])}"

    capitol_str = ""
    if result.capitol_net_buys != 0:
        sign = "+" if result.capitol_net_buys > 0 else ""
        capitol_str = f" | Capitol: {sign}{result.capitol_net_buys}"

    return f"[{result.ticker}] Sentiment: {label} ({result.sentiment_score:+.2f}){catalysts_str}{capitol_str}"


def format_sentiment_input(
    headlines: list,
    analysis: list,
    investor_comms: list,
    capitol: Optional[AssetStats],
    tech_signal: str,
    fund_score: float,
) -> str:
    """Format sentiment data into a structured prompt string.

    Combines search results and capitol data into one formatted string
    that gets fed into the sentiment LLM prompt.

    Args:
        headlines: List of SearchHit from headlines search.
        analysis: List of SearchHit from analysis search.
        investor_comms: List of SearchHit from investor comms search.
        capitol: Capitol trades stats for the ticker, or None.
        tech_signal: Technical signal string (bullish/neutral/bearish).
        fund_score: Fundamental score (0.0-1.0).

    Returns:
        Formatted prompt input string.
    """
    lines = [
        f"Technical signal: {tech_signal}",
        f"Fundamental score: {fund_score:.2f}",
    ]

    if headlines:
        lines.append("\nHEADLINES:")
        for hit in headlines[:5]:
            lines.append(f"  - {hit.title} ({hit.source})")

    if analysis:
        lines.append("\nANALYSIS:")
        for hit in analysis[:3]:
            lines.append(f"  - {hit.title}")

    if investor_comms:
        lines.append("\nINVESTOR COMM:")
        for hit in investor_comms[:2]:
            lines.append(f"  - {hit.title}")

    if capitol:
        lines.append(
            f"\nCAPITOL TRADES (90d): buys={capitol.buys}, sells={capitol.sells}, "
            f"ratio={capitol.buy_sell_ratio:.2f}"
        )

    return "\n".join(lines)


# ====================================================================
# Node 4a formatting
# ====================================================================

def format_synthesis_input(
    tech_summary: str,
    fund_summary: str,
    sent_summary: str,
) -> str:
    """Format all three upstream summaries into one combined string.

    Args:
        tech_summary: Formatted TechnicalResult string.
        fund_summary: Formatted FundamentalResult string.
        sent_summary: Formatted SentimentResult string.

    Returns:
        Combined prompt string for the synthesis LLM.
    """
    return (
        f"{tech_summary}\n"
        f"{fund_summary}\n"
        f"{sent_summary}"
    )


# ====================================================================
# Node 4b formatting
# ====================================================================

def format_verdict_input(
    ticker: str,
    signal: str,
    strength: float,
    score: float,
    valuation_gap_pct: float,
    sentiment_score: float,
    risk_level: str = "medium",
) -> str:
    """Format structured numbers for the verdict LLM prompt.

    Produces a compact key-value listing of the hard numbers
    that the verdict node uses to make trading decisions.

    Args:
        ticker: Stock ticker symbol.
        signal: Technical signal (bullish/neutral/bearish).
        strength: Technical strength 0.0-1.0.
        score: Fundamental score 0.0-1.0.
        valuation_gap_pct: DCF gap percentage.
        sentiment_score: Sentiment score -1.0 to +1.0.
        risk_level: Low/medium/high risk assessment.

    Returns:
        Formatted numbers string for the verdict LLM prompt.
    """
    return (
        f"Ticker: {ticker}\n"
        f"  Technical: signal={signal}, strength={strength:.2f}\n"
        f"  Fundamental: score={score:.2f}, valuation_gap={valuation_gap_pct:+.1f}%\n"
        f"  Sentiment: score={sentiment_score:+.2f}\n"
        f"  Risk: {risk_level}"
    )
