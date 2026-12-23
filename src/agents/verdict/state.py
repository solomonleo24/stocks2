"""State and result types for the Verdict Workflow.

Defines the LangGraph state TypedDict and the per-node result dataclasses
that flow through the compressed analysis pipeline:

    technical → fundamental → news → verdict → output

Only the verdict node calls an LLM (one call per ticker). All data
nodes are pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Optional, TypedDict

from src.fundamentals.cycle import CycleProfile
from src.fundamentals.runway import CashRunway

# Allowed verdict vocabulary
VERDICT_INVEST = "INVEST"
VERDICT_DISTRESSED = "DISTRESSED"
VERDICT_WATCH = "WATCH"
VALID_VERDICTS = (VERDICT_INVEST, VERDICT_DISTRESSED, VERDICT_WATCH)

# Triage buckets (derived from verdict + deterministic cycle profile):
#   DISTRESSED      — survival risk; rejected for the value flow
#   INVEST          — verdict agent says worth deeper study
#   CYCLICAL_TROUGH — depressed earnings with cash intact (deep-dive)
#   WATCH           — mixed signals or missing data
BUCKET_DISTRESSED = "DISTRESSED"
BUCKET_INVEST = "INVEST"
BUCKET_CYCLICAL_TROUGH = "CYCLICAL_TROUGH"
BUCKET_WATCH = "WATCH"
VALID_BUCKETS = (BUCKET_DISTRESSED, BUCKET_INVEST, BUCKET_CYCLICAL_TROUGH, BUCKET_WATCH)


# ====================================================================
# LangGraph State
# ====================================================================

def _merge_errors(left: list, right: list) -> list:
    """Merge error lists (append right to left) across nodes."""
    left.extend(right)
    return left


class VerdictState(TypedDict, total=False):
    """Shared state flowing through the verdict workflow graph.

    Attributes:
        date: Current date string (YYYY-MM-DD).
        tickers: Ticker symbols to analyze.
        technical: Ticker → TechnicalResult from the technical node.
        fundamentals: Ticker → FundamentalResult from the fundamental node.
        news: Ticker → NewsResult from the news node.
        verdicts: Ticker → VerdictResult from the verdict node.
        base_url: LLM server URL (Server B, 7B model).
        model_name: LLM model path (full GGUF path).
        sqlite_path: Path to the SQLite database for price data.
        errors: List of (ticker, error_msg) tuples — accumulated by all nodes.
    """

    date: str
    tickers: list[str]
    technical: dict[str, "TechnicalResult"]
    fundamentals: dict[str, "FundamentalResult"]
    news: dict[str, "NewsResult"]
    verdicts: dict[str, "VerdictResult"]
    base_url: str
    model_name: str
    sqlite_path: str
    errors: Annotated[list, _merge_errors]


# ====================================================================
# Technical Result
# ====================================================================

@dataclass
class TechnicalResult:
    """Deterministic technical analysis result for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        signal: "bullish", "neutral", or "bearish" (rule-derived).
        strength: Signal strength 0.0-1.0 (rule-derived).
        key_levels: Important price levels (supports/resistances).
        current_price: Latest close price or None.
        raw_summary: Formatted string covering indicators + projection.
    """

    ticker: str
    signal: str
    strength: float
    key_levels: list[str]
    current_price: Optional[float]
    raw_summary: str = ""


# ====================================================================
# Fundamental Result
# ====================================================================

@dataclass
class FundamentalResult:
    """Fundamental / valuation numbers for one ticker (no LLM).

    Attributes:
        ticker: Stock ticker symbol.
        pe_ratio: Trailing P/E ratio or None.
        ev_ebitda: EV/EBITDA multiple or None.
        fcf_yield: Free cash flow yield or None.
        base_eps_fair_value: Base scenario EPS DCF fair value per share.
        base_eps_upside_pct: Upside from current price (base EPS) in %.
        base_fcf_fair_value: Base scenario FCF DCF fair value per share.
        base_fcf_upside_pct: Upside from current price (base FCF) in %.
        bear_eps_fair_value: Bear scenario EPS DCF fair value.
        bull_eps_fair_value: Bull scenario EPS DCF fair value.
        ttm_eps: Trailing twelve months EPS (yfinance).
        eps_5y_avg: 5-year historical average EPS.
        ttm_vs_avg: TTM EPS vs 5-year average ratio.
        peak_indicator: "HIGH" if TTM >> avg, "NORMAL", "LOW", "UNKNOWN".
        runway: Zero-growth cash runway stress check. When
            ``runway.gate_passed`` is False the ticker is dismissed with
            a deterministic DISTRESSED verdict (hard gate, no LLM).
        cycle: Deterministic cyclical-trough vs distress classification
            (see ``src.fundamentals.cycle``). Fed to the verdict prompt
            so the LLM does not call a cyclical trough DISTRESSED.
        raw_summary: Formatted string for the verdict prompt.
    """

    ticker: str
    pe_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    fcf_yield: Optional[float] = None
    base_eps_fair_value: Optional[float] = None
    base_eps_upside_pct: Optional[float] = None
    base_fcf_fair_value: Optional[float] = None
    base_fcf_upside_pct: Optional[float] = None
    bear_eps_fair_value: Optional[float] = None
    bull_eps_fair_value: Optional[float] = None
    ttm_eps: Optional[float] = None
    eps_5y_avg: Optional[float] = None
    ttm_vs_avg: Optional[float] = None
    peak_indicator: str = "UNKNOWN"
    runway: Optional[CashRunway] = None
    cycle: Optional[CycleProfile] = None
    raw_summary: str = ""


# ====================================================================
# News Result
# ====================================================================

@dataclass
class NewsResult:
    """Recent news + congressional trades for one ticker (no LLM).

    Attributes:
        ticker: Stock ticker symbol.
        news_text: Formatted headlines for the verdict prompt.
        news_count: Number of news articles fetched.
        capitol_buys: Congressional buys in the lookback window.
        capitol_sells: Congressional sells in the lookback window.
        capitol_net_buys: buys - sells (0 when data unavailable).
        raw_summary: Formatted string for the verdict prompt.
    """

    ticker: str
    news_text: str = ""
    news_count: int = 0
    capitol_buys: int = 0
    capitol_sells: int = 0
    capitol_net_buys: int = 0
    raw_summary: str = ""


# ====================================================================
# Verdict Result
# ====================================================================

@dataclass
class VerdictResult:
    """Final verdict for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        verdict: "INVEST", "DISTRESSED", or "WATCH".
        confidence: Decision confidence 0.0-1.0.
        analysis: 3-5 sentence analysis (fundamentals, news, projection).
        key_risks: 2-3 specific risk factors.
        rationale: 1-2 sentence rationale for the verdict.
        scenario_probs: Fundamental-analysis-derived 12-month scenario
            probabilities {"bear": p, "base": p, "bull": p}, summing to 1.
            Defaults to the neutral 25/50/25 prior.
        scenario_rationale: LLM justification for the scenario weights.
        bear_case: The strongest honest argument AGAINST the stock —
            why the drawdown might be a value trap (checklist 3.10).
        cycle_call: The LLM's own read — "cyclical", "distressed",
            "mixed", or "unknown" — diffed against the deterministic
            cycle profile in reporting.
        margin_of_safety: Valuation anchors showing a margin of safety,
            or "none identified" (checklist 2.10).
        bucket: Triage bucket derived from verdict + cycle profile:
            DISTRESSED / INVEST / CYCLICAL_TROUGH / WATCH.
    """

    ticker: str
    verdict: str
    confidence: float
    analysis: str = ""
    key_risks: list[str] = field(default_factory=list)
    rationale: str = ""
    scenario_probs: dict[str, float] = field(
        default_factory=lambda: {"bear": 0.25, "base": 0.50, "bull": 0.25}
    )
    scenario_rationale: str = ""
    bear_case: str = ""
    cycle_call: str = "unknown"
    margin_of_safety: str = ""
    bucket: str = BUCKET_WATCH