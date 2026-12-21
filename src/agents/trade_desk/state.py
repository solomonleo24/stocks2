"""State and result types for the Trade Desk Workflow.

Defines the LangGraph state TypedDict and all per-node result dataclasses
that flow between nodes. Node results follow the ``daily_prep`` pattern:
plain dataclasses stored in dicts keyed by ticker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Optional, TypedDict

from src.signals.base import SetupSnapshot


def _merge_errors(left: list, right: list) -> list:
    """Merge error lists (append right to left).

    Args:
        left: Accumulated errors from earlier nodes.
        right: Errors produced by the current node.

    Returns:
        Concatenated list of ``(ticker, message)`` tuples.
    """
    left.extend(right)
    return left


# ====================================================================
# LangGraph State
# ====================================================================

class TradeDeskState(TypedDict, total=False):
    """Shared state flowing through the trade desk workflow graph.

    Attributes:
        run_date: Today's date string (YYYY-MM-DD).
        as_of: Optional replay cutoff date (YYYY-MM-DD). When set, all
            price windows are filtered ≤ as_of (no lookahead) and the
            fundamentals node is marked advisory.
        tickers: Candidate tickers (resolved by the CLI from
            ``--tickers`` or the screened universe table).
        candidates: Ticker → Candidate with screening provenance.
        windows: Ticker → PriceWindow of closes/dates filtered ≤ as_of.
        snapshots: Ticker → list of SetupSnapshot (one per enabled sensor).
        fundamentals: Ticker → FundamentalAssessment.
        quant_cases: Ticker → QuantCase from the deterministic quant node.
        reasoning: Ticker → ReasoningResult from Server A.
        verdicts: Ticker → TradeDeskVerdict from Server B.
        base_url_a: Server A URL (Qwen4-35B, reason node).
        model_name_a: Server A model name (full GGUF path).
        base_url_b: Server B URL (Qwen2.5-7B, decline-cause + verdict nodes).
        model_name_b: Server B model name (full GGUF path).
        db_path: SQLite database path.
        sensors: Enabled sensor ids for the strategy node.
        replay: True when running a point-in-time scenario replay.
        errors: Accumulated (ticker, message) error tuples.
    """

    run_date: str
    as_of: Optional[str]
    tickers: list[str]
    candidates: dict[str, "Candidate"]
    windows: dict[str, "PriceWindow"]
    snapshots: dict[str, list[SetupSnapshot]]
    fundamentals: dict[str, "FundamentalAssessment"]
    quant_cases: dict[str, "QuantCase"]
    reasoning: dict[str, "ReasoningResult"]
    verdicts: dict[str, "TradeDeskVerdict"]
    base_url_a: str
    model_name_a: str
    base_url_b: str
    model_name_b: str
    db_path: str
    sensors: list[str]
    replay: bool
    errors: Annotated[list, _merge_errors]


# ====================================================================
# Intake results
# ====================================================================

@dataclass
class Candidate:
    """A screened ticker entering the trade desk queue.

    Attributes:
        ticker: Stock ticker symbol.
        screening_reason: Human-readable reason from the screen.
        source: Origin label (e.g. ``"screening:drawdown_3m"`` or
            ``"cli"``).
        screen_score: Ranking score from the screen (higher is better).
    """

    ticker: str
    screening_reason: str = ""
    source: str = "cli"
    screen_score: float = 0.0


@dataclass
class PriceWindow:
    """Point-in-time price history for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        dates: Date strings (YYYY-MM-DD), oldest first.
        closes: Close prices aligned with ``dates``.
        rows: Full OHLCV row dicts (as returned by
            ``get_technical_or_fetch``), aligned with ``dates``. Kept so
            the strategy node can build a complete ``TechnicalRaw`` for
            sensor fitting without refetching.
    """

    ticker: str
    dates: list[str]
    closes: list[float]
    rows: list[dict]

    @property
    def latest_date(self) -> str:
        """Return the most recent date in the window.

        Returns:
            Last date string.
        """
        return self.dates[-1]

    @property
    def latest_close(self) -> float:
        """Return the most recent close in the window.

        Returns:
            Last close price.
        """
        return self.closes[-1]


# ====================================================================
# Fundamental node result
# ====================================================================

@dataclass
class FundamentalAssessment:
    """Fundamental classification of the ticker's decline cause.

    The FLOW/DISTRESS/UNCLEAR classification is the "is this dip buyable"
    gate: DISTRESS (structural deterioration) blocks entry regardless of
    any sensor signal; FLOW (sentiment/mechanical selling with fundamentals
    intact) supports it.

    Attributes:
        ticker: Stock ticker symbol.
        decline_cause: ``"FLOW"``, ``"DISTRESS"``, or ``"UNCLEAR"``.
        evidence: Cited evidence strings (margins, debt, EPS trend, news).
        dcf_fair_value: Base-scenario DCF fair value per share, or None.
        valuation_summary: One-line valuation summary for prompts.
        news_summary: Finnhub headlines digest for prompts.
        advisory: True in replay mode — today's fundamentals do not match
            the as-of date, so the assessment is context only.
    """

    ticker: str
    decline_cause: str = "UNCLEAR"
    evidence: list[str] = field(default_factory=list)
    dcf_fair_value: Optional[float] = None
    valuation_summary: str = ""
    news_summary: str = ""
    advisory: bool = False


# ====================================================================
# Quant node result
# ====================================================================

@dataclass
class QuantCase:
    """Deterministic quantification of one setup — the core node output.

    All numbers are computed in Python; the LLM reasons over this case
    but never computes it. ``ev=None`` means base rates are not mined yet
    (or the setup is distress-blocked) — an honest outcome, not a failure.

    Attributes:
        ticker: Stock ticker symbol.
        price: Price at evaluation time.
        sensor_id: Sensor that produced the setup snapshot.
        upside_targets: Upside levels, e.g. ``{"+1σ": …, "+2σ": …,
            "dcf": …}``.
        p_success: Empirical P(target) from base rates, or None.
        ev: Expected value ``p·upside − (1−p)·downside``, or None when
            base rates or sizing inputs are unavailable.
        size_hint_pct: Suggested position size as % of portfolio, or None.
        caveats: Quantification caveats surfaced to the LLM and journal.
        distress_blocked: True when the fundamental node classified the
            decline as DISTRESS — entry blocked regardless of signal.
        realized_vol_annual: Annualized realized volatility of the window.
    """

    ticker: str
    price: float
    sensor_id: str
    upside_targets: dict[str, float] = field(default_factory=dict)
    p_success: Optional[float] = None
    ev: Optional[float] = None
    size_hint_pct: Optional[float] = None
    caveats: list[str] = field(default_factory=list)
    distress_blocked: bool = False
    realized_vol_annual: Optional[float] = None


# ====================================================================
# Reason node result
# ====================================================================

@dataclass
class ReasoningResult:
    """Server A narrative reasoning over the quant case.

    Attributes:
        ticker: Stock ticker symbol.
        narrative: Analyst narrative weighing signal vs. decline cause
            vs. quant case.
        flags: Short flags raised during reasoning (e.g. veto hints).
        ok: False when the LLM produced no usable output after retries.
    """

    ticker: str
    narrative: str = ""
    flags: list[str] = field(default_factory=list)
    ok: bool = True


# ====================================================================
# Verdict node result
# ====================================================================

@dataclass
class TradeDeskVerdict:
    """Final trade desk decision for one ticker (advisory only).

    Attributes:
        ticker: Stock ticker symbol.
        action: ``"BUY"``, ``"SELL"``, ``"HOLD"``, or ``"SELL_ALL"``.
        conviction: Decision conviction 0.0-1.0.
        target: Recommended target price, or None.
        stop: Recommended stop price, or None.
        size_hint_pct: Suggested position size %, or None.
        rationale: Rationale citing quant inputs.
        cited_inputs: Specific numbers/inputs the verdict relies on.
        parse_failed: True when the LLM output was unparseable and the
            HOLD fallback was used.
    """

    ticker: str
    action: str = "HOLD"
    conviction: float = 0.0
    target: Optional[float] = None
    stop: Optional[float] = None
    size_hint_pct: Optional[float] = None
    rationale: str = ""
    cited_inputs: list[str] = field(default_factory=list)
    parse_failed: bool = False