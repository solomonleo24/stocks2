"""State and result types for the portfolio backtest agent.

Plain dataclasses for one day's step: the screen results, per-ticker
assessments, allocator envelopes, and the parsed portfolio verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.screening.models import ScreenResult


@dataclass
class TickerAssessment:
    """Per-ticker evidence bundle assembled by the orchestrator.

    Attributes:
        ticker: Stock ticker symbol.
        screen: The PIT screen result (None for held positions that did
            not screen in today).
        decline_cause: ``"FLOW"``, ``"DISTRESS"``, or ``"UNCLEAR"``.
        pit_metrics: PIT fundamental metrics dict (may be empty).
        news_summary: News headlines digest (may be empty).
        quant: QuantCase from the reused trade_desk quant builder.
        snapshot_text: Formatted sensor snapshot lines for prompts.
    """

    ticker: str
    screen: Optional[ScreenResult] = None
    decline_cause: str = "UNCLEAR"
    pit_metrics: dict = field(default_factory=dict)
    news_summary: str = ""
    quant: object = None  # src.agents.trade_desk.state.QuantCase
    snapshot_text: str = ""


@dataclass
class TickerAction:
    """One parsed, guarded action from the portfolio verdict.

    Attributes:
        ticker: Stock ticker symbol.
        action: ``"BUY"``, ``"ADD"``, ``"EXIT"``, or ``"HOLD"``.
        size_pct: Requested size as % of equity (clamped to envelope).
        conviction: 0.0–1.0.
        target_price: Recommended target, or None.
        stop_price: Recommended stop, or None.
        rationale: Why the agent chose this action.
        cited_inputs: Specific numbers the decision relies on.
        blocked: True when a deterministic gate overrode the LLM
            (DISTRESS block, cap violation, parse fallback).
    """

    ticker: str
    action: str = "HOLD"
    size_pct: float = 0.0
    conviction: float = 0.0
    target_price: Optional[float] = None
    stop_price: Optional[float] = None
    rationale: str = ""
    cited_inputs: list[str] = field(default_factory=list)
    blocked: bool = False


@dataclass
class PortfolioVerdict:
    """The day's portfolio-level verdict.

    Attributes:
        actions: Per-ticker actions keyed by ticker.
        portfolio_note: One-line portfolio-level commentary.
        parse_failed: True when the LLM output was unparseable and all
            HOLD fallbacks were applied.
    """

    actions: dict[str, TickerAction] = field(default_factory=dict)
    portfolio_note: str = ""
    parse_failed: bool = False


@dataclass
class DayResult:
    """Outcome of one orchestrator day step.

    Attributes:
        date: The as-of date (YYYY-MM-DD).
        ran: False on quiet days (no candidates, no positions).
        risk_off_triggered: True when the trailing stop fired.
        candidates: Screen passers for the day.
        verdict: The portfolio verdict (None on quiet days).
        fills: Executed fills (from the previous day's orders).
        equity: Mark-to-market equity after the day.
        report_path: Path to the written daily report (or None).
    """

    date: str
    ran: bool = False
    risk_off_triggered: bool = False
    candidates: list[ScreenResult] = field(default_factory=list)
    verdict: Optional[PortfolioVerdict] = None
    fills: list = field(default_factory=list)
    equity: float = 0.0
    report_path: Optional[str] = None