"""Node implementations for the Trade Desk Workflow.

Sequential nodes (daily_prep pattern): each takes TradeDeskState and
returns a dict of updates. Pure decision logic lives in module-level
helpers (:func:`pick_actionable`, :func:`build_quant_case`,
:func:`apply_verdict`, :func:`normalize_decline_cause`) so it is
unit-testable without LLM or network access.

Nodes never raise on per-ticker failure — errors accumulate in state
and the batch continues.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date as date_type
from pathlib import Path
from typing import Optional

import numpy as np

from src.finnhub_news import format_company_news_for_sentiment, get_company_news
from src.ingest.technical_storage import get_technical_or_fetch
from src.signals import sensors
from src.signals.base import (
    BaseRateProvider,
    BaseRateStats,
    SetupSnapshot,
    StaticPriorsProvider,
)
from src.technical.dataclass import Technical, TechnicalRaw

from . import prompts as p
from .state import (
    Candidate,
    FundamentalAssessment,
    PriceWindow,
    QuantCase,
    ReasoningResult,
    TradeDeskState,
    TradeDeskVerdict,
)
from .tools import (
    VALID_ACTIONS,
    build_evidence,
    format_candidates_input,
    format_decline_cause_input,
    format_quant_input,
    format_snapshot_input,
    format_verdict_output,
    llm_json_with_retry,
    query_prior_fundamentals,
    realized_vol_annual,
)

logger = logging.getLogger(__name__)

DEFAULT_DB = "data/stocks.db"

# Base-rate provider for the quant node. v1: StaticPriorsProvider
# (always insufficient_data) until the setup library is mined
# (trade_desk_agent_plan.md unit op #7/#8).
_base_rate_provider: Optional[BaseRateProvider] = None

# Untested prior: until the setup library is mined (trade_desk_agent_plan.md
# units #7/#8), assume a coin flip instead of emitting no probability.
DEFAULT_P_SUCCESS = 0.5


def get_base_rate_provider() -> BaseRateProvider:
    """Return the module-level base-rate provider (lazily created).

    Returns:
        The current :class:`BaseRateProvider`; defaults to
        :class:`StaticPriorsProvider` until the setup library exists.
    """
    global _base_rate_provider
    if _base_rate_provider is None:
        _base_rate_provider = StaticPriorsProvider()
    return _base_rate_provider


def set_base_rate_provider(provider: Optional[BaseRateProvider]) -> None:
    """Override the module-level base-rate provider (for tests/mining).

    Args:
        provider: New provider, or None to reset to the default.
    """
    global _base_rate_provider
    _base_rate_provider = provider


# ====================================================================
# Pure helpers (unit-tested without I/O)
# ====================================================================

_ACTION_PRIORITY = {"BUY": 3, "SELL_ALL": 2, "SELL": 1, "HOLD": 0}


def pick_actionable(snapshots: list[SetupSnapshot]) -> Optional[SetupSnapshot]:
    """Pick the most decision-relevant snapshot from one ticker.

    Preference order: BUY > SELL_ALL > SELL > HOLD; ties broken by the
    largest absolute z-score (deepest dislocation).

    Args:
        snapshots: Snapshots from all enabled sensors (may be empty).

    Returns:
        The chosen snapshot, or None when the list is empty.
    """
    if not snapshots:
        return None
    return max(
        snapshots,
        key=lambda s: (_ACTION_PRIORITY.get(s.action.name, 0), abs(s.z_score)),
    )


def normalize_decline_cause(raw: Optional[str]) -> str:
    """Normalize an LLM decline-cause answer to the valid class set.

    Args:
        raw: Raw classification string from the LLM (may be None).

    Returns:
        ``"FLOW"``, ``"DISTRESS"``, or ``"UNCLEAR"`` (unknown → UNCLEAR).
    """
    if not raw:
        return "UNCLEAR"
    normalized = str(raw).strip().upper()
    if normalized in {"FLOW", "DISTRESS"}:
        return normalized
    return "UNCLEAR"


def build_quant_case(
    ticker: str,
    snap: SetupSnapshot,
    fund: FundamentalAssessment,
    base_rates: BaseRateStats,
    vol: Optional[float],
) -> QuantCase:
    """Build the deterministic quant case for one setup. Pure Python.

    Rules (trade_desk_agent_plan.md unit op #9):
        - DISTRESS decline cause blocks entry: ev=None, size=0, caveat.
        - P(success) comes from mined base rates when available
          (``status == "ok"``); otherwise an explicit untested 50% prior
          is used with a caveat. The LLM never guesses probabilities.
        - Downside for EV: mined median MAE when available, else the
          sensor band σ as a proxy.
        - Upside targets come from the sensor's band targets plus the DCF
          fair value when the fundamental node provides one.

    Args:
        ticker: Stock ticker symbol.
        snap: Chosen sensor snapshot.
        fund: Fundamental assessment (decline cause + DCF value).
        base_rates: Base-rate lookup result for the setup features.
        vol: Annualized realized volatility of the window, or None.

    Returns:
        A :class:`QuantCase` with targets, probability, EV, sizing, and
        caveats.
    """
    caveats: list[str] = []
    upside = dict(snap.targets)
    if fund.dcf_fair_value is not None and fund.dcf_fair_value > 0:
        upside["dcf"] = fund.dcf_fair_value

    distress_blocked = fund.decline_cause == "DISTRESS"
    p_success: Optional[float] = None
    ev: Optional[float] = None
    size_hint_pct: Optional[float] = None

    if distress_blocked:
        caveats.append(
            "DISTRESS decline cause — entry blocked regardless of sensor signal"
        )
        size_hint_pct = 0.0
    else:
        if base_rates.status == "ok" and base_rates.p_target is not None:
            p_success = base_rates.p_target
        else:
            p_success = DEFAULT_P_SUCCESS
            caveats.append(
                "base rates not mined yet — using untested 50% prior; "
                "size conservatively"
            )

        # Upside to the nearest target; downside from historical MAE when
        # mined, else the sensor band σ as a proxy.
        primary_target = min(
            (v for v in upside.values() if v > snap.price),
            default=None,
        )
        if primary_target is not None:
            upside_pct = (primary_target / snap.price - 1.0) * 100.0
            if base_rates.median_mae_pct is not None:
                mae_pct = abs(base_rates.median_mae_pct)
            else:
                mae_pct = snap.sigma * 100.0
            ev = p_success * upside_pct - (1.0 - p_success) * mae_pct

        if vol is not None and vol > 0:
            # Vol-target sizing: full size at/below 15% vol, halve per
            # multiple above; capped at 100%.
            size_hint_pct = min(100.0, (0.15 / vol) * 100.0)

    return QuantCase(
        ticker=ticker.upper(),
        price=snap.price,
        sensor_id=snap.sensor_id,
        upside_targets=upside,
        p_success=p_success,
        ev=ev,
        size_hint_pct=size_hint_pct,
        caveats=caveats,
        distress_blocked=distress_blocked,
        realized_vol_annual=vol,
    )


def apply_verdict(
    ticker: str,
    response: Optional[dict],
    fund: FundamentalAssessment,
    quant: QuantCase,
) -> TradeDeskVerdict:
    """Normalize an LLM verdict response with deterministic guards.

    Guards (code-enforced, not left to the LLM):
        - Unparseable/missing/invalid response → HOLD fallback.
        - Invalid action string → HOLD fallback.
        - DISTRESS decline cause + BUY → forced HOLD.

    Args:
        ticker: Stock ticker symbol.
        response: Parsed JSON dict from the verdict LLM call, or None.
        fund: Fundamental assessment (for the DISTRESS gate).
        quant: Quant case (sizing fallback + journal context).

    Returns:
        A normalized :class:`TradeDeskVerdict`.
    """
    if response is None:
        return TradeDeskVerdict(
            ticker=ticker.upper(),
            action="HOLD",
            conviction=0.0,
            rationale="Verdict unavailable — LLM output unparseable after retries.",
            parse_failed=True,
        )

    normalized = format_verdict_output(response)
    action = normalized["action"]
    if action not in VALID_ACTIONS:
        return TradeDeskVerdict(
            ticker=ticker.upper(),
            action="HOLD",
            conviction=0.0,
            rationale=(
                f"Verdict invalid (action={action!r}) — HOLD fallback applied."
            ),
            parse_failed=True,
        )

    if fund.decline_cause == "DISTRESS" and action in {"BUY", "SELL_ALL"}:
        action = "HOLD"
        normalized["rationale"] += (
            " [DISTRESS gate: entry blocked regardless of signal]"
        )

    return TradeDeskVerdict(
        ticker=ticker.upper(),
        action=action,
        conviction=normalized["conviction"],
        target=normalized["target_price"],
        stop=normalized["stop_loss"],
        size_hint_pct=normalized["size_hint_pct"],
        rationale=normalized["rationale"],
        cited_inputs=normalized["cited_inputs"],
        parse_failed=False,
    )


def snap_features(snap: SetupSnapshot) -> dict:
    """Extract the base-rate lookup feature vector from a snapshot.

    Args:
        snap: Sensor snapshot.

    Returns:
        Feature dict (z-score bucket, slope sign, action) for base-rate
        queries. Kept minimal until the setup library defines the schema.
    """
    z_bucket = int(snap.z_score // 0.5)
    return {
        "z_bucket": z_bucket,
        "slope_negative": snap.slope < 0,
        "action": snap.action.name,
        "sensor_id": snap.sensor_id,
    }


# ====================================================================
# Node 1: Intake
# ====================================================================

def intake_node(state: TradeDeskState) -> dict:
    """Resolve candidate tickers to point-in-time price windows.

    Fetches cached OHLCV (SQLite + Yahoo fallback) per ticker and filters
    to ≤ ``as_of`` when replaying. Tickers with no data are recorded in
    errors and skipped.

    Args:
        state: Current workflow state (``tickers``, ``as_of``, ``db_path``).

    Returns:
        Dict with ``windows`` (and accumulated ``errors``).
    """
    tickers = state.get("tickers", [])
    as_of = state.get("as_of")
    db_path = state.get("db_path", DEFAULT_DB)

    windows: dict[str, PriceWindow] = {}
    errors: list[tuple[str, str]] = []

    for ticker in tickers:
        ticker = ticker.upper()
        try:
            rows = get_technical_or_fetch(ticker, db_path)
            if not rows:
                raise ValueError(f"No technical data for {ticker}")
            if as_of:
                rows = [r for r in rows if str(r["date"]) <= as_of]
            if not rows:
                raise ValueError(f"No data on or before {as_of} for {ticker}")
            windows[ticker] = PriceWindow(
                ticker=ticker,
                dates=[str(r["date"]) for r in rows],
                closes=[float(r["close"]) for r in rows],
                rows=rows,
            )
        except Exception as e:  # noqa: BLE001 — data fetch failures vary
            logger.warning("Intake failed for %s: %s", ticker, e)
            errors.append((ticker, f"intake: {e}"))

    return {"windows": windows, "errors": errors}


# ====================================================================
# Node 2: Strategy sensors
# ====================================================================

def strategy_node(state: TradeDeskState) -> dict:
    """Fit each enabled sensor per ticker and emit setup snapshots.

    Fitting uses the price window (already filtered ≤ ``as_of`` by
    intake, so no lookahead). A ticker with no snapshots gets an empty
    list — the verdict node turns that into a HOLD.

    Args:
        state: Current workflow state (``windows``, ``sensors``,
            ``as_of``).

    Returns:
        Dict with ``snapshots`` (and accumulated ``errors``).
    """
    windows: dict[str, PriceWindow] = state.get("windows", {})
    sensor_ids = state.get("sensors") or sensors.DEFAULT_SENSORS
    as_of = state.get("as_of")

    snapshots: dict[str, list[SetupSnapshot]] = {}
    errors: list[tuple[str, str]] = []

    for ticker, window in windows.items():
        eval_date = as_of or window.latest_date
        price = window.latest_close
        snaps: list[SetupSnapshot] = []

        raw = TechnicalRaw(
            ticker=ticker,
            dates=np.array(window.dates),
            open=np.array([float(r["open"]) for r in window.rows]),
            high=np.array([float(r["high"]) for r in window.rows]),
            low=np.array([float(r["low"]) for r in window.rows]),
            close=np.array(window.closes),
            volume=np.array([int(r["volume"]) for r in window.rows]),
        )

        for sensor_id in sensor_ids:
            try:
                sensor = sensors.get(sensor_id)
                technical = Technical.from_raw(raw)
                sensor.fit(technical)
                snaps.append(sensor.snapshot(ticker, eval_date, price))
            except KeyError as e:
                logger.error("Sensor lookup failed: %s", e)
                errors.append((ticker, f"sensor: {e}"))
            except Exception as e:  # noqa: BLE001 — fit failures vary
                logger.warning("Sensor %s failed for %s: %s", sensor_id, ticker, e)
                errors.append((ticker, f"{sensor_id}: {e}"))

        snapshots[ticker] = snaps

    return {"snapshots": snapshots, "errors": errors}


# ====================================================================
# Node 3: Fundamental assessment (decline cause)
# ====================================================================

def fundamental_node(state: TradeDeskState) -> dict:
    """Assess each ticker's decline cause (FLOW / DISTRESS / UNCLEAR).

    Combines deterministic fundamentals (margins, debt, earnings power,
    DCF fair value), prior-year margin deltas, and finnhub news; an LLM
    call on Server B classifies the cause. Every dependency is optional —
    missing data degrades to UNCLEAR with caveats, never an exception.

    Args:
        state: Current workflow state (``windows``, server B config,
            ``db_path``, ``replay``).

    Returns:
        Dict with ``fundamentals`` (and accumulated ``errors``).
    """
    windows: dict[str, PriceWindow] = state.get("windows", {})
    base_url = state.get("base_url_b", "http://localhost:8081/v1")
    model_name = state.get("model_name_b", "")
    db_path = state.get("db_path", DEFAULT_DB)
    replay = bool(state.get("replay", False))

    results: dict[str, FundamentalAssessment] = {}
    errors: list[tuple[str, str]] = []

    for ticker, window in windows.items():
        assessment = _assess_ticker(
            ticker, window.latest_close, base_url, model_name, db_path, replay
        )
        results[ticker] = assessment

    return {"fundamentals": results, "errors": errors}


def _assess_ticker(
    ticker: str,
    price: float,
    base_url: str,
    model_name: str,
    db_path: str,
    replay: bool,
) -> FundamentalAssessment:
    """Gather fundamental evidence and classify one ticker's decline cause.

    Args:
        ticker: Stock ticker symbol.
        price: Current (or as-of) price for valuation math.
        base_url: Server B URL.
        model_name: Server B model name.
        db_path: SQLite path (prior-year fundamentals).
        replay: True in replay mode (fundamentals are advisory).

    Returns:
        A :class:`FundamentalAssessment` (UNCLEAR on total failure).
    """
    valuation_line = ""
    dcf_fv: Optional[float] = None
    current_metrics: dict = {}
    evidence: list[str] = []
    earnings_power: Optional[dict] = None

    # Step 1: current fundamentals (EDGAR-cached) + DCF valuation.
    try:
        from src.fundamentals.cache import get_cached_or_fresh
        from src.fundamentals.valuation import ValuationSummary

        fund = get_cached_or_fresh(ticker.upper())
        if fund is not None:
            fin = fund.financials
            current_metrics = {
                "gross_margin": fund.profitability.gross_margin,
                "operating_margin": fund.profitability.operating_margin,
                "net_margin": fund.profitability.net_margin,
                "fcf_margin": fund.cash_flow_quality.fcf_margin,
                "debt_to_equity": fund.solvency.debt_to_equity,
            }

            valuation = ValuationSummary.from_fundamental(fund, price)
            scenarios = getattr(valuation, "scenarios", {}) or {}
            base_eps = scenarios.get("base", {}).get("eps")
            if base_eps is not None and getattr(base_eps, "fair_value_per_share", None):
                dcf_fv = float(base_eps.fair_value_per_share)
                gap = (dcf_fv - price) / price * 100
                valuation_line = (
                    f"P/E-based DCF base fair value ${dcf_fv:.2f} ({gap:+.0f}% vs price)"
                )
    except Exception as e:  # noqa: BLE001 — EDGAR/valuation failures vary
        logger.warning("Fundamental fetch failed for %s: %s", ticker, e)

    # Step 2: earnings power (yfinance — optional).
    try:
        from src.fundamentals.valuation import EarningsPower

        ep = EarningsPower.from_ticker(ticker.upper(), price)
        earnings_power = {
            "ttm_eps": ep.ttm_eps,
            "eps_5y_avg": ep.eps_5y_avg,
            "eps_5y_cagr": ep.eps_5y_cagr,
            "peak_indicator": ep.peak_indicator,
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("Earnings power failed for %s: %s", ticker, e)

    # Step 3: prior-year margin deltas (local DB — optional).
    prior = query_prior_fundamentals(
        db_path, ticker, exclude_fiscal_year=None
    )

    # Step 4: news digest (finnhub — optional).
    news_summary = ""
    try:
        news = get_company_news(ticker.upper(), days=10, max_results=15)
        if news:
            news_summary = format_company_news_for_sentiment(news)
    except Exception as e:  # noqa: BLE001
        logger.warning("News fetch failed for %s: %s", ticker, e)

    # Step 5: deterministic evidence + LLM classification.
    evidence = build_evidence(
        ticker, current_metrics, prior, earnings_power, valuation_line
    )
    if not current_metrics and not earnings_power:
        evidence.append("No fundamental data available — classification impossible")

    prompt_input = format_decline_cause_input(
        ticker, evidence, news_summary, advisory=replay
    )
    response = llm_json_with_retry(
        base_url,
        model_name,
        p.DECLINE_CAUSE_PROMPT.format(input=prompt_input),
        system_prompt=p.DECLINE_CAUSE_SYSTEM,
        max_retries=1,
    )

    cause = normalize_decline_cause(response.get("cause") if response else None)
    llm_evidence = [str(e) for e in (response.get("evidence") or [])] if response else []

    return FundamentalAssessment(
        ticker=ticker.upper(),
        decline_cause=cause,
        evidence=evidence + [f"[llm] {e}" for e in llm_evidence],
        dcf_fair_value=dcf_fv,
        valuation_summary=valuation_line or "Valuation unavailable",
        news_summary=news_summary,
        advisory=replay,
    )


# ====================================================================
# Node 4: Quant (deterministic — THE CORE)
# ====================================================================

def quant_node(state: TradeDeskState) -> dict:
    """Quantify each ticker's setup deterministically. No LLM calls.

    Picks the most decision-relevant snapshot per ticker, looks up base
    rates, and builds the quant case (upside targets, probability, EV,
    sizing, caveats). Pure Python.

    Args:
        state: Current workflow state (``snapshots``, ``fundamentals``,
            ``windows``).

    Returns:
        Dict with ``quant_cases`` (and accumulated ``errors``).
    """
    snapshots: dict[str, list[SetupSnapshot]] = state.get("snapshots", {})
    fundamentals: dict[str, FundamentalAssessment] = state.get("fundamentals", {})
    windows: dict[str, PriceWindow] = state.get("windows", {})

    provider = get_base_rate_provider()
    results: dict[str, QuantCase] = {}
    errors: list[tuple[str, str]] = []

    for ticker, snaps in snapshots.items():
        snap = pick_actionable(snaps)
        if snap is None:
            errors.append((ticker, "quant: no sensor snapshots"))
            continue

        fund = fundamentals.get(ticker)
        if fund is None:
            errors.append((ticker, "quant: no fundamental assessment — UNCLEAR default"))
            fund = FundamentalAssessment(ticker=ticker.upper())

        window = windows.get(ticker)
        vol = realized_vol_annual(window.closes) if window else None

        base_rates = provider.query(snap_features(snap))
        results[ticker] = build_quant_case(
            ticker, snap, fund, base_rates, vol
        )

    return {"quant_cases": results, "errors": errors}


# ====================================================================
# Node 5: Reason (LLM — Server A)
# ====================================================================

def reason_node(state: TradeDeskState) -> dict:
    """Reason over each quant case with the deep model (Server A).

    Weighs signal vs. decline cause vs. quant case; may veto an entry
    but must cite numbers. Empty/unparseable output after retries marks
    the reasoning as not-ok (verdict node then falls back to HOLD).

    Args:
        state: Current workflow state (``quant_cases``, ``fundamentals``,
            ``snapshots``, Server A config).

    Returns:
        Dict with ``reasoning`` (and accumulated ``errors``).
    """
    quant_cases: dict[str, QuantCase] = state.get("quant_cases", {})
    fundamentals: dict[str, FundamentalAssessment] = state.get("fundamentals", {})
    snapshots: dict[str, list[SetupSnapshot]] = state.get("snapshots", {})
    base_url = state.get("base_url_a", "http://localhost:8080/v1")
    model_name = state.get("model_name_a", "")

    results: dict[str, ReasoningResult] = {}
    errors: list[tuple[str, str]] = []

    for ticker, qc in quant_cases.items():
        fund = fundamentals.get(ticker) or FundamentalAssessment(ticker=ticker)
        snap = pick_actionable(snapshots.get(ticker, []))

        parts = [format_quant_input(ticker, qc, fund)]
        if snap is not None:
            parts.append("\n## Sensor snapshot\n" + format_snapshot_input(snap))

        response = llm_json_with_retry(
            base_url,
            model_name,
            p.REASON_PROMPT.format(input="\n".join(parts)),
            system_prompt=p.REASON_SYSTEM,
            max_retries=2,
            temperature=0.2,
        )

        if response is None or not str(response.get("narrative", "")).strip():
            results[ticker] = ReasoningResult(
                ticker=ticker.upper(),
                narrative="(reasoning unavailable after retries)",
                ok=False,
            )
            errors.append((ticker, "reason: LLM output unavailable"))
            continue

        results[ticker] = ReasoningResult(
            ticker=ticker.upper(),
            narrative=str(response.get("narrative", "")),
            flags=[str(f) for f in (response.get("flags") or [])],
            ok=True,
        )

    return {"reasoning": results, "errors": errors}


# ====================================================================
# Node 6: Verdict (LLM — Server A, structured JSON)
# ====================================================================

def verdict_node(state: TradeDeskState) -> dict:
    """Convert reasoning + quant case into a verdict (Server B, 7B).

    The verdict is the final summarizing agent in the chain — it runs on
    the fast 7B model (Server B); the deep 35B model is reserved for the
    reason node. Deterministic guards apply after parsing: invalid action
    → HOLD, DISTRESS + BUY → forced HOLD (see :func:`apply_verdict`).

    Args:
        state: Current workflow state (``reasoning``, ``quant_cases``,
            ``fundamentals``, Server A config).

    Returns:
        Dict with ``verdicts`` (and accumulated ``errors``).
    """
    reasoning: dict[str, ReasoningResult] = state.get("reasoning", {})
    quant_cases: dict[str, QuantCase] = state.get("quant_cases", {})
    fundamentals: dict[str, FundamentalAssessment] = state.get("fundamentals", {})
    base_url = state.get("base_url_b", "http://localhost:8081/v1")
    model_name = state.get("model_name_b", "")

    results: dict[str, TradeDeskVerdict] = {}
    errors: list[tuple[str, str]] = []

    for ticker, qc in quant_cases.items():
        rr = reasoning.get(ticker)
        fund = fundamentals.get(ticker) or FundamentalAssessment(ticker=ticker)

        if rr is None or not rr.ok:
            results[ticker] = TradeDeskVerdict(
                ticker=ticker.upper(),
                action="HOLD",
                conviction=0.0,
                rationale="Held — reasoning node produced no usable output.",
                parse_failed=True,
            )
            continue

        reasoning_block = rr.narrative
        if rr.flags:
            reasoning_block += "\nFlags: " + "; ".join(rr.flags)

        prompt_input = (
            format_quant_input(ticker, qc, fund)
            + "\n\n## Analyst reasoning\n" + reasoning_block
        )
        response = llm_json_with_retry(
            base_url,
            model_name,
            p.VERDICT_PROMPT.format(input=prompt_input),
            system_prompt=p.VERDICT_SYSTEM,
            max_retries=2,
            temperature=0.1,
        )

        verdict = apply_verdict(ticker, response, fund, qc)
        if verdict.parse_failed:
            errors.append((ticker, "verdict: parse failed — HOLD fallback"))
        results[ticker] = verdict

    return {"verdicts": results, "errors": errors}


# ====================================================================
# Node 7: Journal (SQLite + brief + full analyst output)
# ====================================================================

def journal_node(state: TradeDeskState) -> dict:
    """Persist verdicts to SQLite and write the two daily readout files.

    Appends one ``trade_decisions`` row per ticker (full quant + verdict
    JSON for auditability and outcome scoring), then writes two files
    under ``src/agents/trade_desk/reports/``:

    - ``brief_<date>.md`` — the day's trading brief: candidates, analyst
      verdicts, and empty sections the main agent fills in during the day.
    - ``analysts_<date>.md`` — the full output of every analyst agent
      (fundamentals, sensor snapshots, quant cases, reasoning, verdicts),
      attached alongside the brief as main-agent context.

    Args:
        state: Full workflow state.

    Returns:
        Empty dict (side effects: DB insert + report file + stdout).
    """
    run_date = state.get("run_date", date_type.today().isoformat())
    as_of = state.get("as_of")
    db_path = state.get("db_path", DEFAULT_DB)
    tickers = state.get("tickers", [])
    candidates: dict[str, Candidate] = state.get("candidates", {})
    quant_cases: dict[str, QuantCase] = state.get("quant_cases", {})
    fundamentals: dict[str, FundamentalAssessment] = state.get("fundamentals", {})
    reasoning: dict[str, ReasoningResult] = state.get("reasoning", {})
    verdicts: dict[str, TradeDeskVerdict] = state.get("verdicts", {})
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    replay = bool(state.get("replay", False))

    snapshots: dict[str, list] = state.get("snapshots", {})

    _write_decisions(db_path, run_date, as_of, quant_cases, reasoning, verdicts)
    brief_path = _write_brief(
        run_date, as_of, replay, tickers, candidates, quant_cases,
        verdicts, errors,
    )
    analysts_path = _write_report(
        run_date, as_of, replay, tickers, candidates, quant_cases,
        fundamentals, reasoning, verdicts, errors, snapshots,
    )

    print(f"\n{'=' * 60}")
    print(f"TRADE DESK — {run_date}" + (f" (as-of {as_of}, REPLAY)" if replay else ""))
    print(f"{'=' * 60}")
    for ticker in tickers:
        v = verdicts.get(ticker)
        if v:
            print(f"  {ticker}: {v.action} (conviction {v.conviction:.0%})")
    print(f"{'=' * 60}")
    print(f"Brief:    {brief_path}")
    print(f"Analysts: {analysts_path}")
    print(f"Decisions journaled to {db_path} (trade_decisions)\n")

    return {}


def _write_decisions(
    db_path: str,
    run_date: str,
    as_of: Optional[str],
    quant_cases: dict[str, QuantCase],
    reasoning: dict[str, ReasoningResult],
    verdicts: dict[str, TradeDeskVerdict],
) -> None:
    """Insert one trade_decisions row per ticker (append-only).

    Args:
        db_path: SQLite database path.
        run_date: Run date (YYYY-MM-DD).
        as_of: Replay cutoff or None.
        quant_cases: Quant cases keyed by ticker.
        reasoning: Reasoning results keyed by ticker.
        verdicts: Verdicts keyed by ticker.
    """
    from dataclasses import asdict

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS trade_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT NOT NULL,
                as_of TEXT,
                ticker TEXT NOT NULL,
                action TEXT NOT NULL,
                conviction REAL,
                quant_json TEXT,
                verdict_json TEXT,
                reasoning TEXT,
                errors TEXT,
                scored INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_trade_decisions_date
                ON trade_decisions(run_date);
        """)
        for ticker, verdict in verdicts.items():
            rr = reasoning.get(ticker)
            conn.execute(
                """
                INSERT INTO trade_decisions
                    (run_date, as_of, ticker, action, conviction,
                     quant_json, verdict_json, reasoning, errors)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_date,
                    as_of,
                    ticker,
                    verdict.action,
                    verdict.conviction,
                    json.dumps(asdict(quant_cases[ticker])) if ticker in quant_cases else None,
                    json.dumps(asdict(verdict)),
                    rr.narrative if rr else None,
                    json.dumps([f for f in (rr.flags if rr else [])]),
                ),
            )
    logger.info("Journaled %d decisions to %s", len(verdicts), db_path)


def _write_brief(
    run_date: str,
    as_of: Optional[str],
    replay: bool,
    tickers: list[str],
    candidates: dict[str, Candidate],
    quant_cases: dict[str, QuantCase],
    verdicts: dict[str, TradeDeskVerdict],
    errors: list[tuple[str, str]],
) -> Path:
    """Write the day's trading brief (main-agent working document).

    The brief carries the pre-market analyst output in compact form plus
    empty sections the main agent fills in during the trading day. Full
    per-agent detail lives in the companion analysts file.

    Args:
        run_date: Run date (YYYY-MM-DD).
        as_of: Replay cutoff or None.
        replay: Replay-mode flag.
        tickers: Candidate tickers in order.
        candidates: Screening provenance keyed by ticker.
        quant_cases: Quant cases keyed by ticker.
        verdicts: Verdicts keyed by ticker.
        errors: Accumulated (ticker, message) errors.

    Returns:
        Path to the written brief file.
    """
    lines = [f"# Trading Brief — {run_date}"]
    if as_of:
        lines.append(f"**As-of date:** {as_of} (REPLAY — fundamentals advisory)")
    lines.append("")
    lines.append(
        "_Pre-market draft from the trade desk workflow. The main agent "
        "updates the sections below through the trading day. Full analyst "
        f"detail: companion ``analysts_{run_date}_*.md`` file._"
    )
    lines.append("")

    lines.append("## Candidates")
    lines.append("")
    lines.append("| Ticker | Screen reason | Score |")
    lines.append("|--------|---------------|-------|")
    for t in tickers:
        c = candidates.get(t)
        reason = (c.screening_reason if c else "") or "—"
        score = f"{c.screen_score:.2f}" if c else "—"
        lines.append(f"| {t} | {reason} | {score} |")
    lines.append("")

    lines.append("## Analyst verdicts (pre-market)")
    lines.append("")
    lines.append(
        "| Ticker | Action | Conviction | Target | Stop | Size hint | Sensor |"
    )
    lines.append("|--------|--------|------------|--------|------|-----------|--------|")
    for t in tickers:
        v = verdicts.get(t)
        qc = quant_cases.get(t)
        if v is None:
            lines.append(f"| {t} | — | — | — | — | — | — |")
            continue
        target = f"${v.target:.2f}" if v.target else "—"
        stop = f"${v.stop:.2f}" if v.stop else "—"
        size = f"{v.size_hint_pct:.1f}%" if v.size_hint_pct is not None else "—"
        sensor = qc.sensor_id if qc else "—"
        lines.append(
            f"| {t} | {v.action} | {v.conviction:.0%} | {target} | {stop} "
            f"| {size} | {sensor} |"
        )
    lines.append("")

    ticker_errors: dict[str, list[str]] = {}
    for t, msg in errors:
        ticker_errors.setdefault(t, []).append(msg)
    if ticker_errors:
        lines.append("## ⚠️ Data issues")
        for t, msgs in ticker_errors.items():
            lines.append(f"- **{t}**: {'; '.join(msgs)}")
        lines.append("")

    lines.append("## Market context (main agent — fill in today)")
    lines.append("")
    lines.append("- [ ] Overnight / pre-market news review")
    lines.append("- [ ] Index & sector direction")
    lines.append("- [ ] Catalysts calendar for candidate names")
    lines.append("")
    lines.append("## Decisions & orders (main agent)")
    lines.append("")
    lines.append("- (none yet)")
    lines.append("")
    lines.append("## Intraday log (main agent)")
    lines.append("")

    report_dir = Path(__file__).parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    tickers_str = "_".join(tickers) if tickers else "empty"
    suffix = f"_asof_{as_of}" if as_of else ""
    brief_path = report_dir / f"brief_{run_date}_{tickers_str}{suffix}.md"
    brief_path.write_text("\n".join(lines))
    logger.info("Brief written to %s", brief_path)
    return brief_path


def _write_report(
    run_date: str,
    as_of: Optional[str],
    replay: bool,
    tickers: list[str],
    candidates: dict[str, Candidate],
    quant_cases: dict[str, QuantCase],
    fundamentals: dict[str, FundamentalAssessment],
    reasoning: dict[str, ReasoningResult],
    verdicts: dict[str, TradeDeskVerdict],
    errors: list[tuple[str, str]],
    snapshots: Optional[dict] = None,
) -> Path:
    """Write the full per-agent analyst output file.

    This is the complete output of every analyst agent in the chain —
    attached alongside the brief as the main agent's context for the
    trading day.

    Args:
        run_date: Run date (YYYY-MM-DD).
        as_of: Replay cutoff or None.
        replay: Replay-mode flag.
        tickers: Candidate tickers in order.
        candidates: Screening provenance keyed by ticker.
        quant_cases: Quant cases keyed by ticker.
        fundamentals: Fundamental assessments keyed by ticker.
        reasoning: Reasoning results keyed by ticker.
        verdicts: Verdicts keyed by ticker.
        errors: Accumulated (ticker, message) errors.
        snapshots: Sensor snapshots keyed by ticker (optional).

    Returns:
        Path to the written analysts file.
    """
    snapshots = snapshots or {}
    lines = [f"# Trade Desk Analyst Output — {run_date} (full per-agent detail)"]
    if as_of:
        lines.append(f"**As-of date:** {as_of} (REPLAY — fundamentals advisory)")
    lines.append("")

    if candidates:
        lines.append("## Candidates\n" + format_candidates_input(candidates))
        lines.append("")

    ticker_errors: dict[str, list[str]] = {}
    for t, msg in errors:
        ticker_errors.setdefault(t, []).append(msg)
    if ticker_errors:
        lines.append("## ⚠️ Data issues")
        for t, msgs in ticker_errors.items():
            lines.append(f"- **{t}**: {'; '.join(msgs)}")
        lines.append("")

    for ticker in tickers:
        v = verdicts.get(ticker)
        qc = quant_cases.get(ticker)
        fund = fundamentals.get(ticker)
        rr = reasoning.get(ticker)

        lines.append(f"\n## {ticker}")
        if v:
            lines.append(f"\n### Verdict: {v.action} — conviction {v.conviction:.0%}")
            if v.target:
                lines.append(f"- Target: ${v.target:.2f}")
            if v.stop:
                lines.append(f"- Stop: ${v.stop:.2f}")
            if v.size_hint_pct is not None:
                lines.append(f"- Size hint: {v.size_hint_pct:.1f}%")
            if v.rationale:
                lines.append(f"- Rationale: {v.rationale}")
            if v.cited_inputs:
                lines.append("- Cited inputs: " + "; ".join(v.cited_inputs))
            if v.parse_failed:
                lines.append("- ⚠️ LLM output unparseable — HOLD fallback used")
        snaps = snapshots.get(ticker, [])
        if snaps:
            lines.append("\n### Sensor snapshots")
            for snap in snaps:
                lines.append(format_snapshot_input(snap))
        if qc:
            lines.append("\n### Quant case")
            targets = ", ".join(f"{k}=${val:.2f}" for k, val in qc.upside_targets.items())
            lines.append(f"- Price: ${qc.price:.2f} | Sensor: {qc.sensor_id}")
            lines.append(f"- Upside targets: {targets or 'none'}")
            lines.append(f"- P(success): {qc.p_success} | EV: {qc.ev}")
            for caveat in qc.caveats:
                lines.append(f"- ⚠️ {caveat}")
        if fund:
            lines.append(f"\n### Fundamentals — decline cause: **{fund.decline_cause}**")
            if fund.advisory:
                lines.append("- *(advisory: today's data, replay as-of date differs)*")
            for e in fund.evidence:
                lines.append(f"- {e}")
        if rr and rr.narrative:
            lines.append(f"\n### Reasoning\n{rr.narrative}")
            if rr.flags:
                lines.append("Flags: " + "; ".join(rr.flags))

    report_dir = Path(__file__).parent / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    tickers_str = "_".join(tickers) if tickers else "empty"
    suffix = f"_asof_{as_of}" if as_of else ""
    report_path = report_dir / f"analysts_{run_date}_{tickers_str}{suffix}.md"
    report_path.write_text("\n".join(lines))
    logger.info("Analyst output written to %s", report_path)
    return report_path