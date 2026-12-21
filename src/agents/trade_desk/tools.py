"""Shared helpers for the Trade Desk Workflow.

Contains the LLM call/retry/parse-guard utilities (adapted from
``daily_prep.nodes``), prompt input formatters, deterministic evidence
builders, and small math helpers (realized vol, prior-year fundamentals).

Pure functions live here so node logic stays testable without LLM or
network access.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .state import Candidate, FundamentalAssessment, PriceWindow, QuantCase
from src.signals.base import SetupSnapshot

logger = logging.getLogger(__name__)

VALID_ACTIONS = {"BUY", "SELL", "HOLD", "SELL_ALL"}


# ====================================================================
# LLM call with retry + JSON parse guard (daily_prep pattern)
# ====================================================================

def create_llm(
    base_url: str,
    model_name: str,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance configured for a local llama-server.

    Args:
        base_url: Server URL (http://.../v1).
        model_name: Model name or full GGUF path.
        temperature: Sampling temperature.
        max_tokens: Max completion tokens.
        timeout: Request timeout in seconds.

    Returns:
        Configured ChatOpenAI instance.
    """
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key="no-key-required",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        streaming=False,
    )


def llm_json_with_retry(
    base_url: str,
    model_name: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    max_retries: int = 2,
    temperature: float = 0.1,
    fallback: Optional[dict] = None,
) -> Optional[dict]:
    """Call an LLM and parse its response as JSON, with retries.

    Retry strategy: retry on empty output, timeout, or JSON parse failure.
    Returns None when all attempts fail (callers apply their own fallback),
    so nodes can distinguish "LLM said X" from "no LLM output".

    Args:
        base_url: Server URL.
        model_name: Model name or full GGUF path.
        prompt: User prompt string.
        system_prompt: Optional system prompt.
        max_retries: Retries after the initial attempt.
        temperature: Sampling temperature.
        fallback: Unused (kept for symmetry with daily_prep); None is
            returned on failure instead.

    Returns:
        Parsed JSON dict, or None if all attempts failed.
    """
    messages: list = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    last_error: Optional[str] = None

    for attempt in range(1 + max_retries):
        try:
            llm = create_llm(base_url, model_name, temperature)
            response = llm.invoke(messages)

            content = response.content
            if not content or not str(content).strip():
                logger.warning(
                    "LLM returned empty response (attempt %d/%d)",
                    attempt + 1, 1 + max_retries,
                )
                last_error = "empty_response"
                continue

            parsed = parse_llm_json(str(content))
            if parsed is not None:
                return parsed

            logger.warning(
                "LLM JSON parse failed (attempt %d/%d): %.100s",
                attempt + 1, 1 + max_retries, str(content),
            )
            last_error = "parse_failed"

        except Exception as e:  # noqa: BLE001 — network/server errors vary
            logger.warning(
                "LLM call failed (attempt %d/%d): %s", attempt + 1,
                1 + max_retries, e,
            )
            last_error = str(e)
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    logger.warning("LLM exhausted %d attempts: %s", 1 + max_retries, last_error)
    return None


def parse_llm_json(content: str) -> Optional[dict]:
    """Extract a JSON object from LLM response text.

    Handles pure JSON, markdown code blocks, and JSON embedded in
    surrounding prose.

    Args:
        content: Raw LLM response string.

    Returns:
        Parsed dict, or None if no JSON object is found.
    """
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*\n(.*?)\n```", content, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


# ====================================================================
# Deterministic math helpers
# ====================================================================

def realized_vol_annual(closes: list[float], window: int = 60) -> Optional[float]:
    """Annualize the stdev of daily log returns over the last ``window`` bars.

    Args:
        closes: Close prices, oldest first.
        window: Number of recent closes to use.

    Returns:
        Annualized volatility (e.g. 0.35 = 35%), or None if insufficient
        data or non-positive prices in the window.
    """
    if len(closes) < window + 1:
        window = len(closes) - 1
    if window < 10:
        return None

    recent = closes[-(window + 1):]
    if any(c <= 0 for c in recent):
        return None

    log_rets = [math.log(recent[i + 1] / recent[i]) for i in range(len(recent) - 1)]
    mean = sum(log_rets) / len(log_rets)
    var = sum((r - mean) ** 2 for r in log_rets) / (len(log_rets) - 1)
    return math.sqrt(var) * math.sqrt(252.0)


def query_prior_fundamentals(
    db_path: str,
    ticker: str,
    exclude_fiscal_year: Optional[str] = None,
) -> Optional[dict]:
    """Query the most recent prior fiscal-year fundamentals row.

    Reads the ``fundamentals`` table directly (rows are stored per fiscal
    year with derived margin metrics), skipping the current filing.

    Args:
        db_path: SQLite database path.
        ticker: Stock ticker symbol.
        exclude_fiscal_year: Fiscal year to skip (the current filing).

    Returns:
        Dict of prior-year metrics (fiscal_year_end, gross_margin,
        operating_margin, net_margin, fcf_margin, debt_to_equity), or
        None when no prior row exists or the table is missing.
    """
    query = """
        SELECT fiscal_year_end, gross_margin, operating_margin,
               net_margin, fcf_margin, debt_to_equity
        FROM fundamentals
        WHERE ticker = ?
          AND (? IS NULL OR fiscal_year_end != ?)
        ORDER BY fiscal_year_end DESC
        LIMIT 1
    """
    try:
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(query, (ticker.upper(), exclude_fiscal_year, exclude_fiscal_year)).fetchone()
            return dict(row) if row else None
    except sqlite3.Error as e:
        logger.warning("Prior fundamentals query failed for %s: %s", ticker, e)
        return None


# ====================================================================
# Evidence builder (deterministic decline-cause inputs)
# ====================================================================

def build_evidence(
    ticker: str,
    current: dict,
    prior: Optional[dict],
    earnings_power: Optional[dict],
    valuation_line: str,
) -> list[str]:
    """Build deterministic evidence lines for the decline-cause classifier.

    All inputs are numbers already computed upstream — the LLM classifies,
    it does not compute.

    Args:
        ticker: Stock ticker symbol.
        current: Current-filing metrics dict (gross_margin,
            operating_margin, net_margin, fcf_margin, debt_to_equity).
        prior: Prior-filing metrics dict or None.
        earnings_power: Earnings-power dict (ttm_eps, eps_5y_avg,
            ttm_vs_avg, peak_indicator, eps_5y_cagr) or None.
        valuation_line: One-line DCF/multiples valuation summary.

    Returns:
        List of human-readable evidence strings.
    """
    ev: list[str] = [f"[{ticker.upper()}] {valuation_line}"] if valuation_line else []

    def _pct(v: Optional[float]) -> str:
        return f"{v:.1%}" if isinstance(v, (int, float)) else "n/a"

    for label, key in [
        ("gross margin", "gross_margin"),
        ("operating margin", "operating_margin"),
        ("net margin", "net_margin"),
        ("FCF margin", "fcf_margin"),
    ]:
        cur = current.get(key)
        if prior and isinstance(prior.get(key), (int, float)) and isinstance(cur, (int, float)):
            delta = (cur - prior[key]) * 100
            ev.append(f"{label}: {_pct(cur)} (prior {_pct(prior[key])}, {delta:+.1f}pp)")
        elif isinstance(cur, (int, float)):
            ev.append(f"{label}: {_pct(cur)}")

    dte = current.get("debt_to_equity")
    if isinstance(dte, (int, float)):
        ev.append(f"debt/equity: {dte:.2f}")

    if earnings_power:
        ttm = earnings_power.get("ttm_eps")
        avg = earnings_power.get("eps_5y_avg")
        cagr = earnings_power.get("eps_5y_cagr")
        peak = earnings_power.get("peak_indicator", "UNKNOWN")
        parts = [f"TTM EPS ${ttm:.2f}" if isinstance(ttm, (int, float)) else "TTM EPS n/a"]
        if isinstance(avg, (int, float)):
            parts.append(f"5y avg ${avg:.2f}")
        if isinstance(cagr, (int, float)):
            parts.append(f"5y EPS CAGR {cagr:+.1%}")
        parts.append(f"peak indicator: {peak}")
        ev.append("earnings power: " + " | ".join(parts))

    return ev


# ====================================================================
# Prompt input formatters
# ====================================================================

def format_decline_cause_input(
    ticker: str,
    evidence: list[str],
    news_summary: str,
    advisory: bool,
) -> str:
    """Format the decline-cause classification prompt input.

    Args:
        ticker: Stock ticker symbol.
        evidence: Deterministic evidence lines from :func:`build_evidence`.
        news_summary: Finnhub headlines digest (may be empty).
        advisory: True in replay mode — fundamentals are not point-in-time.

    Returns:
        Prompt-ready string with evidence and news sections.
    """
    lines = [f"Ticker: {ticker.upper()}"]
    if advisory:
        lines.append("NOTE: fundamentals are TODAY's data, not the as-of date — treat as context.")
    lines.append("\n## Fundamental evidence\n" + "\n".join(f"- {e}" for e in evidence))
    lines.append("\n## Recent news\n" + (news_summary or "No news available."))
    return "\n".join(lines)


def format_quant_input(ticker: str, qc: QuantCase, fund: FundamentalAssessment) -> str:
    """Format the quant case + fundamental assessment for LLM prompts.

    Numbers only — the LLM must not invent or recompute values.

    Args:
        ticker: Stock ticker symbol.
        qc: Quantified case from the quant node.
        fund: Fundamental assessment (decline cause + evidence).

    Returns:
        Prompt-ready string.
    """
    def _fmt(v: Optional[float], spec: str = ".2f") -> str:
        return format(v, spec) if isinstance(v, (int, float)) else "unavailable"

    lines = [
        f"## Quant case — {ticker.upper()}",
        f"- Price: ${qc.price:.2f}",
        f"- Sensor: {qc.sensor_id}",
        "- Upside targets: " + (
            ", ".join(f"{k}=${v:.2f}" for k, v in qc.upside_targets.items())
            if qc.upside_targets else "none"
        ),
        f"- P(success): {_fmt(qc.p_success)}",
        f"- Expected value: {_fmt(qc.ev)}",
        f"- Size hint: {qc.size_hint_pct if qc.size_hint_pct is not None else 'none'}",
        f"- Realized vol (annual): "
        + (f"{qc.realized_vol_annual:.0%}" if qc.realized_vol_annual else "unavailable"),
        f"- Distress blocked: {qc.distress_blocked}",
    ]
    if qc.caveats:
        lines.append("- Caveats: " + "; ".join(qc.caveats))

    lines.append(f"\n## Fundamental assessment — decline cause: {fund.decline_cause}")
    lines.append(fund.valuation_summary or "(no valuation summary)")
    if fund.evidence:
        lines.extend(f"- {e}" for e in fund.evidence)
    if fund.news_summary:
        lines.append(f"\n## News\n{fund.news_summary}")
    return "\n".join(lines)


def format_snapshot_input(snap: SetupSnapshot) -> str:
    """Format one sensor snapshot as numbers for LLM prompts.

    Args:
        snap: Sensor snapshot from the strategy node.

    Returns:
        Prompt-ready string.
    """
    return (
        f"Sensor {snap.sensor_id} @ {snap.as_of_date}: action={snap.action.name}, "
        f"z={snap.z_score:+.2f}σ, price=${snap.price:.2f}, line=${snap.line:.2f}, "
        f"buy trigger=${snap.lower_buy:.2f} ({snap.distance_to_trigger_pct:+.1%} away), "
        f"sell trigger=${snap.upper_sell:.2f}, EMA {snap.ema_state}, "
        f"slope={snap.slope:+.5f}/day, σ={snap.sigma:.3f}"
    )


def format_candidates_input(candidates: dict[str, Candidate]) -> str:
    """Format the candidate list with screening provenance for reports.

    Args:
        candidates: Ticker → Candidate mapping.

    Returns:
        Markdown-ready list of lines.
    """
    return "\n".join(
        f"- **{t}** (score {c.screen_score:.2f}, {c.source}): {c.screening_reason}"
        for t, c in candidates.items()
    )


def format_verdict_output(response: dict) -> dict:
    """Normalize and validate a parsed verdict dict.

    Coerces action to the valid set, floats to float/None, and lists to
    lists. Unrecognized actions are rejected by the caller (HOLD fallback).

    Args:
        response: Parsed JSON dict from the verdict LLM call.

    Returns:
        Normalized dict with keys action, conviction, target_price,
        stop_loss, size_hint_pct, rationale, cited_inputs.
    """
    def _opt_float(v) -> Optional[float]:
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    cited = response.get("cited_inputs") or []
    if isinstance(cited, str):
        cited = [cited]

    try:
        conviction = float(response.get("conviction", 0.0))
        conviction = min(max(conviction, 0.0), 1.0)
    except (TypeError, ValueError):
        conviction = 0.0

    return {
        "action": str(response.get("action", "HOLD")).upper(),
        "conviction": conviction,
        "target_price": _opt_float(response.get("target_price")),
        "stop_loss": _opt_float(response.get("stop_loss")),
        "size_hint_pct": _opt_float(response.get("size_hint_pct")),
        "rationale": str(response.get("rationale", "")),
        "cited_inputs": [str(c) for c in cited],
    }