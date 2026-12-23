"""Node implementations for the Verdict Workflow.

Compressed pipeline — the data nodes are pure Python (no LLM calls);
only ``verdict_node`` calls the LLM, once per ticker:

    technical → fundamental → news → verdict → output

Each node takes a VerdictState and returns a dict of updates to merge
back into the state. All nodes handle errors gracefully with sensible
defaults and accumulate (ticker, message) tuples in ``errors``.

Within each node, tickers are processed in parallel (up to
``MAX_PARALLEL`` workers) — the per-ticker work is I/O-bound (SQLite,
EDGAR, Finnhub) or a single LLM call against llama-server's slots.
"""

from __future__ import annotations

import json
import logging
import re
import time

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.ingest.technical_storage import get_technical_or_fetch

from . import prompts as p
from .state import (
    BUCKET_CYCLICAL_TROUGH,
    BUCKET_DISTRESSED,
    BUCKET_INVEST,
    BUCKET_WATCH,
    VERDICT_DISTRESSED,
    VERDICT_INVEST,
    VERDICT_WATCH,
    VALID_VERDICTS,
    VerdictState,
    FundamentalResult,
    NewsResult,
    TechnicalResult,
    VerdictResult,
)
from src.fundamentals.cycle import (
    PROFILE_CYCLICAL_TROUGH,
    CycleProfile,
    classify_cycle,
)
from .prompts import _extract_key_levels
from .tools import build_verdict_context, format_valuation_lines
from src.finnhub_news import get_company_news, format_company_news_for_sentiment

logger = logging.getLogger(__name__)

# Default paths — Server B runs Qwen2.5-7B.
DEFAULT_DB = "data/stocks.db"
DEFAULT_BASE_URL = "http://localhost:8081/v1"
DEFAULT_MODEL = "/Users/sully/models/qwen2.5-7b/Qwen2.5-7B-Instruct-Q4_K_M.gguf"

# Server B (:8081) runs llama-server with --parallel 4 — four slots. Cap
# per-ticker workers at the slot count so concurrent LLM requests use
# distinct server slots instead of queueing behind each other.
MAX_PARALLEL = 4


def _map_tickers(fn: Callable[[str], tuple], keys: list[str]) -> list[tuple]:
    """Apply ``fn(key)`` to each ticker, up to ``MAX_PARALLEL`` at a time.

    Uses ``ThreadPoolExecutor.map`` so output order matches input order —
    reports and error lists stay deterministic regardless of completion
    order. Falls back to a plain loop for single-ticker runs.

    Args:
        fn: Per-ticker worker returning ``(key, result, error_or_none)``.
        keys: Uppercased ticker symbols.

    Returns:
        List of ``(key, result, error_or_none)`` tuples in input order.
    """
    if len(keys) <= 1:
        return [fn(k) for k in keys]
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL, len(keys))) as pool:
        return list(pool.map(fn, keys))


# ====================================================================
# Shared: LLM call with retry
# ====================================================================

def _create_llm(
    base_url: str,
    model_name: str,
    temperature: float = 0.1,
) -> ChatOpenAI:
    """Create a ChatOpenAI instance configured for the target server.

    Args:
        base_url: Server URL (http://.../v1).
        model_name: Model name or full GGUF path.
        temperature: Sampling temperature.

    Returns:
        Configured ChatOpenAI instance.
    """
    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key="no-key-required",
        temperature=temperature,
        max_tokens=1024,
        timeout=60.0,
        streaming=False,
    )


def _llm_with_retry(
    base_url: str,
    model_name: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    max_retries: int = 2,
    temperature: float = 0.1,
    fallback: Optional[dict] = None,
) -> dict:
    """Call LLM with retry logic using langchain_openai.ChatOpenAI.

    Retry strategy:
      Attempt 1: Full prompt
      Attempt 2-3: Same prompt (transient failures are usually timeouts)

    Args:
        base_url: Server URL (http://.../v1).
        model_name: Model name (full GGUF path).
        prompt: User prompt string.
        system_prompt: System prompt string (optional).
        max_retries: Number of retries after initial attempt.
        temperature: LLM temperature.
        fallback: Default dict if all attempts fail.

    Returns:
        Parsed JSON dict from LLM response, or fallback dict.
    """
    fallback = fallback or {}

    messages: list = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    last_error: Optional[str] = None

    for attempt in range(1 + max_retries):
        try:
            llm = _create_llm(base_url, model_name, temperature)
            response = llm.invoke(messages)

            content = response.content
            if not content or content.strip() == "":
                logger.warning("LLM returned empty response (attempt %d/%d)",
                               attempt + 1, 1 + max_retries)
                last_error = "empty_response"
                continue

            parsed = _parse_llm_json(content)
            if parsed:
                return parsed

            logger.warning("LLM JSON parse failed (attempt %d/%d): %s",
                           attempt + 1, 1 + max_retries, content[:100])
            last_error = "parse_failed"

        except TimeoutError:
            logger.warning("LLM timeout (attempt %d/%d)", attempt + 1, 1 + max_retries)
            last_error = "timeout"
            if attempt < max_retries:
                time.sleep(2 ** attempt)

        except Exception as e:
            logger.warning("LLM call failed (attempt %d/%d): %s",
                           attempt + 1, 1 + max_retries, e)
            last_error = str(e)

    logger.warning("LLM exhausted %d attempts, using fallback: %s",
                   1 + max_retries, last_error)
    return fallback


def _parse_llm_json(content: str) -> Optional[dict]:
    """Extract JSON from LLM response text.

    Handles pure JSON, markdown code blocks, and JSON embedded in prose.

    Args:
        content: Raw LLM response string.

    Returns:
        Parsed dict or None if no JSON found.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    match = re.search(r'```(?:json)?\s*\n(.*?)\n```', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    match = re.search(r'\{.*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


# ====================================================================
# Shared: Price helper
# ====================================================================

def _get_current_price(ticker: str) -> Optional[float]:
    """Get current stock price via yfinance.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Current price or None if unavailable.
    """
    try:
        import yfinance as yf
        ticker_obj = yf.Ticker(ticker.upper())
        info = ticker_obj.info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price and price > 0:
            return float(price)
    except Exception as e:
        logger.warning("Failed to get price for %s: %s", ticker, e)
    return None


# ====================================================================
# Node 1: Technical Analysis (Pure Python)
# ====================================================================

def _derive_signal(tech, price: Optional[float]) -> tuple[str, float]:
    """Derive a deterministic trend signal from moving-average alignment.

    Scoring: +1 per moving average (SMA20/50/200) the price trades above,
    -1 per average it trades below. ADX below 15 discounts the signal
    strength (weak trend).

    Args:
        tech: Technical dataclass with moving_averages and adx.
        price: Current price or None.

    Returns:
        Tuple of (signal, strength) where signal is
        "bullish"/"neutral"/"bearish" and strength is 0.0-1.0.
    """
    if price is None:
        return "neutral", 0.5

    ma = tech.moving_averages
    score = 0
    for value in (ma.sma_20, ma.sma_50, ma.sma_200):
        if value:
            score += 1 if price > value else -1

    strength = min(1.0, abs(score) / 3.0)
    if (tech.adx.adx_14 or 0) < 15:
        strength *= 0.7  # weak trend discount

    if score >= 2 and strength >= 0.4:
        return "bullish", strength
    if score <= -2 and strength >= 0.4:
        return "bearish", strength
    return "neutral", round(strength, 2)


def technical_node(state: VerdictState) -> dict:
    """Compute technical indicators and a rule-derived signal (Node 1).

    Pure Python — no LLM. Builds a summary covering indicators and a
    short-term projection window (50-day range, volatility).

    Args:
        state: Current workflow state.

    Returns:
        Dict with "technical" results and accumulated "errors".
    """
    tickers = state["tickers"]
    db_path = state.get("sqlite_path", DEFAULT_DB)
    results: dict[str, TechnicalResult] = {}
    errors: list[tuple[str, str]] = []

    def _process(key: str) -> tuple[str, TechnicalResult, Optional[str]]:
        try:
            import numpy as np

            from src.technical.dataclass import Technical, TechnicalRaw

            raw_rows = get_technical_or_fetch(key, db_path)
            if not raw_rows:
                raise ValueError(f"No technical data for {key}")

            technical_raw = TechnicalRaw(
                ticker=key,
                dates=np.array([r["date"] for r in raw_rows]),
                open=np.array([float(r["open"]) for r in raw_rows]),
                high=np.array([float(r["high"]) for r in raw_rows]),
                low=np.array([float(r["low"]) for r in raw_rows]),
                close=np.array([float(r["close"]) for r in raw_rows]),
                volume=np.array([int(r["volume"]) for r in raw_rows]),
            )
            technical = Technical.from_raw(technical_raw)
            current_price = (
                float(technical_raw.close[-1]) if technical_raw.close is not None else None
            )

            signal, strength = _derive_signal(technical, current_price)
            key_levels = (
                _extract_key_levels(technical, current_price) if current_price else []
            )

            # Projection context: recent range, volatility, trend strength
            ws = technical.window_stats
            parts = [f"[{key}]"]
            if current_price is not None:
                parts.append(f"Price: ${current_price:.2f}")
            if technical.moving_averages.sma_20:
                parts.append(f"SMA20=${technical.moving_averages.sma_20:.2f}")
            if technical.moving_averages.sma_50:
                parts.append(f"SMA50=${technical.moving_averages.sma_50:.2f}")
            if technical.moving_averages.sma_200:
                parts.append(f"SMA200=${technical.moving_averages.sma_200:.2f}")
            if technical.adx.adx_14:
                parts.append(f"ADX={technical.adx.adx_14:.1f}")
            if technical.atr.atr_14:
                parts.append(f"ATR={technical.atr.atr_14:.2f}")
            if technical.bollinger_bands.bb_percent_b is not None:
                parts.append(f"BB%={technical.bollinger_bands.bb_percent_b:.0%}")
            if ws.price_min_50 is not None and ws.price_max_50 is not None:
                parts.append(f"50d range=${ws.price_min_50:.2f}-${ws.price_max_50:.2f}")
            if technical_raw.annualized_volatility:
                parts.append(f"Ann.vol={technical_raw.annualized_volatility:.0%}")

            return key, TechnicalResult(
                ticker=key,
                signal=signal,
                strength=strength,
                key_levels=key_levels,
                current_price=current_price,
                raw_summary=" | ".join(parts) + (
                    f" | Key levels: {', '.join(key_levels)}" if key_levels else ""
                ),
            ), None

        except Exception as e:
            logger.warning("Technical analysis failed for %s: %s", key, e)
            return key, TechnicalResult(
                ticker=key,
                signal="neutral",
                strength=0.5,
                key_levels=[],
                current_price=None,
                raw_summary=f"[{key}] No technical data available",
            ), f"technical: {e}"

    for key, result, err in _map_tickers(_process, [t.upper() for t in tickers]):
        results[key] = result
        if err:
            errors.append((key, err))

    return {"technical": results, "errors": errors}


# ====================================================================
# Node 2: Fundamental Analysis (EDGAR + Math, Pure Python)
# ====================================================================

def _get_fundamental_data(ticker: str):
    """Fetch fundamental data for a ticker, with cache fallback.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Fundamental object or None if unavailable.
    """
    try:
        from src.fundamentals.cache import get_cached_or_fresh

        fund = get_cached_or_fresh(ticker.upper())
        if fund is None:
            raise ValueError(f"No fundamental data for {ticker}")
        return fund

    except Exception as e:
        logger.warning("Failed to fetch fundamentals for %s: %s", ticker, e)

    return None


def fundamental_node(state: VerdictState) -> dict:
    """Compute fundamental numbers for all tickers (Node 2).

    Pure Python — no LLM. Fetches EDGAR data, computes multiples and
    DCF valuation scenarios, extracts earnings power (TTM vs 5y avg
    EPS), and formats everything for the verdict prompt.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "fundamentals" results and accumulated "errors".
    """
    tickers = state["tickers"]
    technical = state.get("technical", {})
    results: dict[str, FundamentalResult] = {}
    errors: list[tuple[str, str]] = []

    def _process(key: str) -> tuple[str, FundamentalResult, Optional[str]]:
        try:
            from src.fundamentals.dataclass import Fundamental
            from src.fundamentals.valuation import (
                EarningsPower,
                ValuationMultiples,
                ValuationSummary,
            )

            fund = _get_fundamental_data(key)
            if fund is None:
                raise ValueError(f"No fundamental data for {key}")

            tech_result = technical.get(key)
            current_price = tech_result.current_price if tech_result else None
            if current_price is None:
                current_price = _get_current_price(key)
            if current_price is None or current_price <= 0:
                raise ValueError("No current price available for valuation")

            multiples = ValuationMultiples.from_fundamental(fund, current_price)
            valuation = ValuationSummary.from_fundamental(fund, current_price)

            # DCF scenarios (EPS + FCF, base/bear/bull)
            base_eps_fv = base_eps_up = base_fcf_fv = base_fcf_up = None
            bear_eps_fv = bull_eps_fv = None
            if hasattr(valuation, "scenarios"):
                base = valuation.scenarios.get("base", {})
                base_eps = base.get("eps")
                if base_eps and hasattr(base_eps, "fair_value_per_share"):
                    base_eps_fv = base_eps.fair_value_per_share
                    base_eps_up = base_eps.upside_percent * 100
                base_fcf = base.get("fcf")
                if base_fcf and hasattr(base_fcf, "fair_value_per_share"):
                    base_fcf_fv = base_fcf.fair_value_per_share
                    base_fcf_up = base_fcf.upside_percent * 100

                bear_eps = valuation.scenarios.get("bear", {}).get("eps")
                if bear_eps and hasattr(bear_eps, "fair_value_per_share"):
                    bear_eps_fv = bear_eps.fair_value_per_share
                bull_eps = valuation.scenarios.get("bull", {}).get("eps")
                if bull_eps and hasattr(bull_eps, "fair_value_per_share"):
                    bull_eps_fv = bull_eps.fair_value_per_share

            # Earnings power: TTM EPS vs 5-year average
            ttm_eps = eps_5y_avg = ttm_vs_avg = None
            peak_indicator = "UNKNOWN"
            try:
                earnings = EarningsPower.from_ticker(key, current_price)
                ttm_eps = earnings.ttm_eps
                eps_5y_avg = earnings.eps_5y_avg
                ttm_vs_avg = earnings.ttm_vs_avg
                peak_indicator = earnings.peak_indicator
            except Exception as e:
                logger.warning("Earnings power fetch failed for %s: %s", key, e)

            # Cash runway hard gate: zero-growth survival check
            runway_result = None
            ttm_fcf = None
            try:
                from src.fundamentals.runway import CashRunway, fetch_ttm_fcf

                ttm_fcf = fetch_ttm_fcf(key)
                history_fcf = _get_fcf_history(key, fund)
                runway_result = CashRunway.from_fundamental(
                    fund, ttm_fcf=ttm_fcf, history_fcf=history_fcf
                )
            except Exception as e:
                logger.warning("Cash runway check failed for %s: %s", key, e)

            # Deterministic cyclical-trough vs distress classification —
            # fed to the verdict prompt so the LLM does not call a
            # cyclically depressed, cash-generating company DISTRESSED.
            cycle_profile = classify_cycle(
                key,
                ttm_eps=ttm_eps,
                eps_5y_avg=eps_5y_avg,
                peak_indicator=peak_indicator,
                ttm_fcf=ttm_fcf,
                runway=runway_result,
                pe_ratio=multiples.pe_ratio,
            )

            # Build the summary for the verdict prompt
            parts = [f"[{key}] Price: ${current_price:.2f}"]
            parts.append(f"P/E={multiples.pe_ratio:.1f}" if multiples.pe_ratio else "P/E=N/A")
            if multiples.ev_ebitda:
                parts.append(f"EV/EBITDA={multiples.ev_ebitda:.1f}")
            if multiples.fcf_yield:
                parts.append(f"FCF Yld={multiples.fcf_yield:.1%}")
            if base_eps_fv is not None:
                parts.append(f"EPS-DCF=${base_eps_fv:.2f}({(base_eps_fv - current_price) / current_price * 100:+.0f}%)")
            if base_fcf_fv is not None:
                parts.append(f"FCF-DCF=${base_fcf_fv:.2f}({(base_fcf_fv - current_price) / current_price * 100:+.0f}%)")
            if bear_eps_fv is not None and bull_eps_fv is not None:
                parts.append(f"EPS-Bear/Bull=${bear_eps_fv:.2f}/${bull_eps_fv:.2f}")
            if ttm_eps and eps_5y_avg:
                parts.append(f"TTM-EPS=${ttm_eps:.2f} (5y avg=${eps_5y_avg:.2f}, {peak_indicator})")
            if runway_result and runway_result.annual_burn and runway_result.annual_burn > 0:
                parts.append(
                    f"Runway={runway_result.runway_years:.1f}y "
                    f"(burn ${runway_result.annual_burn / 1e6:.0f}M/yr, "
                    f"trend {runway_result.burn_trend})"
                )
            if runway_result and not runway_result.gate_passed:
                parts.append("RUNWAY-GATE-FAIL: " + "; ".join(runway_result.stress_reasons))

            cycle_line = f"Cycle profile: {cycle_profile.profile}"
            if cycle_profile.reasons:
                cycle_line += " (" + "; ".join(cycle_profile.reasons) + ")"
            parts.append(cycle_line)
            if cycle_profile.normalized_note:
                parts.append("NOTE: " + cycle_profile.normalized_note)

            return key, FundamentalResult(
                ticker=key,
                pe_ratio=multiples.pe_ratio,
                ev_ebitda=multiples.ev_ebitda,
                fcf_yield=multiples.fcf_yield,
                base_eps_fair_value=base_eps_fv,
                base_eps_upside_pct=base_eps_up,
                base_fcf_fair_value=base_fcf_fv,
                base_fcf_upside_pct=base_fcf_up,
                bear_eps_fair_value=bear_eps_fv,
                bull_eps_fair_value=bull_eps_fv,
                ttm_eps=ttm_eps,
                eps_5y_avg=eps_5y_avg,
                ttm_vs_avg=ttm_vs_avg,
                peak_indicator=peak_indicator,
                runway=runway_result,
                cycle=cycle_profile,
                raw_summary=" | ".join(parts),
            ), None

        except Exception as e:
            logger.warning("Fundamental analysis failed for %s: %s", key, e)
            return key, FundamentalResult(
                ticker=key,
                raw_summary=f"[{key}] Fundamental analysis failed",
            ), f"fundamental: {e}"

    for key, result, err in _map_tickers(_process, [t.upper() for t in tickers]):
        results[key] = result
        if err:
            errors.append((key, err))

    return {"fundamentals": results, "errors": errors}


def _get_fcf_history(ticker: str, fund) -> Optional[list[float]]:
    """Fetch oldest-first annual FCF history for burn-trend classification.

    Best-effort: any failure returns None (trend stays UNKNOWN).
    Filings are cached, so repeat runs are cheap.

    Args:
        ticker: Stock ticker symbol.
        fund: Current-year Fundamental (used to derive the fiscal year).

    Returns:
        Oldest-first list of annual FCF values, or None.
    """
    try:
        from src.fundamentals.extraction import FundamentalExtractor

        fy = str(fund.fiscal_year_end or "")
        if not fy or fy.lower() in ("none", "nan", ""):
            return None
        end_year = int(fy[:4])
        years = FundamentalExtractor.from_years(ticker, end_year - 2, end_year)
        history = [
            y.financials.free_cash_flow
            for y in years
            if y.financials.free_cash_flow is not None
        ]
        return history or None
    except Exception as e:
        logger.warning("FCF history fetch failed for %s: %s", ticker, e)
        return None


# ====================================================================
# Node 3: News (Finnhub + Capitol Trades, Pure Python)
# ====================================================================

def news_node(state: VerdictState) -> dict:
    """Fetch recent news and congressional trades for all tickers (Node 3).

    Pure Python — no LLM. The verdict node reads the raw headlines and
    judges sentiment itself.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "news" results and accumulated "errors".
    """
    tickers = state["tickers"]
    results: dict[str, NewsResult] = {}
    errors: list[tuple[str, str]] = []

    def _process(key: str) -> tuple[str, NewsResult, list[str]]:
        local_errors: list[str] = []
        news_text = ""
        news_count = 0
        capitol_buys = capitol_sells = 0

        # Step 1: Finnhub company news (last 5 days)
        try:
            finnhub_news = get_company_news(key, days=5, max_results=15)
            if finnhub_news:
                news_text = format_company_news_for_sentiment(finnhub_news)
                news_count = len(finnhub_news.articles) if hasattr(finnhub_news, "articles") else 0
        except Exception as e:
            logger.warning("Finnhub news failed for %s: %s", key, e)
            local_errors.append(f"news: {e}")

        # Step 2: Capitol trades (last 90 days)
        try:
            from src.capitol.scraper import CapitolTradesScraper
            from src.capitol.stats import get_asset_stats
            import asyncio

            scraper = CapitolTradesScraper()
            capitol_stats = asyncio.run(get_asset_stats(scraper, key, days=90))
            if capitol_stats:
                capitol_buys = capitol_stats.buys
                capitol_sells = capitol_stats.sells
        except Exception as e:
            logger.warning("Capitol stats failed for %s: %s", key, e)

        capitol_net = capitol_buys - capitol_sells
        return key, NewsResult(
            ticker=key,
            news_text=news_text,
            news_count=news_count,
            capitol_buys=capitol_buys,
            capitol_sells=capitol_sells,
            capitol_net_buys=capitol_net,
            raw_summary=f"[{key}] {news_count} articles | capitol net {capitol_net:+d}",
        ), local_errors

    for key, result, local_errors in _map_tickers(
        _process, [t.upper() for t in tickers]
    ):
        results[key] = result
        errors.extend((key, msg) for msg in local_errors)

    return {"news": results, "errors": errors}


# ====================================================================
# Node 4: Verdict (Single LLM Call)
# ====================================================================

_SCENARIO_KEYS = ("bear", "base", "bull")

_VALID_CYCLE_CALLS = ("cyclical", "distressed", "mixed", "unknown")


def _derive_bucket(verdict: str, cycle: Optional[CycleProfile]) -> str:
    """Map an LLM verdict + deterministic cycle profile to a triage bucket.

    Args:
        verdict: INVEST / DISTRESSED / WATCH.
        cycle: Deterministic CycleProfile for the ticker, or None.

    Returns:
        One of DISTRESSED / INVEST / CYCLICAL_TROUGH / WATCH. A WATCH on
        a cyclical-trough profile becomes CYCLICAL_TROUGH — the deep-dive
        bucket for the value-invest flow.
    """
    if verdict == VERDICT_DISTRESSED:
        return BUCKET_DISTRESSED
    if verdict == VERDICT_INVEST:
        return BUCKET_INVEST
    if cycle is not None and cycle.profile == PROFILE_CYCLICAL_TROUGH:
        return BUCKET_CYCLICAL_TROUGH
    return BUCKET_WATCH


def _parse_scenario_probs(raw: object, ticker: str) -> dict[str, float]:
    """Parse and validate LLM scenario probabilities.

    Accepts a {bear, base, bull} mapping of non-negative floats; renormalizes
    to sum to 1.0 when the values are valid but unnormalized. Falls back to
    the neutral 25/50/25 prior on anything malformed (logged).

    Args:
        raw: The raw ``scenario_probs`` value from the LLM response.
        ticker: Ticker symbol (for the log message).

    Returns:
        Dict {"bear": p, "base": p, "bull": p} summing to 1.0.
    """
    default = dict(p.DEFAULT_SCENARIO_PROBS)
    if not isinstance(raw, dict):
        if raw is not None:
            logger.warning("%s: scenario_probs not a dict (%r) — using prior", ticker, raw)
        return default
    try:
        probs = {k: float(raw[k]) for k in _SCENARIO_KEYS}
    except (KeyError, TypeError, ValueError):
        logger.warning("%s: scenario_probs malformed (%r) — using prior", ticker, raw)
        return default
    if any(v < 0 for v in probs.values()):
        logger.warning("%s: negative scenario_probs (%r) — using prior", ticker, raw)
        return default
    total = sum(probs.values())
    if total <= 0:
        logger.warning("%s: scenario_probs sum to 0 — using prior", ticker)
        return default
    return {k: v / total for k, v in probs.items()}


def verdict_node(state: VerdictState) -> dict:
    """Make the INVEST / DISTRESSED / WATCH verdict (Node 4).

    The ONE LLM call per ticker. Receives the combined technical,
    fundamental, and news context and returns the decision with an
    analysis. Falls back to WATCH on failure.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "verdicts" results and accumulated "errors".
    """
    tickers = state["tickers"]
    technical = state.get("technical", {})
    fundamentals = state.get("fundamentals", {})
    news = state.get("news", {})
    base_url = state.get("base_url", DEFAULT_BASE_URL)
    model_name = state.get("model_name", DEFAULT_MODEL)
    results: dict[str, VerdictResult] = {}
    errors: list[tuple[str, str]] = []

    def _process(key: str) -> tuple[str, VerdictResult, Optional[str]]:
        tech = technical.get(key)
        fund = fundamentals.get(key)
        news_result = news.get(key)

        if not all([tech, fund, news_result]):
            return key, VerdictResult(
                ticker=key,
                verdict=VERDICT_WATCH,
                confidence=0.3,
                analysis=f"{key}: incomplete data — insufficient for a verdict.",
                key_risks=["insufficient data"],
                rationale="Not enough data to make a recommendation",
            ), None

        # Hard gate: zero-growth cash runway < MIN_RUNWAY_YEARS dismisses
        # the ticker deterministically — no LLM call.
        if fund.runway is not None and not fund.runway.gate_passed:
            rw = fund.runway
            gate_detail = "; ".join(rw.stress_reasons) or "runway below threshold"
            return key, VerdictResult(
                ticker=key,
                verdict=VERDICT_DISTRESSED,
                confidence=0.9,
                analysis=(
                    f"{key}: dismissed by the zero-growth cash runway gate — "
                    f"{gate_detail}. Liquid assets of ${rw.liquid_assets / 1e6:.0f}M "
                    f"last only {rw.runway_years:.1f} years at the current "
                    f"${rw.annual_burn / 1e6:.0f}M/yr burn (trend {rw.burn_trend})."
                ),
                key_risks=rw.stress_reasons or ["zero-growth runway below 2 years"],
                rationale=(
                    "Hard gate: company cannot survive 2 years on liquid "
                    "assets with zero growth — dismissed."
                ),
                scenario_probs={"bear": 0.85, "base": 0.15, "bull": 0.0},
                scenario_rationale=(
                    "Runway gate failure implies capital raise or restructuring "
                    "is required within 2 years."
                ),
                bucket=BUCKET_DISTRESSED,
            ), None

        context = build_verdict_context(tech, fund, news_result)
        response = _llm_with_retry(
            base_url,
            model_name,
            p.VERDICT_PROMPT.format(ticker=key, context=context),
            system_prompt=p.VERDICT_SYSTEM,
            max_retries=2,
            temperature=0.1,
            fallback={
                "verdict": VERDICT_WATCH,
                "confidence": 0.3,
                "analysis": f"{key}: no analysis data available",
                "key_risks": ["insufficient data for verdict"],
                "rationale": "LLM analysis failed; defaulting to WATCH",
                "scenario_probs": dict(p.DEFAULT_SCENARIO_PROBS),
                "scenario_rationale": "default prior — no LLM analysis",
            },
        )

        # Normalize the verdict vocabulary — anything unexpected → WATCH
        verdict = str(response.get("verdict", VERDICT_WATCH)).upper().strip()
        if verdict not in VALID_VERDICTS:
            logger.warning("Invalid verdict %r for %s — defaulting to WATCH", verdict, key)
            verdict = VERDICT_WATCH

        try:
            confidence = float(response.get("confidence", 0.3))
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.3

        key_risks = response.get("key_risks", [])
        if not isinstance(key_risks, list):
            key_risks = [str(key_risks)]

        scenario_probs = _parse_scenario_probs(response.get("scenario_probs"), key)

        cycle_call = str(response.get("cycle_call", "")).lower().strip()
        if cycle_call not in _VALID_CYCLE_CALLS:
            logger.warning("Invalid cycle_call %r for %s — using unknown", cycle_call, key)
            cycle_call = "unknown"

        return key, VerdictResult(
            ticker=key,
            verdict=verdict,
            confidence=confidence,
            analysis=str(response.get("analysis", "")),
            key_risks=[str(r) for r in key_risks],
            rationale=str(response.get("rationale", "")),
            scenario_probs=scenario_probs,
            scenario_rationale=str(response.get("scenario_rationale", "")),
            bear_case=str(response.get("bear_case", "")),
            cycle_call=cycle_call,
            margin_of_safety=str(response.get("margin_of_safety", "")),
            bucket=_derive_bucket(verdict, fund.cycle),
        ), None

    for key, result, err in _map_tickers(_process, [t.upper() for t in tickers]):
        results[key] = result
        if err:
            errors.append((key, err))

    return {"verdicts": results, "errors": errors}


# ====================================================================
# Node 5: Output (Markdown Report + stdout)
# ====================================================================

_VERDICT_BADGE = {"INVEST": "🟢", "DISTRESSED": "🔴", "WATCH": "🟡"}


def output_node(state: VerdictState) -> dict:
    """Generate the markdown report and stdout summary (Node 5).

    Pure Python formatting — no LLM calls.

    Args:
        state: Current workflow state.

    Returns:
        Empty dict (side effects: writes report file, prints to stdout).
    """
    verdicts = state.get("verdicts", {})
    tickers = state["tickers"]
    date_str = state.get("date", date.today().isoformat())

    # Errors keyed by ticker for the data-issues section
    errors: dict[str, list[str]] = {}
    for ticker, msg in state.get("errors", []):
        errors.setdefault(ticker, []).append(msg)

    report_lines = [f"# Stock Verdict Report — {date_str}\n"]

    # Quick verdict table
    report_lines.append("## Verdicts\n")
    report_lines.append("| Ticker | Verdict | Bucket | Confidence |")
    report_lines.append("|--------|---------|--------|------------|")
    for ticker in tickers:
        key = ticker.upper()
        v = verdicts.get(key)
        badge = _VERDICT_BADGE.get(v.verdict, "") if v else ""
        conf = f"{v.confidence:.0%}" if v else "N/A"
        bucket = v.bucket if v else "N/A"
        report_lines.append(
            f"| {key} | {badge} {v.verdict if v else 'N/A'} | {bucket} | {conf} |"
        )
    report_lines.append("")

    # Data issues
    failed = [t for t in tickers if t.upper() in errors]
    if failed:
        report_lines.append("## ⚠️ Tickers with data issues\n")
        for ticker in failed:
            report_lines.append(f"- **{ticker.upper()}**: {'; '.join(errors[ticker.upper()])}")
        report_lines.append("")

    # Per-ticker detail
    for ticker in tickers:
        key = ticker.upper()
        v = verdicts.get(key)
        tech = state.get("technical", {}).get(key)
        fund = state.get("fundamentals", {}).get(key)
        news_result = state.get("news", {}).get(key)

        report_lines.append(f"\n## {key} — {v.verdict if v else 'N/A'}"
                            f"{f' (confidence {v.confidence:.0%})' if v else ''}\n")

        if v:
            cycle_call = f" | LLM cycle call: {v.cycle_call}" if v.cycle_call else ""
            report_lines.append(f"- **Bucket**: {v.bucket}{cycle_call}\n")

        if fund:
            val_lines = format_valuation_lines(fund)
            if val_lines:
                report_lines.append("### Fundamentals / Valuation\n")
                report_lines.extend(val_lines)
                report_lines.append("")

        if tech:
            report_lines.append(f"### Technical / Projection\n")
            report_lines.append(f"- {tech.raw_summary}\n")

        if news_result and news_result.news_text:
            report_lines.append("### Recent News\n")
            report_lines.append(news_result.news_text)
            report_lines.append("")

        if v:
            report_lines.append(f"### Analysis\n{v.analysis}\n")
            if v.key_risks:
                report_lines.append("### Risks\n")
                for r in v.key_risks:
                    report_lines.append(f"- {r}")
                report_lines.append("")
            if v.rationale:
                report_lines.append(f"### Rationale\n{v.rationale}\n")
            if v.bear_case:
                report_lines.append(f"### Bear Case\n{v.bear_case}\n")
            if v.margin_of_safety:
                report_lines.append(f"### Margin of Safety\n{v.margin_of_safety}\n")
            if v.scenario_probs:
                sp = v.scenario_probs
                report_lines.append("### Scenario Weights (12-month)\n")
                report_lines.append(
                    f"- bear {sp.get('bear', 0):.0%} | base {sp.get('base', 0):.0%} | "
                    f"bull {sp.get('bull', 0):.0%}"
                )
                if v.scenario_rationale:
                    report_lines.append(f"- {v.scenario_rationale}")
                report_lines.append("")

    # Write report file
    report_path = Path(__file__).parent / "reports"
    report_path.mkdir(exist_ok=True)
    report_file = report_path / f"{date_str}_{'_'.join(t.upper() for t in tickers)}.md"
    report_file.write_text("\n".join(report_lines))
    logger.info("Report written to %s", report_file)

    # Stdout summary
    print(f"\n{'=' * 60}")
    print(f"STOCK VERDICTS — {date_str}")
    print(f"{'=' * 60}")
    for ticker in tickers:
        v = verdicts.get(ticker.upper())
        if v:
            print(f"  {v.ticker}: {v.verdict} [{v.bucket}] (confidence {v.confidence:.0%})")
    print(f"{'=' * 60}\n")

    return {}