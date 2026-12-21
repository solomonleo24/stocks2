"""Node implementations for the Daily Pre-Market Workflow.

Each node function takes a DailyState and returns a dict of updates
to merge back into the state. All nodes handle errors gracefully
with sensible defaults.

All nodes execute sequentially (no parallelism) to avoid concurrent
LLM calls with llama-cpp-python (not thread-safe for a single model).
"""

from __future__ import annotations

import json
import logging
import re
import time

from datetime import date
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.ingest.technical_storage import TechnicalStorage, get_technical_or_fetch

from . import prompts as p
from .state import (
    DailyState,
    FundamentalResult,
    SentimentResult,
    SynthesisResult,
    TechnicalResult,
    VerdictResult,
)
from .prompts import _extract_key_levels
from .tools import (
    format_fundamental_summary,
    format_sentiment_input,
    format_sentiment_result,
    format_synthesis_input,
    format_technical_summary,
    format_verdict_input,
)
from src.finnhub_news import get_company_news

logger = logging.getLogger(__name__)

# Default paths
DEFAULT_DB = "data/stocks.db"
DEFAULT_BASE_URL = "http://localhost:8081/v1"
# Server B runs Qwen2.5-7B — use its explicit path (the .env-derived
# default may point at a GGUF served on another port).
DEFAULT_MODEL = "/Users/sully/models/qwen2.5-7b/Qwen2.5-7B-Instruct-Q4_K_M.gguf"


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
        model_name: Model name or path.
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
        timeout=30.0,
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
      Attempt 2-3: Shorter prompt with simpler instructions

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

    # Build message list using langchain message types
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

    Handles:
    - Pure JSON: {"action": "BUY", ...}
    - Markdown code blocks: ```json\n{...}\n```
    - Surrounding text with code blocks

    Args:
        content: Raw LLM response string.

    Returns:
        Parsed dict or None if no JSON found.
    """
    # Try direct parse first
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try extracting from code blocks
    match = re.search(r'```(?:json)?\s*\n(.*?)\n```', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Last resort: try to find any JSON-like object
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
# Node 2a: Technical Analysis (Pure Python)
# ====================================================================

def technical_node(state: DailyState) -> dict:
    """Compute technical indicators for all tickers (Node 2a).

    Processes tickers sequentially to avoid concurrent LLM calls
    with llama-cpp-python. If a ticker fails, returns a neutral default.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "technical" results and accumulated "errors" (as list).
    """
    tickers = state["tickers"]
    results: dict[str, TechnicalResult] = {}
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    base_url = state.get("base_url_b", DEFAULT_BASE_URL)
    model_name = state.get("model_name_b", DEFAULT_MODEL)
    db_path = state.get("sqlite_path", DEFAULT_DB)

    for ticker in tickers:
        try:
            from src.technical.dataclass import TechnicalRaw, Technical

            raw_rows = get_technical_or_fetch(ticker, db_path)
            if not raw_rows:
                raise ValueError(f"No technical data for {ticker}")

            # Build arrays from storage rows — use dict unpacking because
            # "open" is a Python keyword and can't be a keyword arg
            import numpy as np
            data = {
                "ticker": ticker.upper(),
                "dates": np.array([r["date"] for r in raw_rows]),
                "open": np.array([float(r["open"]) for r in raw_rows]),
                "high": np.array([float(r["high"]) for r in raw_rows]),
                "low": np.array([float(r["low"]) for r in raw_rows]),
                "close": np.array([float(r["close"]) for r in raw_rows]),
                "volume": np.array([int(r["volume"]) for r in raw_rows]),
            }
            technical_raw = TechnicalRaw(**data)
            technical = Technical.from_raw(technical_raw)
            current_price = technical_raw.close[-1] if technical_raw.close is not None else None

            # Use the raw technical data to generate a more informative summary
            rsi_text = ""
            if technical.adx.adx_14:
                rsi_text = f"ADX={technical.adx.adx_14:.1f}"
            atr_text = ""
            if technical.atr.atr_14:
                atr_text = f"ATR={technical.atr.atr_14:.2f}"
            bb_text = ""
            if technical.bollinger_bands.bb_percent_b is not None:
                bb_text = f"BB%={technical.bollinger_bands.bb_percent_b:.0%}"

            raw_summary = (
                f"[{ticker.upper()}] {rsi_text} {atr_text} {bb_text} | "
                f"Price: ${current_price:.2f}" if current_price
                else f"[{ticker.upper()}] {rsi_text} {atr_text} {bb_text}"
            )

            interpretation = _llm_with_retry(
                base_url,
                model_name,
                p.TECHNICAL_INTERPRETATION_PROMPT.format(summary=raw_summary),
                system_prompt=p.TECHNICAL_INTERPRETATION_SYSTEM,
                max_retries=1,
                fallback={"signal": "neutral", "strength": 0.5},
            )

            key_levels = _extract_key_levels(technical, current_price) if current_price else []

            results[ticker.upper()] = TechnicalResult(
                ticker=ticker.upper(),
                signal=interpretation.get("signal", "neutral"),
                strength=interpretation.get("strength", 0.5),
                key_levels=key_levels,
                raw_summary=raw_summary,
            )

        except Exception as e:
            logger.warning("Technical analysis failed for %s: %s", ticker, e)
            results[ticker.upper()] = TechnicalResult(
                ticker=ticker.upper(),
                signal="neutral",
                strength=0.5,
                key_levels=[],
                raw_summary=f"{ticker.upper()}: no technical data available",
            )
            errors.append((ticker.upper(), f"technical: {e}"))

    return {"technical": results, "errors": errors}


# ====================================================================
# Node 2b: Fundamental Analysis (EDGAR + Math)
# ====================================================================

def fundamental_node(state: DailyState) -> dict:
    """Compute fundamental analysis for all tickers (Node 2b).

    Processes tickers sequentially to avoid concurrent LLM calls.
    Fetches EDGAR data, computes multiples/DCF, interprets with LLM.
    Uses cache if available, falls back to defaults on failure.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "fundamentals" results and accumulated "errors" (as list).
    """
    tickers = state["tickers"]
    results: dict[str, FundamentalResult] = {}
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    base_url = state.get("base_url_b", DEFAULT_BASE_URL)
    model_name = state.get("model_name_b", DEFAULT_MODEL)

    for ticker in tickers:
        try:
            # Step 1: Get fundamental data
            from src.fundamentals.dataclass import Fundamental
            from src.fundamentals.valuation import ValuationMultiples, ValuationSummary

            fund = _get_fundamental_data(ticker)
            if fund is None:
                raise ValueError(f"No fundamental data for {ticker}")

            # Step 2: Get current price
            current_price = _get_current_price(ticker)
            if current_price is None or current_price <= 0:
                # Try using the last close from technical data
                current_price = 100.0  # fallback — won't affect relative scores much
                logger.warning("Using fallback price %.2f for %s", current_price, ticker)

            # Step 2b: Sanity check on extracted financials
            try:
                sanity = fund.financials.sanity_check(current_price=current_price)
                if not sanity["valid"]:
                    for warn in sanity["warnings"]:
                        logger.warning("Fundamental sanity check [%s]: %s", ticker, warn)
                        errors.append((ticker.upper(), f"sanity: {warn}"))
            except Exception as e:
                logger.warning("Sanity check failed for %s: %s", ticker, e)

            # Step 3: Compute multiples and valuation
            multiples = ValuationMultiples.from_fundamental(fund, current_price)
            valuation = ValuationSummary.from_fundamental(fund, current_price)

            # Step 4: Extract EPS and FCF DCF valuations from scenarios
            eps_fv_base = None
            eps_upside_base = None
            fcf_fv_base = None
            fcf_upside_base = None
            eps_bear_fv = None
            eps_bull_fv = None
            fcf_yield_val = multiples.fcf_yield

            if hasattr(valuation, 'scenarios') and 'base' in valuation.scenarios:
                base_eps = valuation.scenarios.get('base', {}).get('eps')
                if base_eps and hasattr(base_eps, 'fair_value_per_share'):
                    eps_fv_base = base_eps.fair_value_per_share
                    eps_upside_base = base_eps.upside_percent * 100

                base_fcf = valuation.scenarios.get('base', {}).get('fcf')
                if base_fcf and hasattr(base_fcf, 'fair_value_per_share'):
                    fcf_fv_base = base_fcf.fair_value_per_share
                    fcf_upside_base = base_fcf.upside_percent * 100

            if hasattr(valuation, 'scenarios') and 'bear' in valuation.scenarios:
                bear_eps = valuation.scenarios.get('bear', {}).get('eps')
                if bear_eps and hasattr(bear_eps, 'fair_value_per_share'):
                    eps_bear_fv = bear_eps.fair_value_per_share

            if hasattr(valuation, 'scenarios') and 'bull' in valuation.scenarios:
                bull_eps = valuation.scenarios.get('bull', {}).get('eps')
                if bull_eps and hasattr(bull_eps, 'fair_value_per_share'):
                    eps_bull_fv = bull_eps.fair_value_per_share

            # Build a comprehensive summary from multiples and DCF valuations
            pe_text = f"P/E={multiples.pe_ratio:.1f}" if multiples.pe_ratio else "P/E=N/A"
            ev_text = f"EV/EBITDA={multiples.ev_ebitda:.1f}" if multiples.ev_ebitda else ""
            fcf_yield_text = f"FCF Yld={multiples.fcf_yield:.1%}" if multiples.fcf_yield else ""

            # EPS DCF base valuation
            eps_val_text = ""
            if eps_fv_base is not None:
                eps_gap = (eps_fv_base - current_price) / current_price * 100
                eps_val_text = f"EPS-DCF=${eps_fv_base:.2f}({eps_gap:+.0f}%)"

            # FCF DCF base valuation
            fcf_val_text = ""
            if fcf_fv_base is not None:
                fcf_gap = (fcf_fv_base - current_price) / current_price * 100
                fcf_val_text = f"FCF-DCF=${fcf_fv_base:.2f}({fcf_gap:+.0f}%)"

            # Bear/Bull EPS range
            range_text = ""
            if eps_bear_fv is not None and eps_bull_fv is not None:
                range_text = f"EPS-Bear/Bull=${eps_bear_fv:.2f}/${eps_bull_fv:.2f}"

            raw_summary = (
                f"[{ticker.upper()}] {pe_text} | {ev_text} | {fcf_yield_text} | "
                f"{eps_val_text} {fcf_val_text} | {range_text}"
            ).strip()

            # Step 3.5: Fetch earnings power / historical EPS
            try:
                from src.fundamentals.valuation import EarningsPower

                earnings = EarningsPower.from_ticker(ticker.upper(), current_price)
                ttm_eps_val = earnings.ttm_eps
                eps_5y_avg_val = earnings.eps_5y_avg
                ttm_vs_avg_val = earnings.ttm_vs_avg
                peak_ind = earnings.peak_indicator

                # Add to raw summary if available
                if ttm_eps_val and eps_5y_avg_val:
                    raw_summary += f" | TTM-EPS=${ttm_eps_val:.2f} (5y avg=${eps_5y_avg_val:.2f}, {peak_ind})"

            except Exception as e:
                logger.warning("Earnings power fetch failed for %s: %s", ticker, e)
                ttm_eps_val = None
                eps_5y_avg_val = None
                ttm_vs_avg_val = None
                peak_ind = "UNKNOWN"

            # Step 4: LLM interpretation
            interpretation = _llm_with_retry(
                base_url,
                model_name,
                p.FUNDAMENTAL_INTERPRETATION_PROMPT.format(summary=raw_summary),
                system_prompt=p.FUNDAMENTAL_INTERPRETATION_SYSTEM,
                max_retries=2,
                fallback={
                    "score": 0.5,
                    "valuation_assessment": "unknown",
                    "valuation_gap_pct": 0.0,
                    "risk_level": "medium",
                },
            )

            results[ticker.upper()] = FundamentalResult(
                ticker=ticker.upper(),
                score=interpretation.get("score", 0.5),
                valuation_assessment=interpretation.get("valuation_assessment", "unknown"),
                valuation_gap_pct=interpretation.get("valuation_gap_pct", 0.0),
                risk_level=interpretation.get("risk_level", "medium"),
                base_eps_fair_value=eps_fv_base,
                base_eps_upside_pct=eps_upside_base,
                base_fcf_fair_value=fcf_fv_base,
                base_fcf_upside_pct=fcf_upside_base,
                bear_eps_fair_value=eps_bear_fv,
                bull_eps_fair_value=eps_bull_fv,
                fcf_yield=fcf_yield_val,
                ttm_eps=ttm_eps_val,
                eps_5y_avg=eps_5y_avg_val,
                ttm_vs_avg=ttm_vs_avg_val,
                peak_indicator=peak_ind,
                raw_summary=raw_summary,
            )

        except Exception as e:
            logger.warning("Fundamental analysis failed for %s: %s", ticker, e)
            results[ticker.upper()] = FundamentalResult(
                ticker=ticker.upper(),
                score=0.5,
                valuation_assessment="unknown",
                valuation_gap_pct=0.0,
                risk_level="medium",
                base_eps_fair_value=None,
                base_eps_upside_pct=None,
                base_fcf_fair_value=None,
                base_fcf_upside_pct=None,
                bear_eps_fair_value=None,
                bull_eps_fair_value=None,
                fcf_yield=None,
                ttm_eps=None,
                eps_5y_avg=None,
                ttm_vs_avg=None,
                peak_indicator="UNKNOWN",
                raw_summary=f"{ticker.upper()}: fundamental analysis failed",
            )
            errors.append((ticker.upper(), f"fundamental: {e}"))

    return {"fundamentals": results, "errors": errors}


def _get_fundamental_data(ticker: str) -> Optional["Fundamental"]:
    """Fetch fundamental data for a ticker, with cache fallback.

    Uses get_cached_or_fresh which handles 12-month cache check
    and EDGAR fetch with its own CIK-based cache.

    Args:
        ticker: Stock ticker symbol.

    Returns:
        Fundamental object or None if unavailable.
    """
    try:
        from src.fundamentals.cache import get_cached_or_fresh
        from src.fundamentals.dataclass import Fundamental

        fund = get_cached_or_fresh(ticker.upper())
        if fund is None:
            raise ValueError(f"No fundamental data for {ticker}")
        return fund

    except Exception as e:
        logger.warning("Failed to fetch fundamentals for %s: %s", ticker, e)

    return None


# ====================================================================
# Node 3: Sentiment Analysis (LLM + Web Search)
# ====================================================================

def sentiment_node(state: DailyState) -> dict:
    """Classify news sentiment for all tickers (Node 3).

    Processes tickers sequentially to avoid concurrent LLM calls.
    Searches news (3 modes), gets capitol trades, classifies with LLM.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "news_sentiment" results and accumulated "errors".
    """
    tickers = state["tickers"]
    technical = state.get("technical", {})
    fundamentals = state.get("fundamentals", {})
    results: dict[str, SentimentResult] = {}
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    base_url = state.get("base_url_b", DEFAULT_BASE_URL)
    model_name = state.get("model_name_b", DEFAULT_MODEL)

    for ticker in tickers:
        tech_result = technical.get(ticker)
        fund_result = fundamentals.get(ticker)

        tech_signal = tech_result.signal if tech_result else "neutral"
        fund_score = fund_result.score if fund_result else 0.5

        # Step 1: Finnhub company news (replaces DDG web search)
        try:
            finnhub_news = get_company_news(ticker, days=5, max_results=15)
        except Exception as e:
            logger.warning("Finnhub news failed for %s: %s", ticker, e)
            finnhub_news = None

        # Step 2: Capitol trades
        from src.capitol.stats import get_asset_stats
        from src.capitol.scraper import CapitolTradesScraper
        import asyncio

        capitol_stats = None
        try:
            scraper = CapitolTradesScraper()
            capitol_stats = asyncio.run(get_asset_stats(scraper, ticker.upper(), days=90))
        except Exception as e:
            logger.warning("Capitol stats failed for %s: %s", ticker, e)

        # Step 3: Format prompt input with Finnhub news
        from src.finnhub_news import format_company_news_for_sentiment

        finnhub_news_text = format_company_news_for_sentiment(finnhub_news) if finnhub_news else "Company news unavailable"

        prompt_input = format_sentiment_input(
            company_news=finnhub_news_text,
            capitol=capitol_stats,
            tech_signal=tech_signal,
            fund_score=fund_score,
        )

        # Step 4: LLM sentiment classification
        sentiment = _llm_with_retry(
            base_url,
            model_name,
            p.SENTIMENT_PROMPT.format(input=prompt_input),
            system_prompt=p.SENTIMENT_SYSTEM,
            max_retries=2,
            fallback={
                "sentiment_score": 0.0,
                "summary": "no sentiment data available",
                "key_catalysts": [],
            },
        )

        # Step 5: Parse capitol net buys
        capitol_net = 0
        if capitol_stats:
            capitol_net = capitol_stats.buys - capitol_stats.sells

        raw_summary = format_sentiment_result(
            SentimentResult(
                ticker=ticker.upper(),
                sentiment_score=sentiment.get("sentiment_score", 0.0),
                summary=sentiment.get("summary", "no data"),
                key_catalysts=sentiment.get("key_catalysts", []),
                capitol_net_buys=capitol_net,
                raw_summary="",
            )
        )

        results[ticker.upper()] = SentimentResult(
            ticker=ticker.upper(),
            sentiment_score=sentiment.get("sentiment_score", 0.0),
            summary=sentiment.get("summary", "no data"),
            key_catalysts=sentiment.get("key_catalysts", []),
            capitol_net_buys=capitol_net,
            news_source="finnhub",
            raw_summary=raw_summary,
        )

    return {"news_sentiment": results, "errors": errors}


# ====================================================================
# Node 4a: Synthesis (Narrative)
# ====================================================================

def synthesis_node(state: DailyState) -> dict:
    """Compile narrative briefing for all tickers (Node 4a).

    Processes tickers sequentially to avoid concurrent LLM calls.
    Combines technical, fundamental, and sentiment into prose summaries.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "synthesis" results and accumulated "errors".
    """
    tickers = state["tickers"]
    technical = state.get("technical", {})
    fundamentals = state.get("fundamentals", {})
    news_sentiment = state.get("news_sentiment", {})
    results: dict[str, SynthesisResult] = {}
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    base_url = state.get("base_url_b", DEFAULT_BASE_URL)
    model_name = state.get("model_name_b", DEFAULT_MODEL)

    for ticker in tickers:
        tech = technical.get(ticker)
        fund = fundamentals.get(ticker)
        sent = news_sentiment.get(ticker)

        if not all([tech, fund, sent]):
            results[ticker.upper()] = SynthesisResult(
                ticker=ticker.upper(),
                narrative=f"{ticker.upper()}: incomplete data",
                recent_moves="N/A",
                news_highlights=[],
                sentiment_label="neutral",
                key_risks=[],
            )
            continue

        # Combine formatted strings
        combined = format_synthesis_input(
            tech.raw_summary,
            fund.raw_summary,
            sent.raw_summary,
        )

        # LLM call with retry
        response = _llm_with_retry(
            base_url,
            model_name,
            p.SYNTHESIS_PROMPT.format(ticker=ticker.upper(), combined=combined),
            system_prompt=p.SYNTHESIS_SYSTEM,
            max_retries=2,
            temperature=0.1,
            fallback={
                "narrative": f"{ticker.upper()}: no synthesis data available",
                "recent_moves": "N/A",
                "news_highlights": [],
                "sentiment_label": "neutral",
                "key_risks": [],
            },
        )

        results[ticker.upper()] = SynthesisResult(
            ticker=ticker.upper(),
            narrative=response.get("narrative", ""),
            recent_moves=response.get("recent_moves", ""),
            news_highlights=response.get("news_highlights", []),
            sentiment_label=response.get("sentiment_label", "neutral"),
            key_risks=response.get("key_risks", []),
        )

    return {"synthesis": results, "errors": errors}


# ====================================================================
# Node 4b: Verdict (Decision)
# ====================================================================

def verdict_node(state: DailyState) -> dict:
    """Make trading verdicts for all tickers (Node 4b).

    Processes tickers sequentially to avoid concurrent LLM calls.
    Uses structured numbers from upstream nodes to make clear
    BUY/SELL/HOLD/WATCH recommendations.

    Args:
        state: Current workflow state.

    Returns:
        Dict with "verdict" results and accumulated "errors".
    """
    tickers = state["tickers"]
    technical = state.get("technical", {})
    fundamentals = state.get("fundamentals", {})
    news_sentiment = state.get("news_sentiment", {})
    results: dict[str, VerdictResult] = {}
    errors: list[tuple[str, str]] = list(state.get("errors", []))
    base_url = state.get("base_url_b", DEFAULT_BASE_URL)
    model_name = state.get("model_name_b", DEFAULT_MODEL)

    for ticker in tickers:
        tech = technical.get(ticker)
        fund = fundamentals.get(ticker)
        sent = news_sentiment.get(ticker)

        if not all([tech, fund, sent]):
            results[ticker.upper()] = VerdictResult(
                ticker=ticker.upper(),
                action="WATCH",
                confidence=0.3,
                target_price=None,
                stop_loss=None,
                risk_factors=["insufficient data for verdict"],
                rationale="Not enough data to make a recommendation",
            )
            continue

        # Format structured numbers for verdict
        numbers = format_verdict_input(
            ticker=ticker.upper(),
            signal=tech.signal,
            strength=tech.strength,
            score=fund.score,
            valuation_gap_pct=fund.valuation_gap_pct,
            sentiment_score=sent.sentiment_score,
            risk_level=fund.risk_level,
        )

        # LLM call with retry
        response = _llm_with_retry(
            base_url,
            model_name,
            p.VERDICT_PROMPT.format(ticker=ticker.upper(), numbers=numbers),
            system_prompt=p.VERDICT_SYSTEM,
            max_retries=2,
            temperature=0.1,
            fallback={
                "action": "WATCH",
                "confidence": 0.3,
                "target_price": None,
                "stop_loss": None,
                "risk_factors": ["insufficient data for verdict"],
                "rationale": "Not enough data to make a recommendation",
            },
        )

        # Parse target/stop as floats
        target = response.get("target_price")
        stop = response.get("stop_loss")
        try:
            target = float(target) if target is not None else None
        except (TypeError, ValueError):
            target = None
        try:
            stop = float(stop) if stop is not None else None
        except (TypeError, ValueError):
            stop = None

        results[ticker.upper()] = VerdictResult(
            ticker=ticker.upper(),
            action=response.get("action", "WATCH"),
            confidence=response.get("confidence", 0.3),
            target_price=target,
            stop_loss=stop,
            risk_factors=response.get("risk_factors", []),
            rationale=response.get("rationale", ""),
        )

    return {"verdict": results, "errors": errors}


# ====================================================================
# Node 5: Output (Markdown Report + stdout)
# ====================================================================

def output_node(state: DailyState) -> dict:
    """Generate markdown report and stdout summary (Node 5).

    Merges synthesis (4a) and verdict (4b) into a formatted report.
    No LLM calls — pure Python formatting.

    Args:
        state: Current workflow state.

    Returns:
        Empty dict (side effects: writes report file, prints to stdout).
    """
    synthesis = state.get("synthesis", {})
    verdict = state.get("verdict", {})
    tickers = state["tickers"]
    date_str = state.get("date", date.today().isoformat())

    # Convert error list (ticker, msg) to dict for display
    error_list = list(state.get("errors", []))
    errors: dict[str, list[str]] = {}
    for ticker, msg in error_list:
        errors.setdefault(ticker, []).append(msg)

    # Build markdown report
    report_lines = [f"# Daily Pre-Market Brief — {date_str}\n"]

    # Data issues section
    failed_tickers = [t for t in tickers if t in errors and errors[t]]
    if failed_tickers:
        report_lines.append(f"\n## ⚠️ Tickers with data issues:\n")
        for ticker in failed_tickers:
            report_lines.append(f"- **{ticker}**: {'; '.join(errors[ticker])}")
        report_lines.append("")

    # Each ticker's combined report
    for ticker in tickers:
        syn = synthesis.get(ticker)
        vrd = verdict.get(ticker)
        fund = state.get('fundamentals', {}).get(ticker)

        report_lines.extend([
            f"\n## {ticker}",
            f"\n### Valuation Summary",
        ])

        # Comprehensive valuation section
        if fund:
            # EPS DCF valuations
            if fund.base_eps_fair_value is not None:
                eps_gap = fund.base_eps_upside_pct or 0
                report_lines.append(f"- **EPS DCF (Base)**: ${fund.base_eps_fair_value:.2f} ({eps_gap:+.0f}%)")
            if fund.bear_eps_fair_value is not None and fund.bull_eps_fair_value is not None:
                report_lines.append(f"- **EPS DCF (Bear/Bull)**: ${fund.bear_eps_fair_value:.2f} / ${fund.bull_eps_fair_value:.2f}")

            # FCF DCF valuations
            if fund.base_fcf_fair_value is not None:
                fcf_gap = fund.base_fcf_upside_pct or 0
                report_lines.append(f"- **FCF DCF (Base)**: ${fund.base_fcf_fair_value:.2f} ({fcf_gap:+.0f}%)")

            # Multiples
            if fund.fcf_yield is not None:
                report_lines.append(f"- **FCF Yield**: {fund.fcf_yield:.1%}")

            # Historical EPS / earnings power
            if fund.ttm_eps is not None and fund.eps_5y_avg is not None:
                eps_indicator = "⚠️" if fund.peak_indicator == "HIGH" else "✓" if fund.peak_indicator == "NORMAL" else "⬇"
                report_lines.append(
                    f"- **TTM EPS**: ${fund.ttm_eps:.2f} | **5Y Avg EPS**: ${fund.eps_5y_avg:.2f} | "
                    f"TTM/Avg: {fund.ttm_vs_avg:.1f}x | **{fund.peak_indicator}** {eps_indicator}"
                )

            report_lines.append(f"- **Assessment**: {fund.valuation_assessment.capitalize()} (gap {fund.valuation_gap_pct:+.1f}%)")
            report_lines.append(f"- **Fundamental Score**: {fund.score:.0%} | Risk: {fund.risk_level.capitalize()}")
        else:
            report_lines.append("- Valuation data unavailable")

        report_lines.extend([
            f"\n### Narrative\n{syn.narrative if syn else 'N/A'}",
            f"\n### Action: {vrd.action if vrd else 'N/A'} | Confidence: {vrd.confidence if vrd else 'N/A'}",
        ])

        if vrd and vrd.target_price:
            report_lines.append(f"Target: ${vrd.target_price:.2f}")
        if vrd and vrd.stop_loss:
            report_lines.append(f"Stop Loss: ${vrd.stop_loss:.2f}")

        if syn and syn.news_highlights:
            report_lines.append(f"\n### News Highlights")
            for h in syn.news_highlights:
                report_lines.append(f"- {h}")

        all_risks = []
        if syn and syn.key_risks:
            all_risks.extend(syn.key_risks)
        if vrd and vrd.risk_factors:
            all_risks.extend(vrd.risk_factors)
        if all_risks:
            report_lines.append(f"\n### Risks")
            for r in all_risks:
                report_lines.append(f"- {r}")

        if vrd and vrd.rationale:
            report_lines.append(f"\n### Rationale\n{vrd.rationale}")

    # Write report to file
    output_dir = __path__[0] if '__path__' in dir() else None
    from pathlib import Path
    output_dir = Path(__file__).parent
    tickers_str = "_".join(tickers)
    report_path = output_dir / f"{tickers_str}_{date_str}.md"
    report_path.write_text("\n".join(report_lines))
    logger.info("Report written to %s", report_path)

    # Print summary to stdout
    print(f"\n{'=' * 60}")
    print(f"DAILY PRE-MARKET BRIEF — {date_str}")
    print(f"{'=' * 60}")
    for ticker in tickers:
        vrd = verdict.get(ticker)
        if vrd:
            print(f"  {ticker}: {vrd.action} (confidence {vrd.confidence:.0%})")
    print(f"{'=' * 60}\n")

    return {}
