"""Finnhub-based enrichment for the Pre-Gate screeners (unit 2).

One Finnhub ``company_basic_financials(ticker, "all")`` call per ticker
feeds every valuation / short-interest / leverage gate in the Pre-Gate
tracks (beaten value, squeeze fuel, credit stress). Results are cached
same-day in the ``enrichment_cache`` SQLite table so reruns within a day
skip the network.

Everything is defensive: Finnhub metric keys are read via candidate-key
lists (the payload shape varies by plan/ticker), missing fields become
``None``, and a failed fetch yields an all-``None`` EnrichmentMetrics so
screener gates record ``no_data`` failures instead of crashing.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_DEFAULT_WORKERS = 4

# Finnhub free tier allows 60 calls/minute. Throttle call *starts* to stay
# under it across threads (1.1s ≈ 54/min); override with FINNHUB_MIN_INTERVAL.
_DEFAULT_MIN_INTERVAL = 1.1

# Retries for transient/rate-limit failures (429) inside _fetch_metric.
_MAX_RETRIES = 3
_RETRY_BACKOFF_S = (5.0, 15.0, 30.0)


class _RateLimiter:
    """Global minimum-interval limiter safe across threads."""

    def __init__(self, min_interval: float) -> None:
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        """Block until this thread's slot is available."""
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._min_interval
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)


_RATE_LIMITER = _RateLimiter(float(os.environ.get("FINNHUB_MIN_INTERVAL", _DEFAULT_MIN_INTERVAL)))

# Finnhub reports market capitalization in millions of USD.
_MCAP_SCALE = 1_000_000.0

# Candidate key spellings per metric (first hit wins). Kept as module-level
# constants so the mapping is auditable and testable.
_KEY_MARKET_CAP = ("marketCapitalization",)
_KEY_PB = ("pb",)
_KEY_PS_TTM = ("psTTM", "psAnnual")
_KEY_EV_EBITDA = ("currentEvEbitdaTTM", "currentEvEbitda")
_KEY_SHORT_SHARES = ("shortInterest",)
_KEY_SHORT_PCT = ("shortEquity",)
_KEY_TOTAL_DEBT = ("totalDebt",)
_KEY_CASH = ("totalCash", "cashAndCashEquivalents", "cashAndEquivalents")
_KEY_EBITDA = ("ebitdaTTM", "ebitda")
_KEY_OCF = ("operatingCashFlowTTM", "operatingCashFlow", "cashFromOperations")
_KEY_GM_TTM = ("grossMarginTTM", "grossMargin")
_KEY_GM_ANNUAL = ("grossMarginAnnual",)


class EnrichmentMetrics(BaseModel):
    """Per-ticker valuation / SI / leverage metrics from Finnhub.

    All fields are Optional — a missing metric means the relevant screener
    gate records a ``no_data`` failure rather than guessing.

    Attributes:
        ticker: Stock ticker symbol.
        market_cap: Market capitalization in USD (Finnhub reports millions).
        pb: Price-to-book ratio.
        ps_ttm: Price-to-sales (TTM or annual fallback).
        ev_ebitda: EV/EBITDA (TTM preferred).
        short_interest_shares: Latest reported short interest in shares.
        short_pct_float: Short interest as a percent of float — taken from
            Finnhub's ``shortEquity`` field when it is a plausible percent
            (0 < v <= 100), otherwise None.
        total_debt: Total debt in USD.
        cash: Cash & equivalents in USD.
        ebitda_ttm: EBITDA in USD (TTM when available).
        operating_cash_flow: Operating cash flow in USD (TTM when available).
        gross_margin_ttm: Gross margin percent (TTM).
        gross_margin_annual: Gross margin percent (latest fiscal year).
    """

    ticker: str
    market_cap: Optional[float] = None
    pb: Optional[float] = None
    ps_ttm: Optional[float] = None
    ev_ebitda: Optional[float] = None
    short_interest_shares: Optional[float] = None
    short_pct_float: Optional[float] = None
    total_debt: Optional[float] = None
    cash: Optional[float] = None
    ebitda_ttm: Optional[float] = None
    operating_cash_flow: Optional[float] = None
    gross_margin_ttm: Optional[float] = None
    gross_margin_annual: Optional[float] = None


def _first_number(metric: dict, keys: tuple[str, ...]) -> Optional[float]:
    """Return the first plausibly-numeric value among candidate keys.

    Args:
        metric: Finnhub metric dict.
        keys: Candidate key spellings, in preference order.

    Returns:
        Float value or None.
    """
    for key in keys:
        value = metric.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number:  # reject NaN
            return number
    return None


def parse_enrichment(ticker: str, metric: dict) -> EnrichmentMetrics:
    """Convert a Finnhub metric dict into EnrichmentMetrics.

    Args:
        ticker: Stock ticker symbol.
        metric: The ``metric`` block from ``company_basic_financials``.

    Returns:
        EnrichmentMetrics with None for anything missing/unparseable.
    """
    metric = metric or {}
    mcap = _first_number(metric, _KEY_MARKET_CAP)
    short_pct = _first_number(metric, _KEY_SHORT_PCT)
    if short_pct is not None and not (0 < short_pct <= 100):
        # Finnhub's shortEquity units are not guaranteed to be a percent —
        # only trust it in the plausible range.
        short_pct = None
    return EnrichmentMetrics(
        ticker=ticker.upper(),
        market_cap=mcap * _MCAP_SCALE if mcap is not None else None,
        pb=_first_number(metric, _KEY_PB),
        ps_ttm=_first_number(metric, _KEY_PS_TTM),
        ev_ebitda=_first_number(metric, _KEY_EV_EBITDA),
        short_interest_shares=_first_number(metric, _KEY_SHORT_SHARES),
        short_pct_float=short_pct,
        total_debt=_first_number(metric, _KEY_TOTAL_DEBT),
        cash=_first_number(metric, _KEY_CASH),
        ebitda_ttm=_first_number(metric, _KEY_EBITDA),
        operating_cash_flow=_first_number(metric, _KEY_OCF),
        gross_margin_ttm=_first_number(metric, _KEY_GM_TTM),
        gross_margin_annual=_first_number(metric, _KEY_GM_ANNUAL),
    )


def _default_sqlite_path() -> Path:
    from src.config import settings

    return Path(settings.database.sqlite_path)


class EnrichmentCache:
    """Same-day SQLite cache of raw Finnhub metric payloads.

    Args:
        sqlite_path: Database file path. Defaults to the configured
            ``data/stocks.db``.
    """

    def __init__(self, sqlite_path: Optional[str] = None) -> None:
        """Initialize the cache, creating the table if needed."""
        self._sqlite_path = Path(sqlite_path) if sqlite_path else _default_sqlite_path()
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS enrichment_cache (
                    ticker       TEXT NOT NULL,
                    fetched_date TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    PRIMARY KEY (ticker, fetched_date)
                );
            """)

    def get(self, ticker: str, fetched_date: str) -> Optional[dict]:
        """Return today's cached raw metric dict, or None if missing/stale."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            row = conn.execute(
                "SELECT metrics_json FROM enrichment_cache "
                "WHERE ticker = ? AND fetched_date = ?",
                (ticker.upper(), fetched_date),
            ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except (TypeError, ValueError):
            return None

    def put(self, ticker: str, metric: dict, fetched_date: str) -> None:
        """Store the raw metric dict for today."""
        with sqlite3.connect(str(self._sqlite_path)) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO enrichment_cache "
                "(ticker, fetched_date, metrics_json) VALUES (?, ?, ?)",
                (ticker.upper(), fetched_date, json.dumps(metric)),
            )
            conn.commit()


_CLIENT_LOCK = threading.Lock()
_CLIENT: object = None


def _get_client():
    """Return a shared finnhub.Client (session keep-alive reused).

    Creating one client per call means a fresh TCP+TLS handshake per
    ticker (~54/min at the throttle rate), which Finnhub connection-throttles
    with SYN drops (ConnectTimeoutError). One shared session reuses the
    connection instead.

    Returns:
        The shared client, or None when finnhub is unavailable or no API
        key is configured.
    """
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        try:
            import finnhub
            from src.config import settings

            api_key = settings.finnhub.api_key
            if not api_key:
                logger.warning("Finnhub API key not configured — enrichment unavailable")
                return None
            _CLIENT = finnhub.Client(api_key=api_key)
            return _CLIENT
        except ImportError:
            logger.warning("finnhub package not installed — enrichment unavailable")
            return None


def _is_rate_limit(exc: Exception) -> bool:
    """True when the exception looks like a Finnhub 429 rate-limit error."""
    return "429" in str(exc) or "Too many requests" in str(exc)


def _fetch_metric(ticker: str) -> Optional[dict]:
    """Fetch the raw Finnhub metric block for one ticker.

    Throttled globally (see :data:`_RATE_LIMITER`) and retried with
    backoff on 429 rate-limit responses.

    Returns:
        Raw metric dict, or None when the client is unavailable or the
        call fails after retries (logged as WARNING).
    """
    try:
        client = _get_client()
        if client is None:
            return None

        for attempt in range(_MAX_RETRIES + 1):
            _RATE_LIMITER.wait()
            try:
                payload = client.company_basic_financials(ticker, "all")
                metric = payload.get("metric") if isinstance(payload, dict) else None
                return metric if isinstance(metric, dict) else {}
            except Exception as exc:  # noqa: BLE001 — retry only on 429
                if not _is_rate_limit(exc) or attempt == _MAX_RETRIES:
                    raise
                backoff = _RETRY_BACKOFF_S[min(attempt, len(_RETRY_BACKOFF_S) - 1)]
                logger.warning(
                    "Finnhub rate-limited on %s (attempt %d/%d) — retrying in %.0fs",
                    ticker, attempt + 1, _MAX_RETRIES + 1, backoff,
                )
                time.sleep(backoff)
    except Exception as exc:  # noqa: BLE001 — network boundary
        logger.warning("Finnhub metrics fetch failed for %s: %s", ticker, exc)
        return None


def enrich_tickers(
    tickers: list[str],
    cache: Optional[EnrichmentCache] = None,
    use_cache: bool = True,
    max_workers: int = _DEFAULT_WORKERS,
) -> dict[str, EnrichmentMetrics]:
    """Enrich tickers with Finnhub metrics (cached same-day).

    Cache hits skip the network. Tickers with a failed fetch get an
    all-None EnrichmentMetrics so downstream gates record ``no_data``
    instead of disappearing.

    Args:
        tickers: Ticker symbols to enrich.
        cache: EnrichmentCache instance; a default (configured DB) is
            created when None.
        use_cache: Serve from / store in the same-day cache.
        max_workers: Parallel fetch threads (default 4).

    Returns:
        Mapping of ticker to EnrichmentMetrics (one per requested ticker).
    """
    if not tickers:
        return {}

    cache = cache or EnrichmentCache()
    today = datetime.now(timezone.utc).date().isoformat()
    results: dict[str, EnrichmentMetrics] = {}
    stale: list[str] = []

    for ticker in tickers:
        cached = cache.get(ticker, today) if use_cache else None
        if cached is not None:
            results[ticker.upper()] = parse_enrichment(ticker, cached)
        else:
            stale.append(ticker)

    if stale:
        workers = max(1, min(max_workers, len(stale)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Iterate the map lazily (submission order) so each successful
            # fetch is cached as soon as its result arrives — a crash or
            # kill mid-run keeps earlier progress instead of losing every
            # API call made so far.
            for ticker, metric in zip(stale, pool.map(_fetch_metric, stale)):
                if metric is None:
                    results[ticker.upper()] = EnrichmentMetrics(ticker=ticker.upper())
                    continue
                if use_cache:
                    cache.put(ticker, metric, today)
                results[ticker.upper()] = parse_enrichment(ticker, metric)

    logger.info(
        "Enriched %d tickers (%d cache hits, %d fetched)",
        len(results), len(results) - len(stale), len(stale),
    )
    return results