"""Live universe resolution via the Nasdaq trader screener API.

Pulls the full set of listings matching sector + market-cap filters directly
from ``api.nasdaq.com`` on every call — **no caching**. The endpoint is
unofficial and fronted by aggressive Akamai bot detection:

- Plain HTTP clients (httpx/requests/curl) are dropped on many networks.
- A **real Chromium in new-headless mode** (Playwright, ``channel="chromium"``)
  passes the fingerprint check reliably.

Transport strategy (``use_browser``):
    - ``None`` (default, "auto"): try httpx first (fast); on failure fall
      back to the Playwright browser transport.
    - ``True``: browser transport only.
    - ``False``: httpx only.

Parsing is defensive: rows with missing/invalid fields are skipped with a
WARNING. Confirmed live payload shape (``tableonly=false``): rows at
``data.table.rows`` with keys ``symbol``, ``name``, ``lastsale``,
``marketCap`` (comma-grouped number), ``pctchange``, ``url``. Rows carry no
volume field — volume gating happens in the screeners against fetched price
history.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import httpx

from .models import UniverseEntry

logger = logging.getLogger(__name__)

SCREENING_API_URL = "https://api.nasdaq.com/api/screener/stocks"

# Same-day JSON cache for universe pulls. The Nasdaq endpoint is slow and
# bot-gated (httpx timeouts + browser fallback cost ~30-90s per call), and
# the same sector/marketcap universe is usually screened repeatedly within
# one day. Cache entries expire at the next UTC midnight.
_DEFAULT_CACHE_PATH = Path("data") / "universe_cache.json"

# In "auto" mode the httpx probe uses a shortened timeout so the (reliable)
# browser fallback kicks in quickly instead of burning the full timeout on
# retries against a network where Akamai drops plain clients.
_AUTO_PROBE_TIMEOUT_SEC = 10.0

# Market-cap filter values, confirmed against the live API's filters metadata
# (tableonly=false responses include a `filters` block listing these).
VALID_MARKETCAPS = ("mega", "large", "mid", "small", "micro", "nano")

# Sector values from the same filters metadata.
KNOWN_SECTORS = (
    "technology",
    "health_care",
    "finance",
    "consumer_discretionary",
    "consumer_staples",
    "industrials",
    "real_estate",
    "telecommunications",
)

# Akamai drops most connections from some networks — retry with backoff.
_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_SEC = 2.0

_PAGE_SIZE = 250
_PAGE_DELAY_SEC = 0.5

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)

_HEADERS = {
    "User-Agent": _BROWSER_UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}

_SUFFIX_MULTIPLIERS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_market_cap(value: object) -> Optional[float]:
    """Parse a market-cap value like ``"3.09T"``, ``"4,777,164,188,860"`` or ``1.5e12``.

    Args:
        value: Raw market-cap value from the API (string or number).

    Returns:
        Market cap in USD as a float, or None if unparseable.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().replace("$", "").replace(",", "").upper()
    if not text:
        return None

    match = re.match(r"^([\d.]+)\s*([KMBT]?)$", text)
    if not match:
        logger.warning("Unparseable market cap value: %r", value)
        return None

    number = float(match.group(1))
    suffix = match.group(2)
    return number * _SUFFIX_MULTIPLIERS.get(suffix, 1.0)


def parse_number(value: object) -> Optional[float]:
    """Parse a numeric API field that may contain commas or be empty.

    Args:
        value: Raw value from the API.

    Returns:
        Parsed float, or None if missing/unparseable.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "")
    if not text or text in {"N/A", "-", "--"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _build_params(sector: Optional[str], marketcap: Optional[str]) -> dict[str, str]:
    """Validate and build the API query parameters."""
    params: dict[str, str] = {}
    if sector:
        if sector.lower() not in KNOWN_SECTORS:
            logger.warning(
                "Sector %r is not in the known set %s — passing through",
                sector, KNOWN_SECTORS,
            )
        params["sector"] = sector
    if marketcap:
        if marketcap not in VALID_MARKETCAPS:
            logger.warning(
                "Market cap %r is not in the known set %s — passing through",
                marketcap, VALID_MARKETCAPS,
            )
        params["marketcap"] = marketcap
    return params


def parse_payload(payload: dict) -> tuple[list[dict], Optional[int]]:
    """Extract (rows, total_records) from an API payload.

    Handles both the confirmed ``tableonly=false`` shape (rows nested under
    ``data.table.rows``) and the alternate ``data.rows`` shape defensively.

    Args:
        payload: Decoded JSON payload from the API.

    Returns:
        Tuple of (rows, total_records or None).
    """
    data = payload.get("data") or {}
    table = data.get("table") or {}
    rows = table.get("rows") or data.get("rows") or []
    total_raw = table.get("totalrecords") or data.get("totalrecords") or data.get("totalrows")
    total = int(total_raw) if total_raw else None
    return rows, total


def _row_to_entry(row: dict, sector: str) -> Optional[UniverseEntry]:
    """Convert one API row to a UniverseEntry, or None if unusable.

    Confirmed live row shape (tableonly=false): ``symbol``, ``name``,
    ``lastsale``, ``netchange``, ``pctchange``, ``marketCap`` (comma-grouped
    full number), ``url``. Alternate key spellings are accepted defensively.
    """
    ticker = str(row.get("symbol") or row.get("Symbol") or "").strip().upper()
    if not ticker:
        logger.warning("Skipping row with missing symbol: %r", row)
        return None

    return UniverseEntry(
        ticker=ticker,
        name=str(row.get("name") or row.get("securityName") or "").strip(),
        sector=sector,
        exchange=str(row.get("exchange") or row.get("exchangeShortName") or ""),
        market_cap=parse_market_cap(row.get("marketCap") or row.get("market_cap")),
        volume=parse_number(row.get("volume") or row.get("volumeStr")),
        last_price=parse_number(row.get("lastsale") or row.get("lastSalePrice")),
    )


def _collect_entries(
    rows_iter,
    sector: str,
    min_volume: Optional[float],
) -> dict[str, UniverseEntry]:
    """Convert a stream of row batches into a deduplicated entry map.

    Args:
        rows_iter: Iterator of row-list batches.
        sector: Sector label to stamp on entries.
        min_volume: Optional client-side minimum volume filter (only applied
            when rows actually carry a volume field).

    Returns:
        Deduplicated mapping of ticker to entry, insertion-ordered.
    """
    entries: dict[str, UniverseEntry] = {}
    for rows in rows_iter:
        for row in rows:
            entry = _row_to_entry(row, sector)
            if entry is None:
                continue
            if min_volume is not None and entry.volume is not None and entry.volume < min_volume:
                continue
            entries.setdefault(entry.ticker, entry)
    return entries


def _iter_pages_httpx(params: dict, timeout: float):
    """Yield row batches from the API via httpx, with retry + backoff.

    Args:
        params: Base query parameters (sector/marketcap).
        timeout: HTTP timeout in seconds.

    Yields:
        Lists of row dicts, one list per page.

    Raises:
        httpx.HTTPError: On network or HTTP failures after all retries.
    """
    last_exc: Optional[Exception] = None
    offset = 0
    total: Optional[int] = None

    with httpx.Client(headers=_HEADERS, timeout=timeout) as client:
        while True:
            page_params = {
                **params,
                "tableonly": "false",
                "limit": str(_PAGE_SIZE),
                "offset": str(offset),
            }
            payload: dict = {}
            for attempt in range(1, _MAX_ATTEMPTS + 1):
                try:
                    response = client.get(SCREENING_API_URL, params=page_params)
                    response.raise_for_status()
                    payload = response.json()
                    break
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    if attempt < _MAX_ATTEMPTS:
                        wait = _RETRY_BACKOFF_SEC * attempt
                        logger.warning(
                            "Screener API (httpx) attempt %d/%d failed (%s) — retrying in %.1fs",
                            attempt, _MAX_ATTEMPTS, exc, wait,
                        )
                        time.sleep(wait)
            else:
                raise last_exc  # type: ignore[misc]

            rows, reported_total = parse_payload(payload)
            if total is None:
                total = reported_total
            if not rows:
                return
            yield rows

            offset += len(rows)
            if total is not None and offset >= total:
                return
            if total is None and len(rows) < _PAGE_SIZE:
                return
            time.sleep(_PAGE_DELAY_SEC)


def _iter_pages_browser(params: dict, timeout_ms: float):
    """Yield row batches from the API via headless Chromium (Playwright).

    Uses the new headless mode (``channel="chromium"``), which presents a
    real-browser fingerprint that passes Akamai's bot detection where plain
    HTTP clients are dropped. Navigates directly to the API URL and reads
    the JSON from the page body.

    Args:
        params: Base query parameters (sector/marketcap).
        timeout_ms: Per-navigation timeout in milliseconds.

    Yields:
        Lists of row dicts, one list per page.

    Raises:
        RuntimeError: If Playwright or the Chromium channel is unavailable.
        ValueError: If the page body is not valid JSON.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("playwright is required for the browser transport") from exc

    all_pages: list[list[dict]] = []

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True, channel="chromium")
        except Exception as exc:
            raise RuntimeError(
                "Chromium (channel='chromium') unavailable — run `playwright install chromium`"
            ) from exc

        try:
            page = browser.new_page(user_agent=_BROWSER_UA)
            offset = 0
            total: Optional[int] = None
            while True:
                query = {
                    **params,
                    "tableonly": "false",
                    "limit": str(_PAGE_SIZE),
                    "offset": str(offset),
                }
                url = f"{SCREENING_API_URL}?{urlencode(query)}"
                page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                try:
                    payload = json.loads(page.inner_text("body"))
                except (json.JSONDecodeError, ValueError) as exc:
                    snippet = page.inner_text("body")[:200]
                    raise ValueError(f"Screener API returned non-JSON body: {snippet!r}") from exc

                rows, reported_total = parse_payload(payload)
                if total is None:
                    total = reported_total
                if not rows:
                    return
                yield rows

                offset += len(rows)
                if total is not None and offset >= total:
                    return
                if total is None and len(rows) < _PAGE_SIZE:
                    return
                time.sleep(_PAGE_DELAY_SEC)
        finally:
            browser.close()


def _cache_key(sector: Optional[str], marketcap: Optional[str], min_volume: Optional[float]) -> str:
    """Build the cache key for a universe query."""
    return json.dumps(
        {"sector": sector, "marketcap": marketcap, "min_volume": min_volume},
        sort_keys=True,
    )


def _load_cached_universe(
    key: str, cache_path: Path
) -> Optional[list[UniverseEntry]]:
    """Return today's cached entries for a key, or None if stale/missing."""
    try:
        raw = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        return None
    record = (raw or {}).get(key)
    if not record:
        return None
    if record.get("fetched_date") != datetime.now(timezone.utc).strftime("%Y-%m-%d"):
        return None
    try:
        return [UniverseEntry(**e) for e in record.get("entries", [])]
    except (TypeError, ValueError):
        return None


def _save_cached_universe(key: str, entries: list[UniverseEntry], cache_path: Path) -> None:
    """Persist entries under a cache key (atomic write, same-day expiry)."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            raw = json.loads(cache_path.read_text())
        except (OSError, ValueError):
            raw = {}
        raw[key] = {
            "fetched_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "entries": [dataclasses.asdict(e) for e in entries],
        }
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(raw))
        os.replace(tmp, cache_path)
    except OSError as exc:
        logger.warning("Universe cache write failed (%s) — continuing without cache", exc)


# Nasdaq security types that are not common-equity stock: warrants, rights,
# when-issued placeholders, units, debt (notes/bonds/debentures), and
# preferred stock. Matched against the entry NAME (reliable — e.g. "Agility
# Robotics, Inc. Warrants"). "American Depositary Shares" (ADRs) are
# deliberately KEPT — they are common-equity and trade like stock.
_NON_EQUITY_NAME = re.compile(
    r"warrant|rights\b|when[- ]issued|\bunits?\b|\bnotes?\b|preferred"
    r"|debenture|\bbonds?\b|convertible",
    re.IGNORECASE,
)


def is_common_equity(entry: UniverseEntry) -> bool:
    """True when the entry's name looks like common-equity stock.

    Args:
        entry: Universe entry (``name`` may be empty — empty names pass).

    Returns:
        False for warrants, rights, units, when-issued tickers, notes,
        bonds, and preferred stock; True otherwise.
    """
    return not _NON_EQUITY_NAME.search(entry.name or "")


def filter_common_equity(entries: list[UniverseEntry]) -> list[UniverseEntry]:
    """Drop non-common-equity entries (warrants, notes, preferred, ...).

    Args:
        entries: Raw universe entries.

    Returns:
        Entries whose names look like common-equity stock.
    """
    kept = [e for e in entries if is_common_equity(e)]
    dropped = len(entries) - len(kept)
    if dropped:
        logger.info("Dropped %d non-common-equity entries (warrants/notes/preferred)", dropped)
    return kept


def fetch_universe(
    sector: Optional[str] = None,
    marketcap: Optional[str] = None,
    min_volume: Optional[float] = None,
    timeout: float = 30.0,
    use_browser: Optional[bool] = None,
    use_cache: bool = True,
    cache_path: Optional[str] = None,
) -> list[UniverseEntry]:
    """Pull the universe of tickers from the Nasdaq screener API.

    Results are cached per query for the current UTC day (``use_cache``)
    so repeated screens within a day skip the slow, bot-gated endpoint
    entirely. Pass ``use_cache=False`` to force a live pull.

    Args:
        sector: Sector filter passed to the API (see KNOWN_SECTORS).
        marketcap: Market-cap bucket (see VALID_MARKETCAPS).
        min_volume: Client-side minimum volume filter (no-op unless rows
            carry volume; the screener's volume gate is authoritative).
        timeout: Per-request timeout in seconds.
        use_browser: None = auto (httpx first, Playwright fallback on
            failure); True = browser only; False = httpx only.
        use_cache: Serve from / store in the same-day universe cache.
        cache_path: Override the cache file location (default
            ``data/universe_cache.json``).

    Returns:
        Deduplicated list of UniverseEntry, in API order.

    Raises:
        ValueError: If the API returns no rows for the given filters.
        httpx.HTTPError / RuntimeError: On transport failure (httpx or
            browser paths respectively).
    """
    params = _build_params(sector, marketcap)
    path = Path(cache_path) if cache_path else _DEFAULT_CACHE_PATH
    key = _cache_key(sector, marketcap, min_volume)

    if use_cache:
        cached = _load_cached_universe(key, path)
        if cached:
            logger.info(
                "Universe cache HIT: %d entries (params=%s, same-day)", len(cached), params
            )
            return cached

    if use_browser is True:
        entries = _collect_entries(_iter_pages_browser(params, timeout * 1000), sector or "", min_volume)
    elif use_browser is False:
        entries = _collect_entries(_iter_pages_httpx(params, timeout), sector or "", min_volume)
    else:
        # Auto: fast probe first (short timeout — Akamai drops plain clients
        # on many networks and the full retry ladder is wasted time), then
        # browser fallback.
        try:
            entries = _collect_entries(
                _iter_pages_httpx(params, min(timeout, _AUTO_PROBE_TIMEOUT_SEC)),
                sector or "",
                min_volume,
            )
        except (httpx.HTTPError, RuntimeError) as exc:
            logger.warning(
                "httpx transport failed (%s) — falling back to headless browser", exc
            )
            entries = _collect_entries(
                _iter_pages_browser(params, max(timeout, 30.0) * 1000), sector or "", min_volume
            )

    if not entries:
        raise ValueError(
            f"Nasdaq screener API returned no rows for params={params!r} — "
            "check sector/marketcap values against the live endpoint"
        )

    logger.info("Universe fetch: %d entries (params=%s)", len(entries), params)
    entry_list = list(entries.values())
    if use_cache:
        _save_cached_universe(key, entry_list, path)
    return entry_list