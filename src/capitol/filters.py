"""ID resolution and URL building for capitol trades filtering.

Resolves human-readable names to Capitol Trades query IDs by scraping
the /issuers and /politicians search pages. Results are cached in
memory with a TTL to minimize redundant requests.

Also supports querying from local SQLite DB when the live API is unavailable.
"""

from __future__ import annotations

import asyncio
import httpx
import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from .models import PaginatedResult
from .scraper import CapitolTradesScraper

_BASE_URL = "https://www.capitoltrades.com"
_ID_CACHE_TTL = 30 * 60  # 30 minutes


class _IdCache:
    """Thread-safe in-memory cache for ID lookups with TTL."""

    def __init__(self, ttl: int = _ID_CACHE_TTL) -> None:
        self._cache: dict[str, tuple[str, float]] = {}
        self._ttl = ttl
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Optional[str]:
        async with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            value, timestamp = entry
            if time.time() - timestamp > self._ttl:
                del self._cache[key]
                return None
            return value

    async def set(self, key: str, value: str) -> None:
        async with self._lock:
            self._cache[key] = (value, time.time())


# Global ID cache shared across all scraper instances
_id_cache = _IdCache()


async def resolve_issuer_id(scraper: CapitolTradesScraper, issuer: str) -> str:
    """Resolve an issuer name or ticker to a Capitol Trades slug ID.

    Searches the /issuers page for the given issuer and extracts the
    ID from the matching link URL (e.g., "apple-inc" from
    /issuers/apple-inc).

    Args:
        scraper: CapitolTradesScraper instance.
        issuer: Issuer name or ticker (e.g., "AAPL", "Microsoft").

    Returns:
        Slug ID string (e.g., "apple-inc").

    Raises:
        ValueError: If no matching issuer is found.
    """
    cache_key = f"issuer:{issuer.lower()}"
    cached = await _id_cache.get(cache_key)
    if cached:
        return cached

    search_url = f"{_BASE_URL}/issuers?search={issuer}"

    # We need to fetch the search results page and find a link to /issuers/{id}
    # Use fetch_page but we need a custom approach since it's not a trades page
    for attempt in range(1, 4):
        try:
            async with scraper._semaphore:
                import httpx
                async with httpx.AsyncClient(timeout=15.0, http2=False) as client:
                    resp = await client.get(
                        search_url,
                        headers={
                            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                            "Accept-Language": "en-US,en;q=0.9",
                        },
                    )
                    if resp.status_code == 429:
                        raise httpx.HTTPStatusError("Rate limited", request=resp.request, response=resp)
                    resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < 3:
                wait = 5.0 * attempt
                await asyncio.sleep(wait)
                continue
            if attempt == 3:
                raise
            await asyncio.sleep(3.0 * attempt)
            continue

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(resp.text, "html.parser")

        # Find links to /issuers/{id}
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/issuers/" in href:
                # Extract the ID from the URL
                parts = href.split("/issuers/")
                if len(parts) >= 2:
                    issuer_id = parts[1].split("?")[0].split("#")[0].strip()
                    if issuer_id:
                        await _id_cache.set(cache_key, issuer_id)
                        return issuer_id

        # If page 1 didn't work, try a few more pages
        if attempt < 3:
            await asyncio.sleep(3.0)
            continue

    raise ValueError(f"Could not resolve issuer ID for '{issuer}'")


def _get_db_path() -> Path:
    """Get the path to the local SQLite database."""
    return Path(__file__).parent.parent.parent / "data" / "capitol_trades.db"


def resolve_issuer_from_db(issuer: str) -> list[dict] | None:
    """Resolve an issuer by ticker or name from the local SQLite DB.

    Args:
        issuer: Ticker (e.g., "INTC") or issuer name (e.g., "Intel").

    Returns:
        List of trade dicts matching the issuer, or None if not found.
    """
    db_path = _get_db_path()
    if not db_path.exists():
        return None

    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        # Search by ticker (strip :US suffix if present)
        clean_issuer = issuer.upper().replace(":US", "").replace(":EUR", "").replace(":GB", "")
        rows = conn.execute(
            """SELECT * FROM trades
               WHERE issuer_ticker LIKE ? OR issuer_name LIKE ?
               ORDER BY trade_date DESC""",
            (f"%{clean_issuer}%", f"%{issuer}%",),
        ).fetchall()
        conn.close()

        if not rows:
            return None

        trades = []
        for row in rows:
            trades.append({
                "politician": {
                    "name": row["politician_name"],
                    "party": row["politician_party"],
                    "chamber": row["politician_chamber"],
                    "state": row["politician_state"],
                },
                "issuer": {
                    "name": row["issuer_name"],
                    "ticker": row["issuer_ticker"],
                },
                "dates": {
                    "disclosure_date": row["disclosure_date"],
                    "trade_date": row["trade_date"],
                    "reporting_gap_days": row["reporting_gap_days"] or 0,
                },
                "owner": row["owner"],
                "action": row["action"],
                "size_range": row["size_range"],
                "price": row["price"],
            })
        return trades
    except Exception:
        return None


async def resolve_politician_id(scraper: CapitolTradesScraper, politician: str) -> str:
    """Resolve a politician name to a Capitol Trades ID.

    Searches the /politicians page for the given politician and extracts
    the ID from the matching link URL (e.g., "C001129" from
    /politicians/C001129).

    Args:
        scraper: CapitolTradesScraper instance.
        politician: Politician name (e.g., "Nancy Pelosi", "Michael").

    Returns:
        ID string (e.g., "C001129").

    Raises:
        ValueError: If no matching politician is found.
    """
    cache_key = f"politician:{politician.lower()}"
    cached = await _id_cache.get(cache_key)
    if cached:
        return cached

    search_url = f"{_BASE_URL}/politicians?search={politician}"

    for attempt in range(1, 4):
        try:
            async with scraper._semaphore:
                import httpx
                async with httpx.AsyncClient(timeout=15.0, http2=False) as client:
                    resp = await client.get(
                        search_url,
                        headers={
                            "User-Agent": scraper.__class__.__module__,
                        },
                    )
                    resp.raise_for_status()
        except httpx.RequestError:
            if attempt == 3:
                raise
            await asyncio.sleep(1.0 * attempt)
            continue

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(resp.text, "html.parser")

        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "/politicians/" in href:
                parts = href.split("/politicians/")
                if len(parts) >= 2:
                    pol_id = parts[1].split("?")[0].split("#")[0].strip()
                    if pol_id:
                        await _id_cache.set(cache_key, pol_id)
                        return pol_id

        if attempt < 3:
            await asyncio.sleep(1.5)
            continue

    raise ValueError(f"Could not resolve politician ID for '{politician}'")


def build_trades_url(
    *,
    symbol: Optional[str] = None,
    politician: Optional[str] = None,
    party: Optional[str] = None,
    types: Optional[list[str]] = None,
    days: int = 90,
) -> str:
    """Build a filtered trades URL.

    Args:
        symbol: Issuer name or ticker (will be resolved to ID).
        politician: Politician name (will be resolved to ID).
        party: "democrat" or "republican" (lowercase).
        types: List of transaction types like ["BUY", "SELL"].
        days: Number of days to look back (30, 90, 180, or 365).

    Returns:
        Full URL string with query parameters.

    Note:
        symbol and politician are resolved to IDs at URL build time.
        Call resolve_issuer_id / resolve_politician_id first for best
        results, or pass already-resolved IDs.
    """
    params: list[str] = []

    if symbol:
        params.append(f"issuer={symbol}")

    if politician:
        params.append(f"politician={politician}")

    if party:
        params.append(f"party={party.lower()}")

    if types and len(types) > 0 and len(types) < 4:
        type_str = ",".join(t.lower() for t in types)
        params.append(f"txType={type_str}")

    params.append(f"txDate={days}d")

    base = f"{_BASE_URL}/trades"
    if params:
        return f"{base}?{'&'.join(params)}"
    return base


def _parse_trade_date(date_str: str) -> Optional[str]:
    """Try to parse a trade date string.

    Handles formats like "22 Sept 2026", "2026-09-22", "Yesterday", etc.

    Args:
        date_str: Date string from the trade data.

    Returns:
        ISO date string or None if unparseable.
    """
    import re

    if not date_str or date_str in ("", "N/A"):
        return None

    # Already ISO format
    if re.match(r"\d{4}-\d{2}-\d{2}", date_str):
        return date_str[:10]

    # "22 Sept 2026" or "22 Sept2026"
    match = re.search(r"(\d{1,2})\s+(\w+)(\s*)(20\d{2})", date_str)
    if match:
        day, month_str, _, year = match.groups()
        months = {
            "jan": "01", "january": "01", "feb": "02", "february": "02",
            "mar": "03", "march": "03", "apr": "04", "april": "04",
            "may": "05", "jun": "06", "june": "06", "jul": "07", "july": "07",
            "aug": "08", "august": "08", "sep": "09", "sept": "09", "september": "09",
            "oct": "10", "october": "10", "nov": "11", "november": "11",
            "dec": "12", "december": "12",
        }
        month = months.get(month_str.lower(), "01")
        return f"{year}-{month}-{int(day):02d}"

    # "Yesterday"
    if "yesterday" in date_str.lower():
        from datetime import datetime, timedelta
        yesterday = datetime.now() - timedelta(days=1)
        return yesterday.strftime("%Y-%m-%d")

    return None


def _filter_by_days(trades: list[dict], days: int) -> list[dict]:
    """Filter trades by date lookback period.

    Args:
        trades: List of trade dicts.
        days: Number of days to look back.

    Returns:
        Filtered list of trades.
    """
    from datetime import datetime, timedelta

    cutoff = datetime.now() - timedelta(days=days)

    filtered = []
    for trade in trades:
        trade_date_str = trade.get("dates", {}).get("trade_date", "")
        parsed = _parse_trade_date(trade_date_str)
        if parsed:
            trade_date = datetime.strptime(parsed, "%Y-%m-%d")
            if trade_date >= cutoff:
                filtered.append(trade)
        elif trade_date_str and "yesterday" in trade_date_str.lower():
            # Include yesterday
            filtered.append(trade)
        elif not trade_date_str:
            # No date info — include it (can't filter)
            filtered.append(trade)

    return filtered


async def get_all_trades_with_filters(
    scraper: CapitolTradesScraper,
    *,
    symbol: Optional[str] = None,
    politician: Optional[str] = None,
    party: Optional[str] = None,
    types: Optional[list[str]] = None,
    days: int = 90,
    limit: int = 50,
) -> list[dict]:
    """High-level function to fetch filtered trades with ID resolution.

    Resolves symbol/politician names to IDs, builds the filtered URL,
    then scrapes trades up to the given limit.

    Falls back to local SQLite DB when the live API is unavailable.

    Args:
        scraper: CapitolTradesScraper instance.
        symbol: Issuer name or ticker.
        politician: Politician name.
        party: "democrat" or "republican".
        types: Transaction types to filter.
        days: Lookback period in days.
        limit: Maximum trades to return.

    Returns:
        Dict with filters applied and list of trade dicts.
    """
    # Try local DB first if querying by symbol
    if symbol:
        db_trades = resolve_issuer_from_db(symbol)
        if db_trades:
            # Apply days filter by checking trade_date
            filtered = _filter_by_days(db_trades, days)
            return {
                "filters": {
                    "symbol": symbol,
                    "politician": politician,
                    "party": party,
                    "types": types,
                    "days": days,
                },
                "total_trades": len(filtered),
                "trades": filtered[:limit],
                "source": "local_db",
            }

    resolved_symbol = symbol
    resolved_politician = politician

    if symbol:
        try:
            resolved_symbol = await resolve_issuer_id(scraper, symbol)
        except (ValueError, httpx.HTTPStatusError, httpx.RequestError):
            # Fall back to DB when API is unavailable
            db_trades = resolve_issuer_from_db(symbol)
            if db_trades:
                filtered = _filter_by_days(db_trades, days)
                return {
                    "filters": {
                        "symbol": symbol,
                        "politician": politician,
                        "party": party,
                        "types": types,
                        "days": days,
                    },
                    "total_trades": len(filtered),
                    "trades": filtered[:limit],
                    "source": "local_db",
                }
            raise

    if politician:
        resolved_politician = await resolve_politician_id(scraper, politician)

    url = build_trades_url(
        symbol=resolved_symbol,
        politician=resolved_politician,
        party=party,
        types=types,
        days=days,
    )

    trades = await scraper.scrape_all(url, limit=limit, sequential=True)

    return {
        "filters": {
            "symbol": symbol,
            "politician": politician,
            "party": party,
            "types": types,
            "days": days,
        },
        "total_trades": len(trades),
        "trades": [t.model_dump() for t in trades],
    }
