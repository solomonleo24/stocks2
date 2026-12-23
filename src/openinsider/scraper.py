"""HTTP scraping of openinsider.com insider purchase tables.

OpenInsider serves static HTML: results live in ``<table class="tinytable">``.
Purchases per ticker: ``GET /search?q={TICKER}&xp=1&cnt={N}`` (``xp=1``
filters to purchase transactions only). Market-wide recent purchases:
``GET /insider-purchases``.

This module is fetch-and-parse only; no storage.
"""

from __future__ import annotations

import logging
import time

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

BASE_URL = "http://openinsider.com"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
REQUEST_DELAY_S = 1.0
"""Minimum seconds between successive HTTP requests (politeness)."""

_last_request_ts: float = 0.0


def _get(url: str, params: dict | None = None) -> str:
    """Fetch a URL with politeness delay and a browser-like User-Agent.

    Args:
        url: URL to fetch.
        params: Optional query parameters.

    Returns:
        Response body as text.

    Raises:
        httpx.HTTPError: On network or HTTP status errors.
    """
    global _last_request_ts
    wait = REQUEST_DELAY_S - (time.monotonic() - _last_request_ts)
    if wait > 0:
        time.sleep(wait)
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        response = client.get(url, params=params, headers=headers)
        _last_request_ts = time.monotonic()
        response.raise_for_status()
        return response.text


def parse_table(html: str) -> list[dict[str, str]]:
    """Parse the OpenInsider results table into keyed cell dicts.

    Finds ``table.tinytable``, reads the header row to map column names
    (normalized: whitespace collapsed, non-breaking spaces stripped), then
    maps each subsequent row onto those keys.

    Args:
        html: Raw page HTML.

    Returns:
        List of dicts keyed by normalized header text. Empty list when the
        page has no results table.
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="tinytable")
    if table is None:
        return []
    rows = table.find_all("tr")
    if not rows:
        return []

    def norm(text: str) -> str:
        return " ".join(text.replace("\xa0", " ").split())

    header = [norm(cell.get_text()) for cell in rows[0].find_all(["td", "th"])]
    result: list[dict[str, str]] = []
    for row in rows[1:]:
        cells = [cell.get_text() for cell in row.find_all(["td", "th"])]
        if len(cells) < len(header):
            continue
        result.append(dict(zip(header, cells)))
    return result


def fetch_trades(ticker: str, max_rows: int = 250) -> list[dict[str, str]]:
    """Fetch purchase transactions for a ticker from openinsider.com.

    Args:
        ticker: Stock ticker symbol (e.g. ``"FBNC"``).
        max_rows: Max results requested from the site (default 250).

    Returns:
        Raw keyed-cell dicts (see :func:`parse_table`). Empty when the site
        returns no results table for this ticker.
    """
    url = f"{BASE_URL}/search"
    html = _get(url, params={"q": ticker.upper(), "xp": 1, "cnt": max_rows})
    rows = parse_table(html)
    logger.debug("openinsider: %s -> %d rows", ticker, len(rows))
    return rows


def fetch_latest_purchases(max_rows: int = 100) -> list[dict[str, str]]:
    """Fetch the most recent insider purchases across the whole market.

    Args:
        max_rows: Ignored by the site (page is fixed size); kept for API
            symmetry.

    Returns:
        Raw keyed-cell dicts (see :func:`parse_table`).
    """
    html = _get(f"{BASE_URL}/insider-purchases")
    return parse_table(html)[:max_rows]