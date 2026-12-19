"""Core async scraper for capitoltrades.com with rate limiting."""

from __future__ import annotations

import asyncio
import random
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from .models import (
    Issuer,
    PaginatedResult,
    Politician,
    Trade,
    TradeDates,
    TradeStats,
)

_BASE_URL = "https://www.capitoltrades.com"
_PAGE_SIZE = 96
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


class CapitolTradesScraper:
    """Async scraper for capitoltrades.com with built-in rate limiting.

    Uses a semaphore to cap concurrent requests and adds random delays
    between page fetches to avoid being blocked.

    Args:
        max_concurrent: Maximum parallel HTTP requests (default 2).
        min_delay_sec: Minimum seconds between page fetches (default 1.0).
        max_delay_sec: Maximum seconds between page fetches (default 2.0).
        max_retries: Number of retry attempts per request (default 3).
        retry_base_delay: Base delay for exponential backoff (default 1.0).
    """

    def __init__(
        self,
        max_concurrent: int = 2,
        min_delay_sec: float = 1.0,
        max_delay_sec: float = 2.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._min_delay = min_delay_sec
        self._max_delay = max_delay_sec
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

        # Cached results
        self._trades_cache: list[Trade] | None = None
        self._stats_cache: TradeStats | None = None
        self._page_data_cache: PaginatedResult | None = None

    async def fetch_page(self, page_num: int, url: str = "") -> httpx.Response:
        """Fetch a single page from capitoltrades.com with retry + backoff.

        Args:
            page_num: Page number (1-indexed).
            url: Optional custom URL. If empty, uses default /trades endpoint.

        Returns:
            httpx.Response on success.

        Raises:
            httpx.HTTPStatusError: If the response status is not 2xx after retries.
        """
        if not url:
            url = f"{_BASE_URL}/trades?page={page_num}&pageSize={_PAGE_SIZE}"

        for attempt in range(1, self._max_retries + 1):
            async with self._semaphore:
                try:
                    async with httpx.AsyncClient(
                        timeout=15.0,
                        http2=False,
                    ) as client:
                        resp = await client.get(
                            url,
                            headers={
                                "User-Agent": _USER_AGENT,
                                "Accept": (
                                    "text/html,application/xhtml+xml,"
                                    "application/xml;q=0.9,*/*;q=0.8"
                                ),
                                "Accept-Language": "en-US,en;q=0.5",
                            },
                        )
                        resp.raise_for_status()
                        return resp
                except httpx.HTTPStatusError:
                    if attempt == self._max_retries:
                        raise
                    backoff = self._retry_base_delay * (2 ** (attempt - 1))
                    jitter = random.uniform(0, backoff * 0.5)
                    await asyncio.sleep(backoff + jitter)
                except httpx.RequestError:
                    if attempt == self._max_retries:
                        raise
                    backoff = self._retry_base_delay * (2 ** (attempt - 1))
                    jitter = random.uniform(0, backoff * 0.5)
                    await asyncio.sleep(backoff + jitter)

        raise httpx.HTTPStatusError("", request=httpx.Request("GET", url), response=httpx.Response(500))

    async def _delay(self) -> None:
        """Random delay between requests."""
        delay = random.uniform(self._min_delay, self._max_delay)
        await asyncio.sleep(delay)

    def parse_page(self, html: str) -> list[Trade]:
        """Parse trade rows from an HTML page.

        Args:
            html: Raw HTML content from a trades page.

        Returns:
            List of parsed Trade objects (excludes header row).
        """
        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table")
        if not table:
            return []
        rows = table.find_all("tr")
        # Skip header row (index 0)
        return [_parse_trade(row) for row in rows[1:] if _is_valid_trade_row(row)]

    async def scrape_page(self, page_num: int, url: str = "") -> list[Trade]:
        """Fetch and parse a single page of trades.

        Args:
            page_num: Page number to fetch.
            url: Optional custom URL (e.g. with filters).

        Returns:
            List of Trade objects for that page.
        """
        resp = await self.fetch_page(page_num, url)
        await self._delay()
        return self.parse_page(resp.text)

    async def scrape_all(
        self,
        url: str = "",
        limit: int = 50,
        *,
        sequential: bool = True,
    ) -> list[Trade]:
        """Scrape trades, fetching pages up to the given limit.

        Uses sequential fetching by default to minimize concurrent requests.
        Set `sequential=False` to fetch all pages in parallel (capped by
        max_concurrent semaphore) — faster but more aggressive.

        Args:
            url: Base URL (without page parameter). Filters can be included.
            limit: Maximum number of trades to return.
            sequential: If True, fetch pages one at a time with delays.
                        If False, fetch all pages concurrently (with semaphore).

        Returns:
            List of Trade objects up to `limit`.
        """
        trades: list[Trade] = []
        page_num = 1
        page_size = _PAGE_SIZE

        if sequential:
            # Fetch pages one at a time with delays
            while len(trades) < limit:
                page_trades = await self.scrape_page(page_num, url)
                if not page_trades:
                    break
                for t in page_trades:
                    if len(trades) >= limit:
                        break
                    trades.append(t)
                page_num += 1
        else:
            # Determine total pages or scrape until limit reached
            # First, get total pages from page 1
            total_pages = await self._get_total_pages(url)

            # Calculate how many pages we need
            pages_needed = min(total_pages, (limit // page_size) + 2)
            tasks = [self.scrape_page(p, url) for p in range(1, pages_needed + 1)]
            results = await asyncio.gather(*tasks)

            for page_trades in results:
                for t in page_trades:
                    if len(trades) >= limit:
                        break
                    trades.append(t)

        return trades[:limit]

    async def get_stats(self, url: str = "") -> TradeStats:
        """Fetch and parse site-wide trade statistics.

        Args:
            url: Stats page URL (defaults to /trades page 1).

        Returns:
            TradeStats with aggregate numbers.
        """
        resp = await self.fetch_page(1, url)
        return _parse_trade_stats(resp.text)

    async def get_total_pages(self, url: str = "") -> int:
        """Get the total number of pages on the trades page.

        Args:
            url: Trades page URL (defaults to /trades).

        Returns:
            Total page count.
        """
        resp = await self.fetch_page(1, url)
        pd = _parse_page_data(resp.text)
        return pd.total_pages

    async def _get_total_pages(self, url: str = "") -> int:
        """Internal: get total pages (used by non-sequential scraping)."""
        if url:
            return await self.get_total_pages(url)
        # For default URL, use the page data endpoint
        resp = await self.fetch_page(1, url)
        pd = _parse_page_data(resp.text)
        return pd.total_pages


def _is_valid_trade_row(row) -> bool:
    """Check if a table row is a real trade row (not empty or header)."""
    cells = row.find_all("td")
    if len(cells) < 6:
        return False
    first_cell_text = cells[0].get_text(strip=True)
    return bool(first_cell_text and len(first_cell_text) > 3)


def _parse_trade(row) -> Trade:
    """Parse a single trade row from HTML.

    Cells layout (position-based):
        0: Politician name (link) + party + chamber + state
        1: Issuer name (link) + ticker
        2: Disclosure date/time
        3: Trade date
        4: Reporting gap (days)
        5: Owner (e.g., "Spouse")
        6: Transaction type (buy/sell)
        7: Size range
        8: Price
        9: Detail link

    Args:
        row: BeautifulSoup <tr> element.

    Returns:
        Trade dataclass instance.
    """
    cells = row.find_all("td")

    # Cell 0: Politician
    politician = _parse_politician_cell(cells[0])

    # Cell 1: Issuer
    issuer = _parse_issuer_cell(cells[1])

    # Cell 2: Disclosure date
    disclosure_date = _extract_date(cells[2])

    # Cell 3: Trade date
    trade_date = _extract_date(cells[3])

    # Cell 4: Reporting gap
    reporting_gap = _extract_reporting_gap(cells[4])

    # Cell 5: Owner
    owner = cells[5].get_text(strip=True) if len(cells) > 5 else ""

    # Cell 6: Transaction type
    tx_type = cells[6].get_text(strip=True).lower() if len(cells) > 6 else ""

    # Cell 7: Size range
    trade_size = cells[7].get_text(strip=True) if len(cells) > 7 else ""

    # Cell 8: Price
    price = None
    if len(cells) > 8:
        price_text = cells[8].get_text(strip=True)
        if price_text and price_text != "N/A":
            try:
                price = float(price_text.replace("$", "").replace(",", ""))
            except (ValueError, TypeError):
                price = None

    dates = TradeDates(
        disclosure_date=disclosure_date,
        trade_date=trade_date,
        reporting_gap_days=reporting_gap,
    )

    return Trade(
        politician=politician,
        issuer=issuer,
        dates=dates,
        owner=owner,
        action=tx_type,
        size_range=trade_size,
        price=price,
    )


def _parse_politician_cell(cell) -> Politician:
    """Extract politician info from a single cell.

    Cell contains: name (link), party, chamber, state as plain text
    e.g. "PeteSessionsRepublicanHouseTX" where the link text is the name.

    Args:
        cell: BeautifulSoup <td> element.

    Returns:
        Politician instance.
    """
    name_el = cell.find("a")
    name = name_el.get_text(strip=True) if name_el else ""

    full_text = cell.get_text(strip=True)
    # Remove the name from the full text to get party/chamber/state
    remaining = full_text.replace(name, "", 1).strip()

    # Party, chamber, and state are concatenated without separators
    # Common patterns: "RepublicanHouseTX", "DemocratSenateCA", etc.
    party = ""
    chamber = ""
    state = ""

    for p in ["Republican", "Democrat", "Other"]:
        if p in remaining:
            party = p
            remaining = remaining.replace(p, "", 1)
            break

    for c in ["House", "Senate"]:
        if c in remaining:
            chamber = c
            remaining = remaining.replace(c, "", 1)
            break

    # Remaining is typically the state abbreviation (2 chars)
    state = remaining.strip()[:2] if remaining.strip() else ""

    return Politician(name=name, party=party, chamber=chamber, state=state)


def _parse_issuer_cell(cell) -> Issuer:
    """Extract issuer info from a single cell.

    Cell contains: name (link) + ticker as plain text
    e.g. "Apple IncAAPL:US" or "ALPHAKEYS BLACKSTONE LIFE SCIENCES VI LPN/A"

    Args:
        cell: BeautifulSoup <td> element.

    Returns:
        Issuer instance.
    """
    name_el = cell.find("a")
    name = name_el.get_text(strip=True) if name_el else "Unknown"

    full_text = cell.get_text(strip=True)
    # Remove the name to get the ticker
    remaining = full_text.replace(name, "", 1).strip()

    # Ticker is typically in format "XXX:US" or "N/A"
    ticker = remaining if remaining else "N/A"

    return Issuer(name=name, ticker=ticker)


def _extract_date(cell) -> str:
    """Extract date from a cell.

    Args:
        cell: BeautifulSoup <td> element.

    Returns:
        Date string.
    """
    import re

    cell_text = cell.get_text(strip=True)
    # Match patterns like "22 Sept2026", "Yesterday", "31 Aug2026"
    # Try to find a date pattern
    match = re.search(r"(\d{1,2}\s+\w+\s+20\d{2})", cell_text)
    if match:
        return match.group(1)
    # Try "Yesterday" or relative dates
    if "yesterday" in cell_text.lower():
        return "Yesterday"
    return cell_text


def _extract_reporting_gap(cell) -> int:
    """Extract reporting gap days from a cell.

    Args:
        cell: BeautifulSoup <td> element.

    Returns:
        Number of days.
    """
    import re

    cell_text = cell.get_text(strip=True)
    match = re.search(r"(\d+)", cell_text)
    if match:
        return int(match.group(1))
    return 0


def _parse_dates(row, cells) -> TradeDates:
    """Extract date info from a trade row.

    Args:
        row: BeautifulSoup <tr> element.
        cells: List of <td> elements from the row.

    Returns:
        TradeDates instance.
    """
    disclosure_date = _extract_date(cells[2]) if len(cells) > 2 else ""
    trade_date = _extract_date(cells[3]) if len(cells) > 3 else ""
    reporting_gap = _extract_reporting_gap(cells[4]) if len(cells) > 4 else 0

    return TradeDates(
        disclosure_date=disclosure_date,
        trade_date=trade_date,
        reporting_gap_days=reporting_gap,
    )
    gap_el = row.find(class_=lambda c: c and "reporting-gap-tier" in c)
    if gap_el:
        gap_text = gap_el.get_text(strip=True)
        try:
            reporting_gap = int(gap_text.split()[0]) if gap_text else 0
        except (ValueError, IndexError):
            reporting_gap = 0

    return TradeDates(
        disclosure_date=disclosure_date,
        trade_date=trade_date,
        reporting_gap_days=reporting_gap,
    )


def _parse_page_data(html: str) -> PaginatedResult:
    """Parse pagination metadata from the trades page.

    Args:
        html: Raw HTML content.

    Returns:
        PaginatedResult with current_page and total_pages.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Look for pagination element - typically in a hidden or visible pagination div
    # Try multiple selectors since the site may change
    pagination_elem = (
        soup.find("p", class_="hidden leading-7 sm:block")
        or soup.find(class_=lambda c: c and "pagination" in c.lower() if c else False)
        or soup.find(class_=lambda c: c and "page-size" in c.lower() if c else False)
    )

    if pagination_elem:
        bold_tags = pagination_elem.find_all("b")
        if len(bold_tags) >= 2:
            current = int(bold_tags[0].get_text(strip=True))
            total = int(bold_tags[1].get_text(strip=True))
            return PaginatedResult(current_page=current, total_pages=total)

    # Fallback: try to extract from page info text
    info_elem = soup.find("p")
    if info_elem:
        text = info_elem.get_text()
        import re
        match = re.search(r"(\d+)\s+of\s+(\d+)", text)
        if match:
            return PaginatedResult(
                current_page=int(match.group(1)),
                total_pages=int(match.group(2)),
            )

    return PaginatedResult(current_page=1, total_pages=1)


def _parse_trade_stats(html: str) -> TradeStats:
    """Parse aggregate trade statistics from the page.

    Args:
        html: Raw HTML content.

    Returns:
        TradeStats instance.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Stats are typically displayed in styled divs
    stat_elems = soup.find_all(
        "div",
        class_=lambda c: c and "font-medium" in c and "leading-6" in c if c else False,
    )

    if len(stat_elems) >= 5:
        def _clean_int(text):
            try:
                return int(text.replace(",", ""))
            except (ValueError, AttributeError):
                return 0

        return TradeStats(
            total_trades=_clean_int(stat_elems[0].get_text(strip=True)),
            total_filings=_clean_int(stat_elems[1].get_text(strip=True)),
            total_volume=stat_elems[2].get_text(strip=True),
            total_politicians=_clean_int(stat_elems[3].get_text(strip=True)),
            total_issuers=_clean_int(stat_elems[4].get_text(strip=True)),
        )

    return TradeStats(
        total_trades=0,
        total_filings=0,
        total_volume="N/A",
        total_politicians=0,
        total_issuers=0,
    )
