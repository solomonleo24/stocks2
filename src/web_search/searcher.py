"""DuckDuckGo web search with mode-specific query construction."""

from __future__ import annotations

import logging
from typing import Optional

from ddgs import DDGS

from .models import SearchHit, SearchMode, SearchResponse

logger = logging.getLogger(__name__)

# Known investor relations / corporate communication domains
_INVESTOR_DOMAINS = {
    "investor.apple.com",
    "ir.microsoft.com",
    "ir.google.com",
    "investor.nvidia.com",
    "ir.meta.com",
    "investor.tesla.com",
    "investors.amazon.com",
    "ir.americanexpress.com",
    "investors.jpmorganchase.com",
    "ir.jnj.com",
    "investor.intc.com",
    "ir.oracle.com",
    "investors.berkshirehathaway.com",
    "ir.visa.com",
    "ir.mastercard.com",
    "ir.vz.com",
    "ir.tmobile.com",
    "ir.cisco.com",
    "investor.ibm.com",
    "ir.incyte.com",
    "investors.pfizer.com",
}


def _is_investor_comms_url(url: str) -> bool:
    """Check if a URL looks like an investor communication page."""
    lower = url.lower()
    for domain in _INVESTOR_DOMAINS:
        if domain in lower:
            return True
    patterns = ["/investor/", "/ir/", "/financials/", "/earnings/", "/presentations/"]
    return any(p in lower for p in patterns)


def _classify_hit(hit: dict) -> SearchHit:
    """Convert a DuckDuckGo result dict into a SearchHit.

    Web results have keys: title, href, body
    """
    url = hit.get("href", "")
    category = "article"

    if url.endswith((".pdf", ".pptx")) or url.endswith("?download=1"):
        category = "pdf"
    elif _is_investor_comms_url(url):
        if ".pptx" in url.lower() or "presentation" in hit.get("title", "").lower():
            category = "presentation"
        else:
            category = "pdf"

    return SearchHit(
        title=hit.get("title", ""),
        url=url,
        body=hit.get("body", ""),
        source=hit.get("source", ""),
        published_date=hit.get("published") or hit.get("date"),
        category=category,
    )


def search(
    query: str,
    mode: SearchMode = SearchMode.HEADLINES,
    max_results: int = 10,
) -> SearchResponse:
    """Execute a DuckDuckGo search with mode-specific query construction.

    Args:
        query: The search query (can be a ticker like "AAPL" or a freeform query).
        mode: Search mode controlling query construction and engine selection.
        max_results: Maximum number of results to return.

    Returns:
        SearchResponse with hits sorted by relevance.
    """
    hits: list[SearchHit] = []

    try:
        if mode == SearchMode.HEADLINES:
            hits = _search_news(query, max_results)
        elif mode == SearchMode.ANALYSIS:
            hits = _search_web(query, mode, max_results)
        elif mode == SearchMode.INVESTOR_COMMS:
            hits = _search_investor_comms(query, max_results)
        else:
            hits = _search_web(query, mode, max_results)
    except Exception as e:
        logger.warning(
            "Web search failed for query '%s' (mode=%s): %s", query, mode, e
        )

    return SearchResponse(
        query=query,
        mode=mode,
        hits=hits,
        total_hits=len(hits),
    )


def _search_news(query: str, max_results: int) -> list[SearchHit]:
    """Search DuckDuckGo News for recent headlines.

    Uses DDGS.news() which returns dicts with keys:
        date, title, body, url, image, source

    Args:
        query: Search query (e.g. ticker symbol or company name).
        max_results: Maximum results to return.

    Returns:
        List of SearchHit objects.
    """
    results: list[SearchHit] = []

    try:
        with DDGS() as ddgs:
            for item in ddgs.news(query, max_results=max_results):
                try:
                    result = SearchHit(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        body=item.get("body", ""),
                        source=item.get("source", ""),
                        published_date=item.get("date"),
                        category="news",
                    )
                    results.append(result)
                except Exception as e:
                    logger.debug("Failed to parse news hit: %s", e)
    except Exception as e:
        logger.warning("News search failed for '%s': %s", query, e)

    # Fallback to web search if news returned nothing
    if not results:
        results = _search_web(query, SearchMode.HEADLINES, max_results)

    return results


def _search_web(
    query: str, mode: SearchMode, max_results: int
) -> list[SearchHit]:
    """General DuckDuckGo web search with mode-specific query construction.

    Uses DDGS.text() which returns dicts with keys: title, href, body

    Args:
        query: Base search query.
        mode: Search mode for query construction.
        max_results: Maximum results to return.

    Returns:
        List of SearchHit objects.
    """
    constructed = _build_query(query, mode)
    results: list[SearchHit] = []

    try:
        with DDGS() as ddgs:
            for item in ddgs.text(constructed, max_results=max_results):
                try:
                    results.append(_classify_hit(item))
                except Exception as e:
                    logger.debug("Failed to parse web hit: %s", e)
    except Exception as e:
        logger.warning("Web search failed for '%s': %s", constructed, e)

    return results


def _search_investor_comms(query: str, max_results: int) -> list[SearchHit]:
    """Search for investor communications (PDFs, presentations, earnings materials).

    Uses a simple keyword query that DDGS handles well, combined with
    investor-material terminology. No strict domain filtering — just
    returns top results and classifies by URL patterns.

    Args:
        query: Search query (ticker or company name).
        max_results: Maximum results to return.

    Returns:
        List of SearchHit objects.
    """
    constructed = _build_investor_query(query)
    results: list[SearchHit] = []

    try:
        with DDGS() as ddgs:
            for item in ddgs.text(constructed, max_results=max_results):
                try:
                    results.append(_classify_hit(item))
                except Exception as e:
                    logger.debug("Failed to parse investor comms hit: %s", e)
    except Exception as e:
        logger.warning(
            "Investor comms search failed for '%s': %s", query, e
        )

    return results


def _build_query(query: str, mode: SearchMode) -> str:
    """Build a mode-specific search query.

    Args:
        query: Base search query (e.g. ticker, company name).
        mode: Search mode.

    Returns:
        Constructed query string optimized for DuckDuckGo.
    """
    if mode == SearchMode.ANALYSIS:
        return (
            f"{query} financial analysis OR equity research "
            "OR deep dive OR investment thesis"
        )
    return query


def _build_investor_query(query: str) -> str:
    """Build an investor communications search query.

    Uses the ticker directly — DDGS text search struggles with long
    multi-keyword queries. The search results are supplemented with
    earnings-focused news search in the IR agent.

    Args:
        query: Base search query (e.g. ticker or company name).

    Returns:
        Constructed query string for investor materials.
    """
    return query
