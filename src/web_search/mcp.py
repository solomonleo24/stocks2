"""MCP tool definitions for web search and URL fetching.

Exports two tools:
- `web_search` — Search DuckDuckGo for headlines, analysis, or investor materials.
- `fetch_url` — Fetch a URL and extract its content (HTML, PDF, plain text).
"""

from __future__ import annotations

from .models import SearchMode
from .searcher import search
from .fetcher import fetch_page


def tool_web_search(
    query: str,
    mode: str = "headlines",
    max_results: int = 10,
) -> str:
    """Search the web for financial information using DuckDuckGo.

    Searches for recent headlines, financial analysis, or investor
    communications (PDFs, presentations, earnings decks).

    Args:
        query: Search query — e.g. a ticker symbol ("AAPL"), company name
            ("Apple Inc"), or freeform query ("Apple earnings 2026").
        mode: Search mode. One of:
            - "headlines" — Recent news headlines (default)
            - "analysis" — Financial analysis, equity research, deep dives
            - "investor_comms" — PDFs, presentations, earnings materials
        max_results: Maximum number of results to return (default 10).

    Returns:
        Formatted text with query, mode, and list of hits
        (title, url, snippet, source, date, category).

    Example:
        >>> tool_web_search("AAPL", mode="headlines")
        >>> tool_web_search("NVIDIA", mode="analysis")
        >>> tool_web_search("MSFT", mode="investor_comms")
    """
    try:
        search_mode = SearchMode(mode)
    except ValueError:
        available = ", ".join(m.value for m in SearchMode)
        return f"Error: Invalid mode '{mode}'. Available modes: {available}"

    response = search(query=query, mode=search_mode, max_results=max_results)

    lines = [
        f"Search: {query} (mode={mode}, {response.total_hits} results)\n"
    ]

    for i, hit in enumerate(response.hits, 1):
        lines.append(f"  [{i}] {hit.title}")
        lines.append(f"      URL: {hit.url}")
        if hit.body:
            lines.append(f"      Snippet: {hit.body[:200]}")
        if hit.source:
            lines.append(f"      Source: {hit.source}")
        if hit.published_date:
            lines.append(f"      Date: {hit.published_date}")
        if hit.category != "article":
            lines.append(f"      Type: {hit.category}")
        lines.append("")

    return "\n".join(lines)


def tool_fetch_url(
    url: str,
    max_content_chars: int = 20000,
) -> str:
    """Fetch a URL and extract its content.

    Automatically detects content type:
    - **HTML** — Extracts visible text using BeautifulSoup
      (strips scripts, styles, nav elements)
    - **PDF** — Extracts text from all pages using PyPDF2
    - **Plain text** — Returns raw content as-is

    Args:
        url: The URL to fetch (http or https).
        max_content_chars: Maximum characters to return (default 20000).

    Returns:
        Text with metadata (URL, content type, title) followed by
        the extracted content.

    Example:
        >>> tool_fetch_url("https://finance.yahoo.com/quote/AAPL/")
        >>> tool_fetch_url("https://example.com/report.pdf")
    """
    page = fetch_page(url=url, max_content_chars=max_content_chars)

    lines = [
        f"URL: {page.url}",
        f"Type: {page.content_type}",
        f"Success: {'Yes' if page.success else 'No'}",
    ]
    if page.title:
        lines.append(f"Title: {page.title}")
    if page.error:
        lines.append(f"Error: {page.error}")

    if page.success and page.content:
        lines.append("")
        lines.append("--- Content ---")
        lines.append(page.content)
    elif not page.success:
        lines.append(f"\nCould not fetch content: {page.error}")

    return "\n".join(lines)
