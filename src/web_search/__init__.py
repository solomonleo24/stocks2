"""Web search module — DuckDuckGo search and URL content fetching.

Provides two MCP-compatible tools:
- `tool_web_search` — Search DuckDuckGo for headlines or analysis
- `tool_fetch_url` — Fetch a URL and extract content (HTML, PDF, plain text)

Usage as MCP tools:
    from src.web_search import tool_web_search, tool_fetch_url
    tool_web_search("AAPL", mode="headlines")
    tool_fetch_url("https://finance.yahoo.com/quote/AAPL/news/")

Usage in code (bypassing MCP):
    from src.web_search.searcher import search
    from src.web_search.fetcher import fetch_page
"""

from .models import FetchedPage, SearchHit, SearchMode, SearchResponse
from .searcher import search
from .fetcher import fetch_page
from .mcp import tool_web_search, tool_fetch_url

__all__ = [
    "FetchedPage",
    "SearchHit",
    "SearchMode",
    "SearchResponse",
    "fetch_page",
    "search",
    "tool_fetch_url",
    "tool_web_search",
]
