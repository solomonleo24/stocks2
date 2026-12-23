"""Finnhub API tools for company and market news.

Provides Pydantic-typed tool functions for fetching:
  - Company-specific news (by ticker)
  - Market-wide news (general)

These can be used as LangChain tools or called directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ====================================================================
# Pydantic models for Finnhub responses
# ====================================================================

@dataclass
class FinnhubNews:
    """A single news article from Finnhub.

    Attributes:
        headline: Article headline.
        source: Publishing source (e.g. "Benzinga", "MarketWatch").
        summary: Article summary/description.
        url: Article URL (empty string if unavailable).
        related: Related ticker symbols.
        category: Category tag (earnings, m&a, etc.) — empty if unavailable.
        datetime: Unix timestamp of publication.
        datetime_iso: ISO 8601 formatted date string.
    """

    headline: str
    source: str
    summary: str = ""
    url: str = ""
    related: str = ""
    category: str = ""
    datetime: int = 0
    datetime_iso: str = ""


@dataclass
class FinnhubCompanyNews:
    """Company-specific news from Finnhub.

    Attributes:
        ticker: Ticker symbol (e.g. "AAPL").
        total_count: Total articles found (may be truncated).
        articles: List of news articles (up to max_results).
    """

    ticker: str
    total_count: int = 0
    articles: list[FinnhubNews] = field(default_factory=list)


@dataclass
class FinnhubMarketNews:
    """General market news from Finnhub.

    Attributes:
        total_count: Total articles found (may be truncated).
        articles: List of news articles (up to max_results).
    """

    total_count: int = 0
    articles: list[FinnhubNews] = field(default_factory=list)


# ====================================================================
# Finnhub API client
# ====================================================================

def _get_finnhub_client() -> Optional["finnhub.Client"]:
    """Get a Finnhub client instance.

    Returns:
        finnhub.Client or None if API key not configured.
    """
    try:
        import finnhub
        from src.config import settings

        api_key = settings.finnhub.api_key
        if not api_key or api_key == "":
            logger.warning("Finnhub API key not configured. Set FINNHUB_API_KEY env var.")
            return None
        return finnhub.Client(api_key=api_key)
    except ImportError:
        logger.warning("finnhub-python not installed. Run: pip install finnhub-python")
        return None


# ====================================================================
# Tool functions
# ====================================================================

def fetch_company_news_range(
    ticker: str,
    start_date: str,
    end_date: str,
    max_results: int = 50,
) -> FinnhubCompanyNews:
    """Fetch company news from Finnhub for an explicit date range.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL").
        start_date: Range start (YYYY-MM-DD), inclusive.
        end_date: Range end (YYYY-MM-DD), inclusive.
        max_results: Maximum number of articles to return.

    Returns:
        FinnhubCompanyNews with ticker and article list (empty on failure
        or missing API key).
    """
    client = _get_finnhub_client()
    if client is None:
        return FinnhubCompanyNews(ticker=ticker.upper())

    try:
        from datetime import datetime, timezone

        raw_articles = client.company_news(
            ticker.upper(), _from=start_date, to=end_date,
        )

        articles: list[FinnhubNews] = []
        for item in (raw_articles or [])[:max_results]:
            dt_ts = item.get("datetime", 0)
            dt_iso = ""
            if dt_ts:
                try:
                    dt_iso = datetime.fromtimestamp(dt_ts, tz=timezone.utc).isoformat()
                except (ValueError, OSError):
                    pass

            articles.append(FinnhubNews(
                headline=item.get("headline", ""),
                source=item.get("source", ""),
                summary=item.get("summary", ""),
                url=item.get("url", ""),
                related=item.get("related", ""),
                category=item.get("category", ""),
                datetime=dt_ts,
                datetime_iso=dt_iso,
            ))

        total = raw_articles[0].get("total", len(articles)) if raw_articles else 0
        return FinnhubCompanyNews(
            ticker=ticker.upper(),
            total_count=total,
            articles=articles,
        )

    except Exception as e:
        logger.warning("Finnhub company news failed for %s: %s", ticker, e)
        return FinnhubCompanyNews(ticker=ticker.upper())


def get_company_news(
    ticker: str,
    days: int = 5,
    max_results: int = 15,
    as_of: Optional[str] = None,
    db_path: Optional[str] = None,
) -> FinnhubCompanyNews:
    """Fetch company-specific news from Finnhub, with optional PIT cutoff.

    When ``as_of`` is set, the news window ends at that date instead of
    today — the point-in-time contract for backtests. Reads are served
    from the local SQLite cache (``news_articles`` table) with write-through
    of live fetches; see ``src/finnhub_news/storage.py``.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL").
        days: Lookback period in days (default 5).
        max_results: Maximum number of articles to return.
        as_of: Optional point-in-time end date (YYYY-MM-DD). None means
            "now" (today's behavior).
        db_path: SQLite path for the news cache. Defaults to
            data/stocks.db. Cache I/O failures degrade gracefully.

    Returns:
        FinnhubCompanyNews with ticker and article list.
    """
    from datetime import datetime, timedelta, timezone

    from .storage import get_cached_company_news

    ticker = ticker.upper()

    if as_of:
        end_dt = datetime.strptime(as_of, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    else:
        end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)

    # Read-through cache: serve from cache when populated, else fetch.
    cached = get_cached_company_news(ticker, start_dt, end_dt, db_path=db_path)
    if cached is not None:
        logger.debug(
            "News cache HIT: %s (%d articles, %s..%s)",
            ticker, len(cached.articles),
            start_dt.date().isoformat(), end_dt.date().isoformat(),
        )
        return FinnhubCompanyNews(
            ticker=ticker,
            total_count=len(cached.articles),
            articles=cached.articles[:max_results],
        )

    news = fetch_company_news_range(
        ticker,
        start_dt.strftime("%Y-%m-%d"),
        end_dt.strftime("%Y-%m-%d"),
        max_results=max(max_results, 15),
    )

    # Write-through best effort — cache failures must not break callers.
    try:
        from .storage import cache_articles

        cache_articles(ticker, news.articles, db_path=db_path)
    except Exception as e:  # noqa: BLE001 — cache write failures vary
        logger.debug("News cache write failed for %s: %s", ticker, e)

    return FinnhubCompanyNews(
        ticker=ticker,
        total_count=news.total_count,
        articles=news.articles[:max_results],
    )


def get_market_news(
    max_results: int = 15,
) -> FinnhubMarketNews:
    """Fetch general market news from Finnhub.

    Args:
        max_results: Maximum number of articles to return.

    Returns:
        FinnhubMarketNews with article list.
    """
    client = _get_finnhub_client()
    if client is None:
        return FinnhubMarketNews()

    try:
        # finnhub-python's general_news signature is (category, min_id=0) —
        # it takes no max_results; slice the response ourselves below.
        raw_articles = client.general_news("general")

        articles: list[FinnhubNews] = []
        for item in raw_articles[:max_results]:
            dt_ts = item.get("datetime", 0)
            dt_iso = ""
            if dt_ts:
                try:
                    from datetime import datetime, timezone
                    dt_iso = datetime.fromtimestamp(dt_ts, tz=timezone.utc).isoformat()
                except (ValueError, OSError):
                    pass

            articles.append(FinnhubNews(
                headline=item.get("headline", ""),
                source=item.get("source", ""),
                summary=item.get("summary", ""),
                url=item.get("url", ""),
                related=item.get("related", ""),
                category=item.get("category", ""),
                datetime=dt_ts,
                datetime_iso=dt_iso,
            ))

        return FinnhubMarketNews(
            total_count=len(articles),
            articles=articles,
        )

    except Exception as e:
        logger.warning("Finnhub market news failed: %s", e)
        return FinnhubMarketNews()


# ====================================================================
# Formatting helpers for LLM prompts
# ====================================================================

def format_company_news(news: FinnhubCompanyNews) -> str:
    """Format company news into a string for LLM prompts.

    Args:
        news: FinnhubCompanyNews result.

    Returns:
        Formatted string suitable for prompt injection.
    """
    if not news.articles:
        return f"NEWS [{news.ticker}]: No articles found in last 5 days"

    lines = [f"NEWS [{news.ticker}] — {len(news.articles)} articles (last 5 days):"]
    for i, article in enumerate(news.articles, 1):
        line = f"  {i}. {article.headline}"
        if article.source:
            line += f" ({article.source})"
        if article.datetime_iso:
            line += f" | {article.datetime_iso[:10]}"
        if article.category:
            line += f" | cat: {article.category}"
        lines.append(line)

    return "\n".join(lines)


def format_market_news(news: FinnhubMarketNews) -> str:
    """Format market news into a string for LLM prompts.

    Args:
        news: FinnhubMarketNews result.

    Returns:
        Formatted string suitable for prompt injection.
    """
    if not news.articles:
        return "MARKET NEWS: No recent articles found"

    lines = [f"MARKET NEWS — {len(news.articles)} articles (recent):"]
    for i, article in enumerate(news.articles, 1):
        line = f"  {i}. {article.headline}"
        if article.source:
            line += f" ({article.source})"
        if article.datetime_iso:
            line += f" | {article.datetime_iso[:10]}"
        if article.category:
            line += f" | cat: {article.category}"
        lines.append(line)

    return "\n".join(lines)


def format_company_news_for_sentiment(news: FinnhubCompanyNews, max_articles: int = 8) -> str:
    """Format company news specifically for the sentiment analysis prompt.

    Includes headline + source + brief summary for context.

    Args:
        news: FinnhubCompanyNews result.
        max_articles: Maximum articles to include.

    Returns:
        Formatted string for sentiment prompt injection.
    """
    if not news.articles:
        return f"Company news for {news.ticker}: None available in last 5 days"

    lines = [f"Company News ({news.ticker}) — last 5 days:"]
    for i, article in enumerate(news.articles[:max_articles], 1):
        line = f"- {article.headline}"
        if article.source:
            line += f" [{article.source}]"
        if article.summary and len(article.summary) > 0:
            summary_preview = article.summary[:200]
            if len(article.summary) > 200:
                summary_preview += "..."
            line += f"\n  Summary: {summary_preview}"
        lines.append(line)

    return "\n".join(lines)
