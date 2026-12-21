"""SQLite read-through cache for Finnhub company news.

Backtests need news *as of* a past date, which the live Finnhub API cannot
guarantee (tier-dependent historical reach — probe before relying on it).
This cache stores articles keyed ``(ticker, datetime_utc, headline)`` so
repeated day-loop lookups over the same window cost zero API calls, and
live fetches are write-through cached for future as-of queries.

Table: ``news_articles(id PK, ticker, datetime_utc, headline, source,
summary, url, category, fetched_at, UNIQUE(ticker, datetime_utc, headline))``
where ``datetime_utc`` is YYYY-MM-DDTHH:MM:SS (UTC).
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .tools import FinnhubCompanyNews, FinnhubNews

logger = logging.getLogger(__name__)

DB_NAME = "stocks.db"

# A cache window with zero stored articles is treated as a miss (the cache
# has never been populated for it); any stored article is a hit.
_EMPTY_WINDOW_IS_MISS = True


def _default_sqlite_path() -> Path:
    return Path("data") / DB_NAME


def _dt_utc(article: FinnhubNews) -> str:
    """Normalize an article's timestamp to YYYY-MM-DDTHH:MM:SS (UTC).

    Args:
        article: News article (unix ``datetime`` field).

    Returns:
        UTC timestamp string, or "" when the article has no timestamp.
    """
    if not article.datetime:
        return ""
    try:
        return datetime.fromtimestamp(
            article.datetime, tz=timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%S")
    except (ValueError, OSError):
        return ""


def _init_sqlite(sqlite_path: Path) -> None:
    """Create the news_articles table if it doesn't exist."""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(sqlite_path)) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS news_articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                datetime_utc TEXT NOT NULL,
                headline TEXT NOT NULL,
                source TEXT DEFAULT '',
                summary TEXT DEFAULT '',
                url TEXT DEFAULT '',
                category TEXT DEFAULT '',
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(ticker, datetime_utc, headline)
            );

            CREATE INDEX IF NOT EXISTS idx_news_articles_ticker
                ON news_articles(ticker, datetime_utc);
        """)


def cache_articles(
    ticker: str,
    articles: list[FinnhubNews],
    db_path: Optional[str] = None,
) -> int:
    """Write articles into the cache (idempotent).

    Args:
        ticker: Stock ticker symbol.
        articles: Articles to store (articles without timestamps are skipped).
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        Number of rows inserted (duplicates ignored).
    """
    if not articles:
        return 0

    path = Path(db_path) if db_path else _default_sqlite_path()
    _init_sqlite(path)

    rows = [
        (
            ticker.upper(),
            _dt_utc(a),
            a.headline,
            a.source,
            a.summary,
            a.url,
            a.category,
        )
        for a in articles
        if a.headline and a.datetime
    ]
    if not rows:
        return 0

    with sqlite3.connect(str(path)) as conn:
        cursor = conn.executemany(
            """
            INSERT OR IGNORE INTO news_articles
                (ticker, datetime_utc, headline, source, summary, url, category)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        return cursor.rowcount


def get_cached_company_news(
    ticker: str,
    start: datetime,
    end: datetime,
    db_path: Optional[str] = None,
) -> Optional[FinnhubCompanyNews]:
    """Query cached articles for a ticker within [start, end].

    Args:
        ticker: Stock ticker symbol.
        start: Window start (inclusive), aware or naive datetime.
        end: Window end (inclusive).
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        FinnhubCompanyNews with cached articles ordered newest first, or
        None when the cache holds nothing for this window (miss — the
        caller should fetch live).
    """
    path = Path(db_path) if db_path else _default_sqlite_path()
    if not path.exists():
        return None

    start_iso = start.strftime("%Y-%m-%dT%H:%M:%S")
    end_iso = end.strftime("%Y-%m-%dT%H:%M:%S")

    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT headline, source, summary, url, category, datetime_utc
            FROM news_articles
            WHERE ticker = ? AND datetime_utc >= ? AND datetime_utc <= ?
            ORDER BY datetime_utc DESC
            """,
            (ticker.upper(), start_iso, end_iso),
        ).fetchall()

    if not rows and _EMPTY_WINDOW_IS_MISS:
        return None

    articles = [
        FinnhubNews(
            headline=row["headline"],
            source=row["source"] or "",
            summary=row["summary"] or "",
            url=row["url"] or "",
            category=row["category"] or "",
            datetime=int(
                datetime.strptime(row["datetime_utc"], "%Y-%m-%dT%H:%M:%S")
                .replace(tzinfo=timezone.utc)
                .timestamp()
            ),
            datetime_iso=row["datetime_utc"],
        )
        for row in rows
    ]
    return FinnhubCompanyNews(ticker=ticker.upper(), articles=articles)


def cache_coverage(db_path: Optional[str] = None) -> dict[str, tuple[str, str]]:
    """Summarize per-ticker cache coverage.

    Args:
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        Dict ticker → (min_datetime_utc, max_datetime_utc). Empty when the
        table or file does not exist.
    """
    path = Path(db_path) if db_path else _default_sqlite_path()
    if not path.exists():
        return {}
    with sqlite3.connect(str(path)) as conn:
        try:
            rows = conn.execute(
                """
                SELECT ticker, MIN(datetime_utc), MAX(datetime_utc)
                FROM news_articles GROUP BY ticker
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
    return {r[0]: (r[1], r[2]) for r in rows}


def get_cached_news_as_result(
    ticker: str,
    days: int,
    as_of: str,
    db_path: Optional[str] = None,
) -> Optional[FinnhubCompanyNews]:
    """Cache query for the ``get_company_news`` as-of contract.

    Convenience wrapper: window = [as_of − days, as_of].

    Args:
        ticker: Stock ticker symbol.
        days: Lookback days ending at ``as_of``.
        as_of: End date (YYYY-MM-DD).
        db_path: SQLite path. Defaults to data/stocks.db.

    Returns:
        FinnhubCompanyNews or None on cache miss.
    """
    end = datetime.strptime(as_of, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    from datetime import timedelta

    start = end - timedelta(days=days)
    return get_cached_company_news(ticker, start, end, db_path=db_path)