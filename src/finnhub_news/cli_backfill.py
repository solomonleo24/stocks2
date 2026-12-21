"""CLI: backfill historical company news into the SQLite cache.

Fetches finnhub company news for a date range, chunked by ``--chunk-days``
(default 30) to stay inside rate limits, and writes each chunk into the
``news_articles`` cache table.

Probe-first note: some finnhub tiers only return recent news regardless of
the requested range. Run once and check ``cache_coverage`` output — if the
earliest chunk stores nothing, the tier can't serve history and the
backtest news layer degrades to cache-empty (prompts run without news).

Usage:
    python -m src.finnhub_news.cli_backfill AAPL MSFT --start 2025-12-20 --end 2026-12-18
    python -m src.finnhub_news.cli_backfill AAPL --chunk-days 7
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from .storage import cache_articles, cache_coverage
from .tools import fetch_company_news_range

logger = logging.getLogger(__name__)

# Pacing between chunk fetches — finnhub free tier is 60 calls/min.
CHUNK_PACING_SECONDS = 1.2


def backfill_news_range(
    ticker: str,
    start: date,
    end: date,
    chunk_days: int = 30,
    max_per_chunk: int = 200,
    db_path: Optional[str] = None,
) -> int:
    """Fetch and cache company news for a date range, chunked by window.

    Args:
        ticker: Stock ticker symbol.
        start: First day of the range (inclusive).
        end: Last day of the range (inclusive).
        chunk_days: Days per fetch chunk (rate-limit pacing).
        max_per_chunk: Max articles per chunk fetch.
        db_path: SQLite path for the cache. Defaults to data/stocks.db.

    Returns:
        Number of articles stored (deduplicated by the cache).
    """
    if start > end:
        raise ValueError(f"start {start} is after end {end}")

    total = 0
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=chunk_days - 1), end)
        logger.info(
            "Fetching %s news %s..%s", ticker,
            chunk_start.isoformat(), chunk_end.isoformat(),
        )
        news = fetch_company_news_range(
            ticker.upper(),
            chunk_start.isoformat(),
            chunk_end.isoformat(),
            max_results=max_per_chunk,
        )
        stored = cache_articles(ticker.upper(), news.articles, db_path=db_path)
        logger.info(
            "Chunk %s..%s: %d fetched, %d new stored",
            chunk_start.isoformat(), chunk_end.isoformat(),
            len(news.articles), stored,
        )
        total += stored
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(CHUNK_PACING_SECONDS)

    return total


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Backfill historical company news into the SQLite cache",
    )
    parser.add_argument("tickers", nargs="+", help="Ticker symbols to backfill")
    parser.add_argument("--start", required=True, metavar="YYYY-MM-DD",
                        help="Range start (inclusive)")
    parser.add_argument("--end", required=True, metavar="YYYY-MM-DD",
                        help="Range end (inclusive)")
    parser.add_argument("--chunk-days", type=int, default=30,
                        help="Days per fetch chunk (default 30)")
    parser.add_argument("--db", default=None,
                        help="SQLite database path (default data/stocks.db)")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """Run the news backfill CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()

    for ticker in args.tickers:
        try:
            n = backfill_news_range(
                ticker.upper(), start, end,
                chunk_days=args.chunk_days, db_path=args.db,
            )
            print(f"{ticker.upper()}: {n} articles stored ({args.start}..{args.end})")
        except Exception as e:  # noqa: BLE001 — per-ticker failures vary
            print(f"{ticker.upper()}: FAILED — {e}")

    coverage = cache_coverage(db_path=args.db)
    if coverage:
        print("\nCache coverage (earliest..latest):")
        for t, (lo, hi) in sorted(coverage.items()):
            print(f"  {t}: {lo}..{hi}")


if __name__ == "__main__":
    main()