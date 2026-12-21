"""CLI: print the latest finnhub news (company and/or market) for intraday use.

Real-time news exploration tool for the main agent during the trading day.

Usage:
    python -m src.finnhub_news.cli_news AAPL MSFT              # company news, last 3 days
    python -m src.finnhub_news.cli_news AAPL --days 7 --max 20
    python -m src.finnhub_news.cli_news --market               # general market news
    python -m src.finnhub_news.cli_news AAPL --market          # both
"""

from __future__ import annotations

import argparse
import sys

from .tools import (
    format_company_news,
    format_market_news,
    get_company_news,
    get_market_news,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.finnhub_news.cli_news",
        description="Print the latest finnhub company and/or market news.",
    )
    parser.add_argument(
        "tickers", nargs="*",
        help="Ticker symbols for company news (omit with --market only)",
    )
    parser.add_argument("--days", type=int, default=3,
                        help="Lookback days for company news (default 3)")
    parser.add_argument("--max", type=int, default=10,
                        help="Max articles per ticker/feed (default 10)")
    parser.add_argument("--market", action="store_true",
                        help="Also print general market news")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the news CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    if not args.tickers and not args.market:
        print("ERROR: provide at least one ticker or --market", file=sys.stderr)
        sys.exit(1)

    for ticker in args.tickers:
        news = get_company_news(ticker.upper(), days=args.days,
                                max_results=args.max)
        print(f"\n{'=' * 60}\n{ticker.upper()} — company news "
              f"(last {args.days} days)\n{'=' * 60}")
        print(format_company_news(news))

    if args.market:
        news = get_market_news(max_results=args.max)
        print(f"\n{'=' * 60}\nMarket news\n{'=' * 60}")
        print(format_market_news(news))


if __name__ == "__main__":
    main()