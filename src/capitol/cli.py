"""CLI entry point for Capitol Trades scraper.

Wraps the src.capitol library to provide a simple command-line interface
for scraping politician stock trades, querying by politician/symbol,
and retrieving analytics (top traded assets, buy momentum, party breakdown).

Usage::

    python -m src.capitol scrape --limit 50
    python -m src.capitol trades --politician "Nancy Pelosi"
    python -m src.capitol trades --symbol AAPL
    python -m src.capitol stats --politician "Nancy Pelosi"
    python -m src.capitol stats --symbol AAPL
    python -m src.capitol top-traded --limit 10
    python -m src.capitol buy-momentum --limit 10
    python -m src.capitol party-momentum --limit 5
    python -m src.capitol query --symbol AAPL --action BUY
    python -m src.capitol metadata
    python -m src.capitol save-trades --json trades.json
"""

import argparse
import asyncio
import json
import sys
from typing import Optional

from src.capitol import CapitolTrades


def _format_result(data, indent: int = 2) -> str:
    """Format a result for pretty printing."""
    if isinstance(data, dict):
        return json.dumps(data, indent=indent, default=str)
    elif hasattr(data, "model_dump"):
        return json.dumps(data.model_dump(), indent=indent, default=str)
    elif isinstance(data, list):
        return json.dumps(data, indent=indent, default=str)
    return str(data)


async def cmd_scrape(args: argparse.Namespace) -> None:
    """Scrape latest trades from capitoltrades.com."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    trades = await capitol.scrape_trades(limit=args.limit, save=not args.no_save)
    output = {"scraped_count": len(trades), "trades": [t.model_dump() for t in trades]}
    print(_format_result(output))


async def cmd_trades(args: argparse.Namespace) -> None:
    """Get trades filtered by politician or symbol."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    if args.politician:
        result = await capitol.get_politician_trades(
            politician=args.politician,
            days=args.days,
            limit=args.limit,
        )
    elif args.symbol:
        result = await capitol.get_issuer_trades(
            symbol=args.symbol,
            days=args.days,
            limit=args.limit,
        )
    else:
        print("Error: provide either --politician or --symbol", file=sys.stderr)
        sys.exit(1)
    print(_format_result(result))


async def cmd_stats(args: argparse.Namespace) -> None:
    """Get trading statistics for a politician or asset."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    if args.politician:
        result = await capitol.get_politician_stats(
            politician=args.politician,
            days=args.days,
        )
    elif args.symbol:
        result = await capitol.get_asset_stats(
            symbol=args.symbol,
            days=args.days,
        )
    else:
        print("Error: provide either --politician or --symbol", file=sys.stderr)
        sys.exit(1)
    print(_format_result(result))


async def cmd_top_traded(args: argparse.Namespace) -> None:
    """Get the most traded assets by politician activity."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    result = await capitol.get_top_traded_assets(
        limit=args.limit,
        days=args.days,
    )
    print(_format_result(result))


async def cmd_buy_momentum(args: argparse.Namespace) -> None:
    """Get assets with high buy momentum from politician activity."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    result = await capitol.get_buy_momentum_assets(
        limit=args.limit,
        days=args.days,
    )
    print(_format_result(result))


async def cmd_party_momentum(args: argparse.Namespace) -> None:
    """Get buy momentum broken down by political party."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    result = await capitol.get_party_buy_momentum(
        limit=args.limit,
        days=args.days,
    )
    print(_format_result(result))


async def cmd_query(args: argparse.Namespace) -> None:
    """Query saved trades from SQLite."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    trades = capitol.query_saved_trades(
        symbol=args.symbol,
        politician=args.politician,
        action=args.action,
        party=args.party,
        start_date=args.start_date,
        end_date=args.end_date,
        limit=args.limit,
    )
    output = {"count": len(trades), "trades": trades}
    print(_format_result(output))


async def cmd_metadata(args: argparse.Namespace) -> None:
    """Get scrape metadata and database counts."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    metadata = capitol.get_scrape_metadata()
    total = capitol.get_total_trades_saved()
    output = {"total_trades_saved": total, "metadata": metadata}
    print(_format_result(output))


async def cmd_save_trades(args: argparse.Namespace) -> None:
    """Scrape and save trades to a JSON file."""
    capitol = CapitolTrades(
        sqlite_path=args.sqlite_path,
        chroma_path=args.chroma_path,
    )
    trades = await capitol.scrape_trades(limit=args.limit, save=True)
    output = {
        "scraped_count": len(trades),
        "trades": [t.model_dump() for t in trades],
    }
    with open(args.json, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved {len(trades)} trades to {args.json}")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="capitol",
        description="Politician stock trade data from capitoltrades.com",
    )

    # Global options
    parser.add_argument("--sqlite-path", default=None, help="Path to SQLite database")
    parser.add_argument("--chroma-path", default=None, help="Path to ChromaDB storage")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # scrape
    scrape_parser = subparsers.add_parser("scrape", help="Scrape latest trades")
    scrape_parser.add_argument("--limit", type=int, default=50, help="Max trades to scrape")
    scrape_parser.add_argument("--no-save", action="store_true", help="Don't save to DB")

    # trades
    trades_parser = subparsers.add_parser("trades", help="Get trades by politician or symbol")
    trades_parser.add_argument("--politician", default=None, help="Politician name")
    trades_parser.add_argument("--symbol", default=None, help="Ticker symbol or issuer name")
    trades_parser.add_argument("--days", type=int, default=90, help="Lookback period (days)")
    trades_parser.add_argument("--limit", type=int, default=50, help="Max trades to return")

    # stats
    stats_parser = subparsers.add_parser("stats", help="Get trading statistics")
    stats_parser.add_argument("--politician", default=None, help="Politician name")
    stats_parser.add_argument("--symbol", default=None, help="Ticker symbol or asset name")
    stats_parser.add_argument("--days", type=int, default=90, help="Lookback period (days)")

    # top-traded
    top_parser = subparsers.add_parser("top-traded", help="Top traded assets")
    top_parser.add_argument("--limit", type=int, default=10, help="Max assets to return")
    top_parser.add_argument("--days", type=int, default=90, help="Lookback period (days)")

    # buy-momentum
    momentum_parser = subparsers.add_parser("buy-momentum", help="Assets with buy momentum")
    momentum_parser.add_argument("--limit", type=int, default=10, help="Max assets to return")
    momentum_parser.add_argument("--days", type=int, default=90, help="Lookback period (days)")

    # party-momentum
    party_parser = subparsers.add_parser("party-momentum", help="Party buy momentum breakdown")
    party_parser.add_argument("--limit", type=int, default=5, help="Max assets per category")
    party_parser.add_argument("--days", type=int, default=90, help="Lookback period (days)")

    # query
    query_parser = subparsers.add_parser("query", help="Query saved trades from SQLite")
    query_parser.add_argument("--symbol", default=None, help="Filter by ticker symbol")
    query_parser.add_argument("--politician", default=None, help="Filter by politician name")
    query_parser.add_argument("--action", default=None, help="Filter by action (BUY/SELL/RECEIVE/EXCHANGE)")
    query_parser.add_argument("--party", default=None, help="Filter by party (DEMOCRAT/REPUBLICAN)")
    query_parser.add_argument("--start-date", default=None, help="Start date (YYYY-MM-DD)")
    query_parser.add_argument("--end-date", default=None, help="End date (YYYY-MM-DD)")
    query_parser.add_argument("--limit", type=int, default=100, help="Max results")

    # metadata
    subparsers.add_parser("metadata", help="Get scrape metadata")

    # save-trades
    save_parser = subparsers.add_parser("save-trades", help="Scrape and save trades to JSON")
    save_parser.add_argument("--json", required=True, help="Output JSON file path")
    save_parser.add_argument("--limit", type=int, default=50, help="Max trades to scrape")

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "scrape",
        "trades",
        "stats",
        "top-traded",
        "buy-momentum",
        "party-momentum",
        "query",
        "metadata",
        "save-trades",
    }

    if args.command not in commands:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "scrape": cmd_scrape,
        "trades": cmd_trades,
        "stats": cmd_stats,
        "top-traded": cmd_top_traded,
        "buy-momentum": cmd_buy_momentum,
        "party-momentum": cmd_party_momentum,
        "query": cmd_query,
        "metadata": cmd_metadata,
        "save-trades": cmd_save_trades,
    }

    asyncio.run(dispatch[args.command](args))


if __name__ == "__main__":
    main()
