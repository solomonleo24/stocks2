"""CLI entry point for the stocks ingestion pipeline.

Provides subcommands for extracting fundamentals from SEC 10-K filings
and storing them in SQLite, querying stored data, and viewing metadata.

Usage::

    python -m src.ingest fundamentals --tickers AAPL,MSFT
    python -m src.ingest fundamentals --tickers AAPL --year 2023
    python -m src.ingest query --ticker AAPL --limit 10
    python -m src.ingest metadata
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from src.fundamentals import FundamentalExtractor
from src.fundamentals.dataclass import Fundamental
from src.ingest.db import FundamentalsStorage
from src.ingest.extract_technical import sync_technical
from src.ingest.options import (
    OptionsStorage,
    analyze_bear_call_spread,
    fetch_chains,
)
from src.ingest.technical_storage import TechnicalStorage

logger = logging.getLogger(__name__)

CRITICAL_FIELDS = [
    "financials.revenue",
    "financials.net_income",
    "financials.operating_income",
    "financials.total_assets",
    "financials.stockholders_equity",
]


def _format_result(data) -> str:
    """Format a result for pretty printing."""
    return json.dumps(data, indent=2, default=str)


def _extract_fundamental(
    ticker: str,
    year: Optional[int] = None,
    use_year: bool = False,
) -> tuple[str, Fundamental, None | str]:
    """Extract fundamentals for a single ticker.

    Args:
        ticker: Stock ticker symbol.
        year: Fiscal year to extract (if use_year is True).
        use_year: If True, extract specific year; otherwise extract latest.

    Returns:
        Tuple of (ticker, fundamental, error_message).
        If error_message is not None, extraction failed.
    """
    try:
        if use_year:
            fundamental = FundamentalExtractor.from_year(ticker, year, nlp=False)
        else:
            fundamental = FundamentalExtractor.from_company(ticker)

        validation = fundamental.validate(CRITICAL_FIELDS)
        if not validation["pass"]:
            missing = ", ".join(validation["missing_critical"])
            return ticker, None, f"Validation failed: missing fields: {missing}"

        return ticker, fundamental, None
    except Exception as e:
        logger.error("Failed to extract %s: %s", ticker, e)
        return ticker, None, str(e)


def _cmd_fundamentals(args: argparse.Namespace) -> None:
    """Extract fundamentals for ticker(s) and store in SQLite."""
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("Error: --tickers must be provided with at least one ticker", file=sys.stderr)
        sys.exit(1)

    use_year = args.year is not None
    db = FundamentalsStorage(args.sqlite_path)

    results = {"tickers": [], "inserted": 0, "updated": 0, "failed": 0, "total": len(tickers)}

    if args.dry_run:
        print("Dry run — no data will be written")
        for ticker in tickers:
            entry = {"ticker": ticker}
            if use_year:
                entry["year"] = args.year
            entry["mode"] = "specific year" if use_year else "latest"
            results["tickers"].append(entry)
        print(_format_result(results))
        return

    max_workers = min(args.max_workers, len(tickers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for ticker in tickers:
            future = executor.submit(
                _extract_fundamental, ticker, args.year, use_year
            )
            futures[future] = ticker

        for future in as_completed(futures):
            ticker, fundamental, error = future.result()
            entry = {"ticker": ticker}

            if error:
                entry["status"] = "failed"
                entry["error"] = error
                results["tickers"].append(entry)
                results["failed"] += 1
                logger.warning("Skipping %s: %s", ticker, error)
                continue

            try:
                rows = db.upsert_fundamental(fundamental)
                entry["status"] = "inserted" if rows == 1 else "updated"
                entry["fiscal_year_end"] = fundamental.fiscal_year_end
                entry["period_end_date"] = fundamental.period_end_date
                results["tickers"].append(entry)
                results["inserted"] += 1
                logger.info("Stored %s (%s)", ticker, fundamental.fiscal_year_end)
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = str(e)
                results["tickers"].append(entry)
                results["failed"] += 1
                logger.error("Failed to store %s: %s", ticker, e)

    results["processed"] = results["inserted"] + results["failed"]
    print(_format_result(results))

    if results["failed"] > 0:
        sys.exit(1)


def _cmd_technical(args: argparse.Namespace) -> None:
    """Extract technical (OHLCV) data for ticker(s) and store in SQLite."""
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("Error: --tickers must be provided with at least one ticker", file=sys.stderr)
        sys.exit(1)

    db = TechnicalStorage(args.sqlite_path)
    force_full = getattr(args, "force_full", False)

    results = {"tickers": [], "inserted": 0, "failed": 0, "total": len(tickers)}

    if args.dry_run:
        print("Dry run — no data will be written")
        for ticker in tickers:
            entry = sync_technical(ticker, db, dry_run=True,
                                   force_full=force_full)
            results["tickers"].append(entry)
        print(_format_result(results))
        return

    max_workers = min(args.max_workers, len(tickers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(sync_technical, ticker, db,
                            force_full=force_full): ticker
            for ticker in tickers
        }

        for future in as_completed(futures):
            ticker = futures[future]
            try:
                entry = future.result()
                results["tickers"].append(entry)

                if entry["rows_inserted"] > 0:
                    results["inserted"] += entry["rows_inserted"]
                    logger.info("Stored %d rows for %s", entry["rows_inserted"], ticker)
                elif entry.get("status") == "up_to_date":
                    logger.info("%s is up to date", ticker)
                else:
                    logger.warning("%s: %s", ticker, entry.get("status", "unknown"))
            except Exception as e:
                entry = {"ticker": ticker, "status": "failed", "error": str(e)}
                results["tickers"].append(entry)
                results["failed"] += 1
                logger.error("Failed to sync %s: %s", ticker, e)

    print(_format_result(results))

    if results["failed"] > 0:
        sys.exit(1)


def _cmd_query(args: argparse.Namespace) -> None:
    """Query stored fundamentals."""
    db = FundamentalsStorage(args.sqlite_path)
    results = db.query(
        ticker=args.ticker,
        year=args.year,
        limit=args.limit,
    )
    output = {"count": len(results), "results": results}
    print(_format_result(output))


def _cmd_quote(args: argparse.Namespace) -> None:
    """Print real-time yfinance quotes + recent history for ticker(s)."""
    import yfinance as yf

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("Error: --tickers must be provided with at least one ticker", file=sys.stderr)
        sys.exit(1)

    results = []
    for ticker in tickers:
        entry: dict = {"ticker": ticker}
        try:
            tk = yf.Ticker(ticker)
            info = tk.fast_info
            entry.update({
                "last_price": getattr(info, "last_price", None),
                "previous_close": getattr(info, "previous_close", None),
                "day_high": getattr(info, "day_high", None),
                "day_low": getattr(info, "day_low", None),
                "year_high": getattr(info, "year_high", None),
                "year_low": getattr(info, "year_low", None),
                "market_cap": getattr(info, "market_cap", None),
                "last_volume": getattr(info, "last_volume", None),
                "ten_day_closes": getattr(info, "ten_day_closes", None),
            })
        except Exception as e:  # noqa: BLE001 — fetch errors vary
            entry["error"] = str(e)
        results.append(entry)

    print(_format_result({"quotes": results}))


def _cmd_options(args: argparse.Namespace) -> None:
    """Fetch and store option chains for the given tickers."""
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    storage = OptionsStorage(args.sqlite_path)
    for ticker in tickers:
        try:
            result = fetch_chains(
                ticker,
                max_expirations=args.max_expirations,
                storage=storage,
            )
            print(_format_result(result))
        except Exception as e:
            logger.error("options fetch failed for %s: %s", ticker, e)
            print(f"{ticker}: ERROR {e}")


def _cmd_options_spread(args: argparse.Namespace) -> None:
    """Analyze a defined-risk vertical spread from stored chain data."""
    if args.type != "bear_call":
        raise SystemExit(f"unsupported spread type: {args.type} (only bear_call for now)")
    storage = OptionsStorage(args.sqlite_path)
    try:
        analysis = analyze_bear_call_spread(
            args.ticker,
            args.expiration,
            args.short_strike,
            args.long_strike,
            storage=storage,
        )
    except Exception as e:
        raise SystemExit(f"spread analysis failed: {e}")

    s, l = analysis.short_leg, analysis.long_leg
    print(f"\n=== {analysis.ticker} {analysis.structure} ({analysis.expiration}, "
          f"{analysis.days_to_expiry:.0f}d to expiry) ===")
    print(f"Spot: ${analysis.spot}")
    print(f"  SELL {s.option_type} {s.strike:.2f} @ ${s.price:.2f}  (OI={s.oi})")
    print(f"  BUY  {l.option_type} {l.strike:.2f} @ ${l.price:.2f}  (OI={l.oi})")
    print(f"Net credit:        ${analysis.credit_debit:.2f}/sh  (${analysis.credit_debit*100:.0f} per spread)")
    print(f"Max profit:        ${analysis.max_profit:.2f}/sh  (${analysis.max_profit*100:.0f})")
    print(f"Max loss:          ${analysis.max_loss:.2f}/sh  (${analysis.max_loss*100:.0f})")
    print(f"Breakeven:         ${analysis.breakeven:.2f}")
    print(f"Risk/reward:       1 : {analysis.max_loss/analysis.max_profit:.2f}" if analysis.max_profit else "n/a")
    print(f"Prob of profit:    {analysis.pop_note}")
    print(f"Liquidity:         {analysis.liquidity_note}")
    print("\nADVISORY ONLY — no order placed. Human approves/executes manually.")


def _cmd_metadata(args: argparse.Namespace) -> None:
    """Show database metadata."""
    db = FundamentalsStorage(args.sqlite_path)
    total = db.get_total_count()
    meta = db.get_metadata()
    output = {"total_fundamentals": total, "metadata": meta}
    print(_format_result(output))


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="ingest",
        description="Data ingestion pipeline for the stocks trading agent",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # shared options
    sqlite_help = "Path to SQLite database (default: data/stocks.db)"

    # fundamentals
    fund_parser = subparsers.add_parser("fundamentals", help="Extract fundamentals and store in SQLite")
    fund_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)
    fund_parser.add_argument(
        "--tickers",
        required=True,
        help="Comma-separated ticker symbols (e.g., AAPL,MSFT,GOOGL)",
    )
    fund_parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Fiscal year to extract (default: latest 10-K)",
    )
    fund_parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Max concurrent tickers to process (default: 3)",
    )
    fund_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be extracted without writing",
    )

    # technical
    tech_parser = subparsers.add_parser("technical", help="Extract technical (OHLCV) data and store in SQLite")
    tech_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)
    tech_parser.add_argument(
        "--tickers",
        required=True,
        help="Comma-separated ticker symbols (e.g., AAPL,MSFT,GOOGL)",
    )
    tech_parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="Max concurrent tickers to process (default: 3)",
    )
    tech_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be extracted without writing",
    )
    tech_parser.add_argument(
        "--force-full",
        action="store_true",
        help="Re-fetch full history even when partial data exists",
    )

    # query
    query_parser = subparsers.add_parser("query", help="Query stored fundamentals")
    query_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)
    query_parser.add_argument("--ticker", default=None, help="Filter by ticker symbol")
    query_parser.add_argument("--year", default=None, help="Filter by fiscal year end")
    query_parser.add_argument("--limit", type=int, default=100, help="Max results (default: 100)")

    # metadata
    meta_parser = subparsers.add_parser("metadata", help="Database metadata and counts")
    meta_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)

    # quote (real-time yfinance)
    quote_parser = subparsers.add_parser(
        "quote", help="Print real-time yfinance quotes for ticker(s)"
    )
    quote_parser.add_argument(
        "--tickers",
        required=True,
        help="Comma-separated ticker symbols (e.g., AAPL,MSFT)",
    )

    # options (chain fetch)
    opt_parser = subparsers.add_parser(
        "options", help="Fetch and store option chains from yfinance"
    )
    opt_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)
    opt_parser.add_argument(
        "--tickers",
        required=True,
        help="Comma-separated ticker symbols (e.g., CHWY,CPNG)",
    )
    opt_parser.add_argument(
        "--max-expirations",
        type=int,
        default=4,
        help="Nearest expirations to fetch (default: 4)",
    )

    # options-spread (vertical spread analysis)
    spread_parser = subparsers.add_parser(
        "options-spread", help="Analyze a defined-risk vertical spread"
    )
    spread_parser.add_argument("--sqlite-path", default=None, help=sqlite_help)
    spread_parser.add_argument("--ticker", required=True, help="Underlying ticker")
    spread_parser.add_argument(
        "--type",
        default="bear_call",
        help="Spread type (default: bear_call)",
    )
    spread_parser.add_argument(
        "--expiration", required=True, help="Expiration date (YYYY-MM-DD)"
    )
    spread_parser.add_argument(
        "--short-strike", type=float, required=True, help="Short (sold) leg strike"
    )
    spread_parser.add_argument(
        "--long-strike", type=float, required=True, help="Long (bought) leg strike"
    )

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "fundamentals": _cmd_fundamentals,
        "technical": _cmd_technical,
        "query": _cmd_query,
        "metadata": _cmd_metadata,
        "quote": _cmd_quote,
        "options": _cmd_options,
        "options-spread": _cmd_options_spread,
    }

    if args.command not in commands:
        parser.print_help()
        sys.exit(1)

    commands[args.command](args)


if __name__ == "__main__":
    main()
