"""CLI for the screening pipeline.

Pulls a universe live from the Nasdaq screener API (or uses ``--tickers``),
fetches prices in bulk, runs a registered screener, and writes ranked
top-N candidates to the ``screened_universe`` table (trade desk contract).

Usage::

    python -m src.screening --screener drawdown_3m --sector technology --marketcap gt10b
    python -m src.screening --screener drawdown_3m --tickers AAPL,MCD,ADBE
    python -m src.screening --list-screeners
"""

from __future__ import annotations

import argparse
import logging
import sys

import httpx

from src.config import settings

from .base import list_screeners, run_screener
from .fetch import bulk_fetch_prices
from .models import UniverseEntry
from .storage import ScreenedUniverseStorage
from .universe import VALID_MARKETCAPS, fetch_universe

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.screening",
        description="Screen a live universe and write ranked candidates to screened_universe.",
    )
    parser.add_argument(
        "--screener",
        default="drawdown_3m",
        help="Screener name to run (see --list-screeners). Default: drawdown_3m",
    )
    parser.add_argument(
        "--sector",
        default=None,
        help="Sector filter passed to the Nasdaq API (e.g. technology)",
    )
    parser.add_argument(
        "--marketcap",
        default=None,
        choices=None,
        help=f"Market-cap bucket (e.g. one of {', '.join(VALID_MARKETCAPS)})",
    )
    parser.add_argument(
        "--min-volume",
        type=float,
        default=1_000_000.0,
        help="Minimum average daily volume. Default: 1,000,000",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=5.0,
        help="Minimum latest close price. Default: 5.0",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=63,
        help="Trading days for the high-water window. Default: 63 (~3 months)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of top candidates to write. Default: 20",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="Comma-separated tickers — bypasses the Nasdaq universe pull",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print results without writing to screened_universe",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "httpx", "browser"),
        default="auto",
        help=(
            "Universe fetch transport: auto (httpx, then headless-browser "
            "fallback), httpx only, or browser only (Playwright Chromium — "
            "passes Akamai bot detection on networks that drop plain clients). "
            "Default: auto"
        ),
    )
    parser.add_argument(
        "--list-screeners",
        action="store_true",
        help="List registered screeners and exit",
    )
    return parser


def _print_report(rows: list[dict]) -> None:
    """Print a ranked console table of screening results."""
    if not rows:
        print("No candidates passed the screens.")
        return

    header = f"{'#':>3}  {'Ticker':<7} {'Score':>7}  Reason"
    print(header)
    print("-" * len(header))
    for i, row in enumerate(rows, start=1):
        print(f"{i:>3}  {row['ticker']:<7} {row['score']:>7.2f}  {row['reason']}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Process exit code (0 on success).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    args = _build_parser().parse_args(argv)

    if args.list_screeners:
        for name, module in sorted(list_screeners().items()):
            doc = (module.__doc__ or "").strip().splitlines()
            print(f"{name:<16} {doc[0] if doc else ''}")
        return 0

    options: dict[str, object] = {
        "lookback": args.lookback,
        "min_price": args.min_price,
        "min_volume": args.min_volume,
    }

    # Universe resolution: explicit tickers bypass the Nasdaq pull entirely.
    if args.tickers:
        entries = [
            UniverseEntry(ticker=t.strip().upper())
            for t in args.tickers.split(",")
            if t.strip()
        ]
        logger.info("Using %d explicit tickers (universe pull bypassed)", len(entries))
    else:
        if not args.sector and not args.marketcap:
            print(
                "error: provide --sector and/or --marketcap, or --tickers",
                file=sys.stderr,
            )
            return 2
        use_browser: bool | None = {"auto": None, "httpx": False, "browser": True}[args.transport]
        try:
            entries = fetch_universe(
                sector=args.sector,
                marketcap=args.marketcap,
                min_volume=args.min_volume,
                use_browser=use_browser,
            )
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            print(f"error: universe fetch failed — {exc}", file=sys.stderr)
            return 1

    # Price fetch + screening.
    candidates = bulk_fetch_prices(entries, storage=None)
    results = run_screener(args.screener, candidates, **options)
    top = [r for r in results if r.passed][: args.top_n]

    # Console report.
    print(f"\nScreener: {args.screener} | candidates: {len(candidates)} | passed: {sum(1 for r in results if r.passed)}")
    _print_report(
        [
            {"ticker": r.ticker, "score": r.rank_key, "reason": r.reason}
            for r in top
        ]
    )

    # Write to the trade desk contract table.
    if not args.no_write:
        storage = ScreenedUniverseStorage(settings.database.sqlite_path)
        written = storage.write_batch(top, source=f"screening:{args.screener}")
        print(f"\nWrote {written} rows to screened_universe")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())