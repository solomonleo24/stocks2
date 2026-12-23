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
import csv
import dataclasses
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from src.config import settings

from .base import list_screeners, run_screener
from .fetch import bulk_fetch_prices
from .models import UniverseEntry
from .storage import ScreenedUniverseStorage
from .universe import VALID_MARKETCAPS, fetch_universe, filter_common_equity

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
        help=(
            "Market-cap bucket(s), comma-separated for several "
            f"(e.g. small,mid — one of {', '.join(VALID_MARKETCAPS)})"
        ),
    )
    parser.add_argument(
        "--option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override a screener option (repeatable), e.g. "
            "--option buy_rsi=20 --option min_price=1. Keys must be fields "
            "of the screener's Options class; unknown keys are an error. "
            "See each screeners' options dataclass in src/screening/screeners/."
        ),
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
        "--no-universe-cache",
        action="store_true",
        help=(
            "Bypass the same-day universe cache and force a live Nasdaq "
            "screener API pull. Default: serve/store today's universe cache "
            "(data/universe_cache.json)."
        ),
    )
    parser.add_argument(
        "--save",
        default=None,
        help=(
            "Write the top candidates to a file instead of the database "
            "(.csv or .json by extension, e.g. data/screens/drawdown_3m.csv)"
        ),
    )
    parser.add_argument(
        "--list-screeners",
        action="store_true",
        help="List registered screeners and exit",
    )
    return parser


def _coerce_option(raw: str) -> object:
    """Coerce a --option value to int, float, bool, or string.

    Args:
        raw: Raw right-hand side of KEY=VALUE.

    Returns:
        Typed value (``True``/``False`` for bool-ish spellings).
    """
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            continue
    return raw


def save_results(rows: list[dict], path: str, screener: str) -> int:
    """Write screening rows to a CSV or JSON file.

    Args:
        rows: Ranked passing rows (``ticker``, ``score``, ``reason`` keys).
        path: Output path; ``.json`` writes JSON, anything else CSV.
        screener: Screener name recorded on every row.

    Returns:
        Number of rows written.

    Raises:
        ValueError: If the file extension is not .csv or .json.
    """
    suffix = Path(path).suffix.lower()
    run_date = datetime.now(timezone.utc).date().isoformat()
    records = [
        {"date": run_date, "screener": screener, **row} for row in rows
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".json":
        Path(path).write_text(json.dumps(records, indent=2) + "\n")
    elif suffix == ".csv":
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["date", "screener", "ticker", "score", "reason"])
            writer.writeheader()
            writer.writerows(records)
    else:
        raise ValueError(f"--save must end in .csv or .json (got {suffix or path!r})")
    return len(records)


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

    # Per-screener option overrides (--option key=value, repeatable).
    from .base import get_screener

    options_class = getattr(get_screener(args.screener), "OptionsClass", None)
    declared = (
        {f.name for f in dataclasses.fields(options_class)}
        if options_class is not None and dataclasses.is_dataclass(options_class)
        else None
    )
    for item in args.option:
        if "=" not in item:
            print(f"error: --option expects KEY=VALUE (got {item!r})", file=sys.stderr)
            return 2
        key, _, raw = item.partition("=")
        key = key.strip()
        if declared is not None and key not in declared:
            print(
                f"error: {args.screener} has no option {key!r} "
                f"(declared: {', '.join(sorted(declared))})",
                file=sys.stderr,
            )
            return 2
        options[key] = _coerce_option(raw)

    # Multi-bucket universe: --marketcap small,mid pulls each bucket and
    # merges (deduped). Single bucket behaves exactly as before.
    buckets = (
        [b.strip() for b in args.marketcap.split(",") if b.strip()]
        if args.marketcap else []
    )

    # Universe resolution: explicit tickers bypass the Nasdaq pull entirely.
    if args.tickers:
        entries = [
            UniverseEntry(ticker=t.strip().upper())
            for t in args.tickers.split(",")
            if t.strip()
        ]
        logger.info("Using %d explicit tickers (universe pull bypassed)", len(entries))
    else:
        if not args.sector and not buckets:
            print(
                "error: provide --sector and/or --marketcap, or --tickers",
                file=sys.stderr,
            )
            return 2
        use_browser: bool | None = {"auto": None, "httpx": False, "browser": True}[args.transport]
        merged: dict[str, UniverseEntry] = {}
        for bucket in buckets or [None]:
            try:
                for entry in fetch_universe(
                    sector=args.sector,
                    marketcap=bucket,
                    min_volume=args.min_volume,
                    use_browser=use_browser,
                    use_cache=not args.no_universe_cache,
                ):
                    merged.setdefault(entry.ticker, entry)
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                print(f"error: universe fetch failed — {exc}", file=sys.stderr)
                return 1
        entries = filter_common_equity(list(merged.values()))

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

    rows = [
        {"ticker": r.ticker, "score": r.rank_key, "reason": r.reason}
        for r in top
    ]

    # Output: file (--save) or the trade desk contract table.
    if args.save:
        try:
            written = save_results(rows, args.save, args.screener)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"\nSaved {written} rows to {args.save}")
    elif not args.no_write:
        storage = ScreenedUniverseStorage(settings.database.sqlite_path)
        written = storage.write_batch(top, source=f"screening:{args.screener}")
        print(f"\nWrote {written} rows to screened_universe")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())