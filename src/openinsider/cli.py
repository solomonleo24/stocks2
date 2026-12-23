"""CLI: query recent insider purchases from openinsider.com.

Usage:
    python -m src.openinsider.cli FBNC                  # purchases, last 90d
    python -m src.openinsider.cli FBNC MSFT --days 365
    python -m src.openinsider.cli FBNC --days 365 --limit 20
    python -m src.openinsider.cli --latest              # market-wide
    python -m src.openinsider.cli FBNC --json           # machine-readable
    python -m src.openinsider.cli FBNC --all            # skip date filter
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, timedelta

from rich.console import Console
from rich.table import Table

from .models import InsiderTrade, parse_trade
from .scraper import fetch_latest_purchases, fetch_trades

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.openinsider.cli",
        description="Print recent insider purchases for tickers "
        "(openinsider.com).",
    )
    parser.add_argument(
        "tickers", nargs="*",
        help="Ticker symbols to query (omit with --latest)",
    )
    parser.add_argument(
        "--latest", action="store_true",
        help="Show market-wide recent purchases (ignores tickers)",
    )
    parser.add_argument(
        "--days", type=int, default=90,
        help="Lookback window in days by trade date (default 90)",
    )
    parser.add_argument(
        "--all", action="store_true", dest="all_time",
        help="Skip the date filter (show all fetched history)",
    )
    parser.add_argument(
        "--limit", type=int, default=25,
        help="Max rows to print per ticker/feed (default 25)",
    )
    parser.add_argument(
        "--json", action="store_true", dest="as_json",
        help="Output JSON instead of a table",
    )
    return parser.parse_args(argv)


def _to_trades(raw_rows: list[dict[str, str]]) -> list[InsiderTrade]:
    """Convert raw table rows to InsiderTrade models, dropping bad rows.

    Args:
        raw_rows: Keyed-cell dicts from the scraper.

    Returns:
        List of successfully parsed trades.
    """
    trades: list[InsiderTrade] = []
    for row in raw_rows:
        trade = parse_trade(row)
        if trade is not None:
            trades.append(trade)
    return trades


def _filter_and_sort(
    trades: list[InsiderTrade], cutoff: date | None, limit: int
) -> list[InsiderTrade]:
    """Filter by trade date cutoff and sort newest first.

    Args:
        trades: Parsed trades.
        cutoff: Keep trades on/after this date (None = no filter). Rows
            without a trade date are kept when cutoff is None, dropped
            otherwise.
        limit: Max trades to return.

    Returns:
        Filtered, sorted, truncated list.
    """
    if cutoff is not None:
        trades = [
            t for t in trades if t.trade_date is not None and t.trade_date >= cutoff
        ]
    trades.sort(key=lambda t: t.trade_date or date.min, reverse=True)
    return trades[:limit]


def _print_table(trades: list[InsiderTrade], title: str, as_json: bool) -> None:
    """Print trades as a rich table or JSON.

    Args:
        trades: Trades to display.
        title: Title for the table.
        as_json: Emit JSON instead of a table.
    """
    if as_json:
        payload = [
            t.model_dump(mode="json") | {"trade_date": str(t.trade_date or "")}
            for t in trades
        ]
        print(json.dumps(payload, indent=2))
        return

    table = Table(title=title)
    for col in ("Trade Date", "Ticker", "Insider", "Title", "Price",
                "Qty", "Owned", "ΔOwn %", "Value $"):
        table.add_column(col)
    for t in trades:
        table.add_row(
            str(t.trade_date or "?"),
            t.ticker,
            t.insider_name,
            t.title,
            f"${t.price:,.2f}" if t.price is not None else "",
            f"{t.quantity:+,}" if t.quantity is not None else "",
            f"{t.owned_after:,}" if t.owned_after is not None else "",
            f"{t.own_chg_pct:+.0f}%" if t.own_chg_pct is not None else "",
            f"${t.value:,.0f}" if t.value is not None else "",
        )
    if not trades:
        print(f"{title}: no purchases found in range.")
        return
    Console().print(table)


def main(argv: list[str] | None = None) -> int:
    """Run the OpenInsider CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code (0 ok, 1 on error, 2 when nothing found).
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    if not args.tickers and not args.latest:
        print("ERROR: provide at least one ticker or --latest", file=sys.stderr)
        return 1

    cutoff = None if args.all_time else date.today() - timedelta(days=args.days)

    found_any = False
    if args.latest:
        try:
            trades = _to_trades(fetch_latest_purchases())
        except Exception as exc:  # noqa: BLE001 — CLI boundary
            print(f"ERROR: failed to fetch latest purchases: {exc}",
                  file=sys.stderr)
            return 1
        found_any = bool(trades)
        _print_table(
            _filter_and_sort(trades, cutoff, args.limit),
            "Latest Insider Purchases (openinsider.com)",
            args.as_json,
        )
        return 0 if found_any else 2

    for ticker in args.tickers:
        try:
            raw = fetch_trades(ticker)
        except Exception as exc:  # noqa: BLE001 — CLI boundary
            print(f"ERROR: failed to fetch {ticker}: {exc}", file=sys.stderr)
            continue
        trades = _to_trades(raw)
        found_any = found_any or bool(trades)
        _print_table(
            _filter_and_sort(trades, cutoff, args.limit),
            f"{ticker.upper()} — Insider Purchases (openinsider.com)",
            args.as_json,
        )
    return 0 if found_any else 2


if __name__ == "__main__":
    sys.exit(main())