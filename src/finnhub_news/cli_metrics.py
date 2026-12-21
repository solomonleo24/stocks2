"""CLI: real-time secondary market data from finnhub (quote + metrics).

Intraday exploration tool for the main agent: live quote, company basic
financials (P/E, market cap, margins, beta, 52w range), recommendation
trends, and the earnings calendar for a ticker.

Usage:
    python -m src.finnhub_news.cli_metrics AAPL
    python -m src.finnhub_news.cli_metrics AAPL --quote --recommendations
    python -m src.finnhub_news.cli_metrics AAPL MSFT --fields peBasic,marketCapitalization
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .tools import _get_finnhub_client


def _print_json(label: str, data: object) -> None:
    """Pretty-print a labeled JSON block.

    Args:
        label: Section header.
        data: JSON-serializable payload.
    """
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
    print(json.dumps(data, indent=2, default=str))


def fetch_ticker_data(
    ticker: str,
    client: "object",
    want_quote: bool = True,
    want_metrics: bool = True,
    want_recommendations: bool = False,
    want_earnings: bool = False,
    fields: Optional[list[str]] = None,
) -> None:
    """Fetch and print finnhub secondary data for one ticker.

    Args:
        ticker: Stock ticker symbol.
        client: finnhub.Client instance.
        want_quote: Print the live quote block.
        want_metrics: Print company basic financials (or --fields subset).
        want_recommendations: Print recommendation trends.
        want_earnings: Print the earnings calendar for the ticker.
        fields: Optional subset of metric fields to print.
    """
    ticker = ticker.upper()

    if want_quote:
        try:
            quote = client.quote(ticker)
            _print_json(f"{ticker} — live quote", quote)
        except Exception as e:  # noqa: BLE001 — API errors vary
            print(f"{ticker} quote failed: {e}", file=sys.stderr)

    if want_metrics:
        try:
            metrics = client.company_basic_financials(ticker, "all")
            data = metrics.get("metric", {}) if isinstance(metrics, dict) else {}
            if fields:
                data = {k: v for k, v in data.items() if k in set(fields)}
            _print_json(f"{ticker} — basic financials / metrics", data)
        except Exception as e:  # noqa: BLE001
            print(f"{ticker} metrics failed: {e}", file=sys.stderr)

    if want_recommendations:
        try:
            recs = client.recommendation_trends(ticker)
            _print_json(f"{ticker} — recommendation trends", recs)
        except Exception as e:  # noqa: BLE001
            print(f"{ticker} recommendations failed: {e}", file=sys.stderr)

    if want_earnings:
        try:
            from datetime import date, timedelta

            cal = client.earnings_calendar(
                _from=date.today() - timedelta(days=30),
                to=date.today() + timedelta(days=60),
                symbol=ticker,
            )
            _print_json(f"{ticker} — earnings calendar", cal)
        except Exception as e:  # noqa: BLE001
            print(f"{ticker} earnings calendar failed: {e}", file=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.finnhub_news.cli_metrics",
        description="Real-time secondary market data from finnhub.",
    )
    parser.add_argument("tickers", nargs="+", help="Ticker symbols")
    parser.add_argument("--quote", action="store_true", default=True,
                        help="Print live quote (default: on)")
    parser.add_argument("--no-quote", dest="quote", action="store_false",
                        help="Skip the live quote")
    parser.add_argument("--no-metrics", dest="metrics", action="store_false",
                        help="Skip basic financials/metrics")
    parser.add_argument("--recommendations", action="store_true",
                        help="Also print analyst recommendation trends")
    parser.add_argument("--earnings", action="store_true",
                        help="Also print the earnings calendar")
    parser.add_argument("--fields", default=None,
                        help="Comma-separated subset of metric fields "
                             "(e.g. peBasic,marketCapitalization,beta)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the metrics CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    client = _get_finnhub_client()
    if client is None:
        print("ERROR: finnhub client unavailable — set FINNHUB_API_KEY in .env",
              file=sys.stderr)
        sys.exit(1)

    fields = [f.strip() for f in args.fields.split(",")] if args.fields else None

    for ticker in args.tickers:
        fetch_ticker_data(
            ticker, client,
            want_quote=args.quote,
            want_metrics=args.metrics,
            want_recommendations=args.recommendations,
            want_earnings=args.earnings,
            fields=fields,
        )


if __name__ == "__main__":
    main()