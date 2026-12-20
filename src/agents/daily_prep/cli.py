"""CLI entry point for the Daily Pre-Market Analysis Workflow.

Usage:
    python -m src.agents.daily_prep.cli --tickers AAPL MSFT GOOGL
    python -m src.agents.daily_prep.cli --tickers AAPL --debug
    python -m src.agents.daily_prep.cli --portfolio                # load from SQLite

Starts servers, runs the workflow, prints summary, saves report.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from .workflow import build_workflow
from src.config import settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Daily Pre-Market Analysis Workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.agents.daily_prep.cli --tickers AAPL MSFT GOOGL
  python -m src.agents.daily_prep.cli --tickers AAPL --debug
  python -m src.agents.daily_prep.cli --portfolio
        """,
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Ticker symbols to analyze (e.g. AAPL MSFT GOOGL)",
    )
    parser.add_argument(
        "--portfolio",
        action="store_true",
        help="Load tickers from SQLite portfolio table",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8081/v1",
        help="LLM server URL (default: http://localhost:8081/v1)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name/path (overrides config)",
    )
    parser.add_argument(
        "--db",
        default="data/stocks.db",
        help="SQLite database path (default: data/stocks.db)",
    )

    return parser.parse_args(argv)


def load_portfolio_tickers(db_path: str) -> list[str]:
    """Load tickers from SQLite portfolio table.

    Args:
        db_path: Path to SQLite database.

    Returns:
        List of ticker symbols.
    """
    import sqlite3

    db = Path(db_path)
    if not db.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return []

    with sqlite3.connect(str(db)) as conn:
        # Try portfolio table first, then watchlist, then tickers
        for table in ["portfolio", "watchlist", "tickers"]:
            try:
                rows = conn.execute(
                    f"SELECT ticker FROM {table} WHERE active = 1 ORDER BY ticker"
                ).fetchall()
                if rows:
                    return [r[0].upper() for r in rows]
            except sqlite3.OperationalError:
                continue

    return []


def main(argv: list[str] | None = None) -> None:
    """Run the daily prep workflow.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    # Set up logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger("daily_prep")

    # Resolve tickers
    tickers = args.tickers if args.tickers else []
    if args.portfolio and not tickers:
        tickers = load_portfolio_tickers(args.db)
        if not tickers:
            logger.error("No tickers found — use --tickers or --portfolio")
            sys.exit(1)

    if not tickers:
        logger.error("No tickers specified — use --tickers AAPL MSFT or --portfolio")
        sys.exit(1)

    logger.info("Analyzing tickers: %s", ", ".join(tickers))

    # Build workflow
    try:
        graph = build_workflow()
    except Exception as e:
        logger.error("Failed to build workflow: %s", e)
        sys.exit(1)

    # Prepare initial state
    initial_state: dict = {
        "date": date.today().isoformat(),
        "tickers": [t.upper() for t in tickers],
        "technical": {},
        "fundamentals": {},
        "news_sentiment": {},
        "synthesis": {},
        "verdict": {},
        "base_url_b": args.base_url,
        "model_name_b": args.model or settings.llama_cpp.model,
        "errors": [],  # list of (ticker, msg) tuples, merged via operator.add
    }

    if args.db:
        initial_state["sqlite_path"] = args.db

    # Run workflow
    print(f"\nStarting daily pre-market analysis for: {', '.join(initial_state['tickers'])}")
    print(f"Date: {initial_state['date']}\n")

    try:
        result = graph.invoke(initial_state)
    except Exception as e:
        logger.error("Workflow failed: %s", e, exc_info=True)
        sys.exit(1)

    # Summary already printed by output_node
    tickers_str = "_".join(tickers)
    logger.info("Analysis complete. Check %s/%s_%s.md for full report", Path(__file__).parent, tickers_str, initial_state['date'])


if __name__ == "__main__":
    main()
