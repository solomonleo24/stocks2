"""CLI entry point for the Verdict Workflow.

Usage:
    python -m src.agents.verdict --tickers AAPL MCD ADBE
    python -m src.agents.verdict --portfolio
    python -m src.agents.verdict --tickers AAPL --debug

Runs the compressed flow (technical → fundamental → news → verdict →
output) on the local 7B server and writes a markdown report to
``src/agents/verdict/reports/``.

Advisory only — no auto-trading (AGENTS.md).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from .nodes import DEFAULT_MODEL
from .workflow import build_workflow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.agents.verdict",
        description="Verdict Workflow — INVEST / DISTRESSED / WATCH per ticker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.agents.verdict --tickers AAPL MCD ADBE
  python -m src.agents.verdict --portfolio
  python -m src.agents.verdict --tickers AAPL --debug
        """,
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        help="Ticker symbols to analyze (e.g. AAPL MCD ADBE)",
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
        help="LLM server URL (default: http://localhost:8081/v1, 7B)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name/path (default: Qwen2.5-7B GGUF path)",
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
    """Run the verdict workflow.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger("verdict")

    # Resolve tickers
    tickers = args.tickers if args.tickers else []
    if args.portfolio and not tickers:
        tickers = load_portfolio_tickers(args.db)
        if not tickers:
            logger.error("No tickers found — use --tickers or --portfolio")
            sys.exit(1)

    if not tickers:
        logger.error("No tickers specified — use --tickers AAPL MCD or --portfolio")
        sys.exit(1)

    logger.info("Analyzing tickers: %s", ", ".join(tickers))

    try:
        graph = build_workflow()
    except Exception as e:
        logger.error("Failed to build workflow: %s", e)
        sys.exit(1)

    initial_state: dict = {
        "date": date.today().isoformat(),
        "tickers": [t.upper() for t in tickers],
        "technical": {},
        "fundamentals": {},
        "news": {},
        "verdicts": {},
        "base_url": args.base_url,
        "model_name": args.model or DEFAULT_MODEL,
        "sqlite_path": args.db,
        "errors": [],
    }

    print(f"\nRunning verdict analysis for: {', '.join(initial_state['tickers'])}")
    print(f"Date: {initial_state['date']}\n")

    try:
        graph.invoke(initial_state)
    except Exception as e:
        logger.error("Workflow failed: %s", e, exc_info=True)
        sys.exit(1)

    logger.info(
        "Analysis complete. Check %s/reports/ for the full report",
        Path(__file__).parent,
    )


if __name__ == "__main__":
    main()