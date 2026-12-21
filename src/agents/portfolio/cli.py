"""CLI: single-day live/replay run of the portfolio agent.

Runs ONE day through the full loop (PIT screen → assess → allocate →
verdict → fill) against cached data. Useful for smoke tests before the
year-long harness run.

Usage:
    python -m src.agents.portfolio --as-of 2026-06-15
    python -m src.agents.portfolio --as-of 2026-06-15 --no-llm  # deterministic only

Requires both llama-servers running for LLM decisions (scripts/start_servers.sh);
``--no-llm`` runs the loop with all-HOLD fallbacks (plumbing check only).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from datetime import datetime, timezone

from src.backtest.paper_portfolio import PaperPortfolio
from src.screening.pit_screen import screen_as_of
from src.ingest.technical_storage import TechnicalStorage

from .orchestrator import PortfolioOrchestrator

logger = logging.getLogger("portfolio_agent")

DEFAULT_URL_A = "http://localhost:8080/v1"
DEFAULT_MODEL_A = (
    "/Users/sully/models/qwen4-35b-a3b/UD-Q4_K_M/"
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
DEFAULT_URL_B = "http://localhost:8081/v1"

try:
    from src.config import settings

    DEFAULT_MODEL_B = settings.llama_cpp.model
except Exception:  # noqa: BLE001 — config may be absent in odd environments
    DEFAULT_MODEL_B = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Portfolio agent — single-day replay run",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--as-of", required=True, metavar="YYYY-MM-DD",
                        help="Point-in-time date to run")
    parser.add_argument("--db", default="data/stocks.db",
                        help="SQLite database path (default data/stocks.db)")
    parser.add_argument("--base-url-a", default=DEFAULT_URL_A)
    parser.add_argument("--model-a", default=DEFAULT_MODEL_A)
    parser.add_argument("--base-url-b", default=DEFAULT_URL_B)
    parser.add_argument("--model-b", default=DEFAULT_MODEL_B)
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM calls (deterministic plumbing check)")
    parser.add_argument("--no-backfill", action="store_true",
                        help="Skip lazy EDGAR history backfill")
    parser.add_argument("--fresh", action="store_true",
                        help="Start a fresh paper portfolio (ignore persisted state)")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def preflight_server(url: str, name: str) -> None:
    """Verify a llama-server is reachable.

    Args:
        url: Server base URL.
        name: Human-readable label.

    Raises:
        SystemExit: When the server does not answer.
    """
    models_url = url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(models_url, timeout=5) as resp:
            json.load(resp)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {name} not reachable at {url} ({e}).", file=sys.stderr)
        sys.exit(1)


def _trading_days(db_path: str, as_of: str) -> tuple[list[str], dict]:
    """Load trading-day calendar and rows-by-ticker from technical_data.

    Args:
        db_path: SQLite path.
        as_of: The day to run.

    Returns:
        (sorted trading days ≤ as_of's calendar, rows_by_ticker for the
        calendar up to and including as_of).
    """
    import sqlite3

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_data ORDER BY date"
    ).fetchall()]
    tickers = [r[0] for r in conn.execute(
        "SELECT DISTINCT ticker FROM technical_data ORDER BY ticker"
    ).fetchall()]

    rows_by_ticker: dict[str, list[dict]] = {}
    for ticker in tickers:
        rows = conn.execute(
            "SELECT date, open, high, low, close, volume FROM technical_data "
            "WHERE ticker = ? AND date <= ? ORDER BY date ASC",
            (ticker, as_of),
        ).fetchall()
        if rows:
            rows_by_ticker[ticker] = [dict(r) for r in rows]
    conn.close()
    return days, rows_by_ticker


def main(argv: list[str] | None = None) -> None:
    """Run the single-day portfolio agent.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    base_url_a = "" if args.no_llm else args.base_url_a
    base_url_b = "" if args.no_llm else args.base_url_b
    if not args.no_llm:
        preflight_server(args.base_url_a, "Server A (Qwen4-35B)")
        preflight_server(args.base_url_b, "Server B (Qwen2.5-7B)")

    days, rows_by_ticker = _trading_days(args.db, args.as_of)
    if not rows_by_ticker:
        print(f"ERROR: no technical_data on or before {args.as_of}", file=sys.stderr)
        sys.exit(1)

    # Next trading day (for order fills); None when as_of is the last day.
    idx = days.index(args.as_of) if args.as_of in days else -1
    next_day_rows: dict[str, list[dict]] = {}
    if 0 <= idx < len(days) - 1:
        next_day = days[idx + 1]
        import sqlite3

        conn = sqlite3.connect(args.db)
        conn.row_factory = sqlite3.Row
        for ticker in rows_by_ticker:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM technical_data "
                "WHERE ticker = ? AND date = ?",
                (ticker, next_day),
            ).fetchall()
            if rows:
                next_day_rows[ticker] = [dict(r) for r in rows]
        conn.close()

    portfolio = (
        PaperPortfolio(db_path=args.db) if args.fresh
        else PaperPortfolio.load(db_path=args.db)
    )

    candidates = screen_as_of(args.as_of, db_path=args.db)
    logger.info("PIT screen %s: %d candidates", args.as_of, len(candidates))

    orchestrator = PortfolioOrchestrator(
        portfolio=portfolio,
        db_path=args.db,
        base_url_a=base_url_a,
        model_name_a="" if args.no_llm else args.model_a,
        base_url_b=base_url_b,
        model_name_b="" if args.no_llm else args.model_b,
        lazy_backfill=not args.no_backfill,
    )

    result = orchestrator.run_day(
        args.as_of, rows_by_ticker, candidates, next_day_rows=next_day_rows,
    )

    print(f"\n{'=' * 60}")
    print(f"PORTFOLIO AGENT — {args.as_of}" + (" (no-LLM)" if args.no_llm else ""))
    print(f"{'=' * 60}")
    print(f"  ran: {result.ran} | risk-off: {result.risk_off_triggered}")
    print(f"  equity: ${result.equity:,.0f} | positions: {len(portfolio.positions)}")
    if result.verdict:
        for t, a in sorted(result.verdict.actions.items()):
            print(f"  {t}: {a.action} (size {a.size_pct:.2f}%, conv {a.conviction:.0%})")
    if result.fills:
        for f in result.fills:
            print(f"  fill: {f.side} {f.shares} × {f.ticker} @ ${f.price:.2f}")
    print(f"  report: {result.report_path}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()