"""Year-long portfolio-agent backtest harness — day-by-day replay.

For each trading day in [start, end]:
    1. Skip days already journaled (idempotent resume).
    2. Run the portfolio agent for the day (PIT screen → assess →
       allocate → verdict → fill at next open).
    3. Print progress (equity, positions, actions).

Run parameters are stored in ``backtest_runs`` so reports are
reproducible (overfitting-guard protocol: every parameter is logged).

Usage:
    python scripts/backtest_agent.py --start 2025-12-20 --end 2026-12-18
    python scripts/backtest_agent.py --start 2026-06-01 --end 2026-06-30 --no-llm
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.portfolio.orchestrator import PortfolioOrchestrator
from src.backtest.paper_portfolio import PaperPortfolio
from src.screening.pit_screen import screen_as_of

logger = logging.getLogger("backtest_agent")

DEFAULT_URL_A = "http://localhost:8080/v1"
DEFAULT_MODEL_A = (
    "/Users/sully/models/qwen4-35b-a3b/UD-Q4_K_M/"
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
DEFAULT_URL_B = "http://localhost:8081/v1"

try:
    from src.config import settings

    DEFAULT_MODEL_B = settings.llama_cpp.model
except Exception:  # noqa: BLE001
    DEFAULT_MODEL_B = ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Portfolio agent backtest harness")
    parser.add_argument("--start", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--end", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--db", default="data/stocks.db")
    parser.add_argument("--base-url-a", default=DEFAULT_URL_A)
    parser.add_argument("--model-a", default=DEFAULT_MODEL_A)
    parser.add_argument("--base-url-b", default=DEFAULT_URL_B)
    parser.add_argument("--model-b", default=DEFAULT_MODEL_B)
    parser.add_argument("--no-llm", action="store_true",
                        help="Deterministic-only run (all-HOLD verdicts)")
    parser.add_argument("--no-backfill", action="store_true",
                        help="Skip lazy EDGAR history backfill")
    parser.add_argument("--fresh", action="store_true",
                        help="Reset the paper portfolio before running")
    parser.add_argument("--max-days", type=int, default=None,
                        help="Stop after N trading days (smoke runs)")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def _load_calendar(db_path: str) -> list[str]:
    """Return sorted distinct trading dates from technical_data."""
    with sqlite3.connect(db_path) as conn:
        return [r[0] for r in conn.execute(
            "SELECT DISTINCT date FROM technical_data ORDER BY date"
        ).fetchall()]


def _rows_upto(db_path: str, as_of: str) -> dict[str, list[dict]]:
    """Load per-ticker OHLCV rows on or before ``as_of``."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        tickers = [r[0] for r in conn.execute(
            "SELECT DISTINCT ticker FROM technical_data ORDER BY ticker"
        ).fetchall()]
        rows_by_ticker: dict[str, list[dict]] = {}
        for ticker in tickers:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume, metadata_json "
                "FROM technical_data WHERE ticker = ? AND date <= ? "
                "ORDER BY date ASC",
                (ticker, as_of),
            ).fetchall()
            if rows:
                parsed = []
                for r in rows:
                    d = dict(r)
                    meta = d.pop("metadata_json", None)
                    d["metadata"] = json.loads(meta) if meta else {}
                    parsed.append(d)
                rows_by_ticker[ticker] = parsed
        return rows_by_ticker


def _next_day_rows(db_path: str, next_day: str,
                   tickers: list[str]) -> dict[str, list[dict]]:
    """Load one day's bars per ticker (for next-open fills)."""
    if not next_day:
        return {}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        out: dict[str, list[dict]] = {}
        for ticker in tickers:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume "
                "FROM technical_data WHERE ticker = ? AND date = ?",
                (ticker, next_day),
            ).fetchall()
            if rows:
                out[ticker] = [dict(r) for r in rows]
        return out


def _journaled_days(db_path: str) -> set[str]:
    """Return dates already present in the journal (resume support)."""
    path = Path(db_path)
    if not path.exists():
        return set()
    with sqlite3.connect(str(path)) as conn:
        try:
            rows = conn.execute(
                "SELECT date FROM portfolio_backtest_journal"
            ).fetchall()
        except sqlite3.OperationalError:
            return set()
    return {r[0] for r in rows}


def _record_run_params(db_path: str, args: argparse.Namespace, days: list[str]) -> None:
    """Store run metadata for reproducibility (overfitting-guard protocol)."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS backtest_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT, params_json TEXT, n_days INTEGER
            )
            """
        )
        conn.execute(
            "INSERT INTO backtest_runs (started_at, params_json, n_days) "
            "VALUES (?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(vars(args), default=str),
                len(days),
            ),
        )
        conn.commit()


def preflight(url: str, name: str) -> None:
    """Verify a llama-server is reachable.

    Args:
        url: Server base URL.
        name: Human-readable label.

    Raises:
        SystemExit: When unreachable.
    """
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=5) as resp:
            json.load(resp)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {name} not reachable at {url} ({e}).", file=sys.stderr)
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    """Run the year-long harness.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.no_llm:
        preflight(args.base_url_a, "Server A (Qwen4-35B)")
        preflight(args.base_url_b, "Server B (Qwen2.5-7B)")

    calendar = _load_calendar(args.db)
    days = [d for d in calendar if args.start <= d <= args.end]
    if not days:
        print(f"ERROR: no trading days in [{args.start}, {args.end}]", file=sys.stderr)
        sys.exit(1)
    if args.max_days:
        days = days[: args.max_days]

    if args.fresh:
        # Reset persisted portfolio state (journal is kept for audit).
        portfolio = PaperPortfolio(db_path=args.db)
        with sqlite3.connect(args.db) as conn:
            conn.execute("DELETE FROM portfolio_state WHERE key = 'portfolio'")
            conn.commit()
    else:
        portfolio = PaperPortfolio.load(db_path=args.db)

    _record_run_params(args.db, args, days)

    orchestrator = PortfolioOrchestrator(
        portfolio=portfolio,
        db_path=args.db,
        base_url_a="" if args.no_llm else args.base_url_a,
        model_name_a="" if args.no_llm else args.model_a,
        base_url_b="" if args.no_llm else args.base_url_b,
        model_name_b="" if args.no_llm else args.model_b,
        lazy_backfill=not args.no_backfill,
    )

    journaled = _journaled_days(args.db)
    ran = skipped = 0

    for i, day in enumerate(days):
        if day in journaled:
            skipped += 1
            continue

        # History window: everything up to the day before this one is
        # already cached in rows_by_ticker per day; recompute per day so
        # the screen and sensors never see future bars.
        rows_by_ticker = _rows_upto(args.db, day)
        if not rows_by_ticker:
            logger.warning("No data for %s — skipping", day)
            continue

        candidates = screen_as_of(day, db_path=args.db)

        next_day = days[i + 1] if i + 1 < len(days) else None
        next_rows = _next_day_rows(args.db, next_day, list(rows_by_ticker))

        result = orchestrator.run_day(day, rows_by_ticker, candidates,
                                      next_day_rows=next_rows)
        ran += 1

        actions = ""
        if result.verdict:
            acted = [
                f"{t}:{a.action}" for t, a in sorted(result.verdict.actions.items())
                if a.action != "HOLD"
            ]
            actions = ", ".join(acted) if acted else "all HOLD"
        flag = " ⚠️RISK-OFF" if result.risk_off_triggered else ""
        print(f"[{day}] equity=${result.equity:,.0f} "
              f"pos={len(portfolio.positions)} "
              f"cands={len(candidates)} {actions}{flag}")

    print(f"\nDone: {ran} days run, {skipped} skipped (already journaled).")
    print(f"Final equity: ${portfolio.equity():,.0f} | "
          f"cash: ${portfolio.cash:,.0f} | positions: {len(portfolio.positions)}")


if __name__ == "__main__":
    main()