"""CLI entry point for the Trade Desk Workflow.

Usage:
    python -m src.agents.trade_desk                       # latest screened batch
    python -m src.agents.trade_desk --tickers MCD ADBE   # explicit tickers
    python -m src.agents.trade_desk --as-of 2026-07-10   # replay mode

Requires both llama-servers running (scripts/start_servers.sh):
    Server A :8080 — Qwen4-35B (reason)
    Server B :8081 — Qwen2.5-7B (decline-cause + final verdict/brief)

Advisory only — no auto-trading (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.request
from datetime import date

from .state import Candidate
from .workflow import build_workflow
from src.config import settings
from src.screening.storage import ScreenedUniverseStorage
from src.signals import sensors

logger = logging.getLogger("trade_desk")

# Server defaults (see scripts/start_servers.sh).
DEFAULT_URL_A = "http://localhost:8080/v1"
DEFAULT_MODEL_A = (
    "/Users/sully/models/qwen4-35b-a3b/UD-Q4_K_M/"
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
DEFAULT_URL_B = "http://localhost:8081/v1"
DEFAULT_MODEL_B = (
    "/Users/sully/models/qwen2.5-7b/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Trade Desk Workflow — signal-consuming decision workflow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.agents.trade_desk
  python -m src.agents.trade_desk --tickers MCD ADBE
  python -m src.agents.trade_desk --tickers MCD --as-of 2026-07-10
        """,
    )
    parser.add_argument(
        "--tickers", nargs="+",
        help="Ticker symbols (default: latest screened_universe batch)",
    )
    parser.add_argument(
        "--as-of", default=None, metavar="YYYY-MM-DD",
        help="Replay cutoff date — price windows filtered ≤ this date; "
             "fundamentals become advisory",
    )
    parser.add_argument(
        "--sensors", nargs="+", default=None, metavar="SENSOR_ID",
        help=f"Enabled sensors (default: {sensors.DEFAULT_SENSORS}; "
             f"available: {sensors.list_ids()})",
    )
    parser.add_argument(
        "--base-url-a", default=DEFAULT_URL_A,
        help=f"Server A URL for the reason node (default: {DEFAULT_URL_A})",
    )
    parser.add_argument(
        "--model-a", default=DEFAULT_MODEL_A,
        help="Server A model name (full GGUF path)",
    )
    parser.add_argument(
        "--base-url-b", default=DEFAULT_URL_B,
        help=f"Server B URL for decline-cause + verdict (default: {DEFAULT_URL_B})",
    )
    parser.add_argument(
        "--model-b", default=DEFAULT_MODEL_B,
        help="Server B model name (default: Qwen2.5-7B GGUF path)",
    )
    parser.add_argument(
        "--db", default="data/stocks.db",
        help="SQLite database path (default: data/stocks.db)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable debug logging",
    )
    return parser.parse_args(argv)


def preflight_server(url: str, name: str) -> None:
    """Verify a llama-server is reachable at ``url``.

    Args:
        url: Server base URL (…/v1).
        name: Human-readable server label for the error message.

    Raises:
        SystemExit: If the server does not answer GET /models.
    """
    models_url = url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(models_url, timeout=5) as resp:
            json.load(resp)
    except Exception as e:  # noqa: BLE001 — connection errors vary
        print(
            f"ERROR: {name} not reachable at {url} ({e}).\n"
            "Start the servers with scripts/start_servers.sh (A=:8080, B=:8081).",
            file=sys.stderr,
        )
        sys.exit(1)


def resolve_candidates(
    tickers: list[str] | None,
    db_path: str,
) -> dict[str, Candidate]:
    """Resolve the candidate set with screening provenance.

    ``--tickers`` wins; otherwise the latest ``screened_universe`` batch
    is read. Empty input is an error.

    Args:
        tickers: Explicit tickers from the CLI, or None.
        db_path: SQLite database path.

    Returns:
        Ticker → Candidate mapping.

    Raises:
        SystemExit: If no candidates can be resolved.
    """
    if tickers:
        return {
            t.upper(): Candidate(
                ticker=t.upper(),
                screening_reason="explicit --tickers",
                source="cli",
            )
            for t in tickers
        }

    storage = ScreenedUniverseStorage(db_path)
    rows = storage.get_latest()
    if not rows:
        print(
            "ERROR: screened_universe is empty — run the screener "
            "(python -m src.screening) or pass --tickers.",
            file=sys.stderr,
        )
        sys.exit(1)

    return {
        row["ticker"].upper(): Candidate(
            ticker=row["ticker"].upper(),
            screening_reason=row.get("reason") or "",
            source=row.get("source") or "screened_universe",
            screen_score=float(row.get("score") or 0.0),
        )
        for row in rows
    }


def main(argv: list[str] | None = None) -> None:
    """Run the trade desk workflow.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Validate sensor ids before doing any work.
    sensor_ids = args.sensors or sensors.DEFAULT_SENSORS
    try:
        for sid in sensor_ids:
            sensors.get(sid)
    except KeyError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Preflight both servers.
    preflight_server(args.base_url_a, "Server A (Qwen4-35B)")
    preflight_server(args.base_url_b, "Server B (Qwen2.5-7B)")

    candidates = resolve_candidates(args.tickers, args.db)
    tickers = list(candidates)
    logger.info("Candidates: %s", ", ".join(tickers))

    graph = build_workflow()
    initial_state: dict = {
        "run_date": date.today().isoformat(),
        "as_of": args.as_of,
        "tickers": tickers,
        "candidates": candidates,
        "windows": {},
        "snapshots": {},
        "fundamentals": {},
        "quant_cases": {},
        "reasoning": {},
        "verdicts": {},
        "base_url_a": args.base_url_a,
        "model_name_a": args.model_a,
        "base_url_b": args.base_url_b,
        "model_name_b": args.model_b,
        "db_path": args.db,
        "sensors": sensor_ids,
        "replay": bool(args.as_of),
        "errors": [],
    }

    try:
        graph.invoke(initial_state)
    except Exception as e:
        logger.error("Workflow failed: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()