"""Point-in-time (PIT) screening from cached technical data.

Builds per-ticker price windows from ``technical_data`` rows on or before
an ``as_of`` date, runs the ``drawdown_3m`` screener over the 34-ticker
cached universe, and (optionally) writes passers to ``screened_universe``
with ``screened_at=as_of`` — the backtest-faithful "field" screen with no
lookahead from today's universe.

Usage:
    python -m src.screening.pit_screen --as-of 2026-03-15
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Optional

from .models import Candidate, PriceWindow, ScreenResult, UniverseEntry
from .screeners import drawdown_3m
from .storage import ScreenedUniverseStorage

logger = logging.getLogger(__name__)

SOURCE = "pit:drawdown_3m"


def universe_tickers(db_path: str = "data/stocks.db") -> list[str]:
    """Return every ticker with cached OHLCV data.

    Args:
        db_path: SQLite database path.

    Returns:
        Sorted list of tickers, or an empty list when the DB is missing.
    """
    path = Path(db_path)
    if not path.exists():
        logger.warning("Database %s does not exist", db_path)
        return []
    with sqlite3.connect(str(path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT ticker FROM technical_data ORDER BY ticker"
        ).fetchall()
    return [r[0] for r in rows]


def build_candidates(as_of: str, db_path: str = "data/stocks.db") -> dict[str, Candidate]:
    """Build screening candidates from cached rows on or before ``as_of``.

    Args:
        as_of: Point-in-time cutoff date (YYYY-MM-DD).
        db_path: SQLite database path.

    Returns:
        Ticker → Candidate mapping (tickers without rows ≤ as_of are
        omitted).
    """
    path = Path(db_path)
    if not path.exists():
        return {}

    candidates: dict[str, Candidate] = {}
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        tickers = universe_tickers(db_path)
        for ticker in tickers:
            rows = conn.execute(
                """
                SELECT date, open, high, low, close, volume
                FROM technical_data
                WHERE ticker = ? AND date <= ?
                ORDER BY date ASC
                """,
                (ticker, as_of),
            ).fetchall()
            if not rows:
                continue
            prices = PriceWindow(
                ticker=ticker,
                dates=[str(r["date"]) for r in rows],
                closes=[float(r["close"]) for r in rows],
                highs=[float(r["high"]) for r in rows],
                lows=[float(r["low"]) for r in rows],
                volumes=[int(r["volume"] or 0) for r in rows],
            )
            candidates[ticker] = Candidate(
                entry=UniverseEntry(ticker=ticker),
                prices=prices,
            )
    return candidates


def screen_as_of(
    as_of: str,
    db_path: str = "data/stocks.db",
    options: Optional[dict] = None,
    write: bool = False,
) -> list[ScreenResult]:
    """Run the drawdown_3m screener as of a past date.

    Args:
        as_of: Point-in-time cutoff date (YYYY-MM-DD).
        db_path: SQLite database path.
        options: Optional drawdown_3m option overrides.
        write: When True, persist passers to ``screened_universe`` with
            ``screened_at=as_of``.

    Returns:
        Passing ScreenResults ranked by drop_pct (descending). Empty when
        no ticker has data on or before ``as_of``.
    """
    candidates = build_candidates(as_of, db_path=db_path)
    if not candidates:
        logger.info("No cached data on or before %s — no candidates", as_of)
        return []

    results = drawdown_3m.screen(list(candidates.values()), **(options or {}))
    passers = [r for r in results if r.passed]
    logger.info(
        "PIT screen %s: %d/%d passed", as_of, len(passers), len(candidates),
    )

    if write:
        ScreenedUniverseStorage(db_path).write_batch(
            passers, source=SOURCE, screened_at=as_of,
        )
    return passers


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Point-in-time drawdown screening from cached data",
    )
    parser.add_argument("--as-of", required=True, metavar="YYYY-MM-DD",
                        help="Point-in-time cutoff date")
    parser.add_argument("--db", default="data/stocks.db",
                        help="SQLite database path (default data/stocks.db)")
    parser.add_argument("--write", action="store_true",
                        help="Write passers to screened_universe")
    parser.add_argument("--debug", action="store_true", help="Debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    """Run the PIT screening CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    passers = screen_as_of(args.as_of, db_path=args.db, write=args.write)
    print(f"PIT screen {args.as_of}: {len(passers)} passers")
    for r in passers:
        print(f"  {r.ticker}: drop {r.metrics['drop_pct']:.1f}% — {r.reason}")


if __name__ == "__main__":
    main()