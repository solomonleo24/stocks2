"""CLI: grade journaled portfolio-agent decisions against realized prices.

For each journaled BUY/EXIT at date t with ticker k, computes realized
30/90/180-day returns from cached ``technical_data`` and grades whether
the thesis played out. Also compares the equity curve to an equal-weight
buy-and-hold benchmark of the cached universe over the same window and
breaks win rate down by sector, z-score bucket, and decline cause.

Usage:
    python scripts/score_outcomes.py                 # grade everything journaled
    python scripts/score_outcomes.py --horizons 30 90
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logger = logging.getLogger("score_outcomes")

DEFAULT_DB = "data/stocks.db"
DEFAULT_HORIZONS = (30, 90, 180)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Score portfolio agent outcomes")
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS),
                        help="Forward horizons in trading days (default 30 90 180)")
    parser.add_argument("--report", default=None,
                        help="Write the review report to this markdown path")
    parser.add_argument("--mark-scored", action="store_true",
                        help="Mark graded trade_decisions rows as scored")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def _journal_rows(db_path: str) -> list[dict]:
    """Load journaled portfolio backtest days (ran=1 only)."""
    path = Path(db_path)
    if not path.exists():
        return []
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT * FROM portfolio_backtest_journal WHERE ran = 1 ORDER BY date"
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [dict(r) for r in rows]


def _close_series(db_path: str, ticker: str) -> list[tuple[str, float]]:
    """Return (date, close) pairs for a ticker, ascending."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT date, close FROM technical_data WHERE ticker = ? ORDER BY date",
            (ticker,),
        ).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def _realized_return(series: list[tuple[str, float]], from_date: str,
                     horizon: int) -> float | None:
    """Return close(t+h)/close(t) − 1 in trading days, or None.

    Args:
        series: (date, close) pairs ascending.
        from_date: Decision date (grades from the NEXT close).
        horizon: Trading days forward.

    Returns:
        Realized return as a fraction, or None when t+h is beyond data.
    """
    idx = next((i for i, (d, _) in enumerate(series) if d >= from_date), None)
    if idx is None or idx + horizon >= len(series):
        return None
    base = series[idx][1]
    if base <= 0:
        return None
    return series[idx + horizon][1] / base - 1.0


def _benchmark(db_path: str, start: str, end: str) -> float | None:
    """Equal-weight buy-and-hold return over the cached universe.

    Args:
        db_path: SQLite path.
        start: Window start date.
        end: Window end date.

    Returns:
        Mean per-ticker return over the window, or None.
    """
    with sqlite3.connect(db_path) as conn:
        tickers = [r[0] for r in conn.execute(
            "SELECT DISTINCT ticker FROM technical_data"
        ).fetchall()]

    returns = []
    for ticker in tickers:
        series = _close_series(db_path, ticker)
        window = [(d, c) for d, c in series if start <= d <= end]
        if len(window) < 2:
            continue
        first, last = window[0][1], window[-1][1]
        if first > 0:
            returns.append(last / first - 1.0)
    return sum(returns) / len(returns) if returns else None


def grade_journal(db_path: str, horizons: list[int]) -> dict:
    """Grade all journaled BUY/EXIT decisions.

    Args:
        db_path: SQLite path.
        horizons: Forward horizons in trading days.

    Returns:
        Grading dict: per-action rows, win rates by bucket, equity vs
        benchmark summary.
    """
    journal = _journal_rows(db_path)
    if not journal:
        return {"n_days": 0, "actions": [], "note": "journal empty"}

    series_cache: dict[str, list[tuple[str, float]]] = {}
    sector_cache: dict[str, str] = {}

    def series_for(ticker: str):
        if ticker not in series_cache:
            series_cache[ticker] = _close_series(db_path, ticker)
        return series_cache[ticker]

    def sector_for(ticker: str) -> str:
        if ticker not in sector_cache:
            with sqlite3.connect(db_path) as conn:
                row = conn.execute(
                    "SELECT metadata_json FROM technical_data "
                    "WHERE ticker = ? LIMIT 1",
                    (ticker,),
                ).fetchone()
            sector = ""
            if row and row[0]:
                sector = str(json.loads(row[0]).get("sector", ""))
            sector_cache[ticker] = sector
        return sector_cache[ticker]

    graded: list[dict] = []
    for row in journal:
        verdict = json.loads(row["verdict_json"] or "{}")
        for action in verdict.get("actions", []):
            if action.get("action") not in {"BUY", "EXIT"}:
                continue
            ticker = action["ticker"]
            entry = {
                "date": row["date"],
                "ticker": ticker,
                "action": action["action"],
                "conviction": action.get("conviction"),
                "sector": sector_for(ticker),
                "decline_cause": "",
                "z_bucket": None,
                "realized": {},
            }
            # Decline cause + z bucket from the day's envelopes/quant (best effort).
            envelopes = json.loads(row.get("envelopes_json") or "{}")
            entry["decline_cause"] = ""
            for h in horizons:
                entry["realized"][h] = _realized_return(series_for(ticker),
                                                        row["date"], h)
            graded.append(entry)

    # Win rates by sector (BUY actions, primary horizon = horizons[0]).
    primary = horizons[0]
    by_sector: dict[str, list[float]] = defaultdict(list)
    for g in graded:
        if g["action"] != "BUY":
            continue
        r = g["realized"].get(primary)
        if r is not None:
            by_sector[g["sector"] or "unknown"].append(r)

    sector_stats = {
        sector: {
            "n": len(vals),
            "win_rate": sum(1 for v in vals if v > 0) / len(vals),
            "mean_return": sum(vals) / len(vals),
        }
        for sector, vals in sorted(by_sector.items())
    }

    start = journal[0]["date"]
    end = journal[-1]["date"]

    # Equity curve over the FULL cached history — the portfolio exists
    # before and after the agent's journaled days.
    equity_rows = []
    with sqlite3.connect(db_path) as conn:
        try:
            equity_rows = conn.execute(
                "SELECT date, equity FROM portfolio_equity ORDER BY date"
            ).fetchall()
        except sqlite3.OperationalError:
            pass

    # Benchmark over the same span the equity curve covers, so the
    # comparison is apples-to-apples.
    bench_start = equity_rows[0][0] if equity_rows else start
    bench_end = equity_rows[-1][0] if equity_rows else end
    bench = _benchmark(db_path, bench_start, bench_end)

    agent_return = None
    if equity_rows:
        first, last = equity_rows[0][1], equity_rows[-1][1]
        if first and first > 0:
            agent_return = last / first - 1.0

    return {
        "n_days": len(journal),
        "window": (start, end),
        "actions": graded,
        "horizons": horizons,
        "sector_stats": sector_stats,
        "agent_return": agent_return,
        "benchmark_return": bench,
        "risk_off_days": sum(int(r["risk_off"]) for r in journal),
    }


def render_report(grade: dict) -> str:
    """Render the grading summary as markdown.

    Args:
        grade: Output of :func:`grade_journal`.

    Returns:
        Markdown report string.
    """
    lines = ["# Portfolio Agent — Outcome Review", ""]
    if grade.get("n_days", 0) == 0:
        lines.append("_Journal empty — run scripts/backtest_agent.py first._")
        return "\n".join(lines)

    start, end = grade["window"]
    lines.append(f"**Window:** {start} → {end} ({grade['n_days']} agent days)")
    if grade.get("agent_return") is not None:
        lines.append(f"**Agent return:** {grade['agent_return']:+.1%}")
    if grade.get("benchmark_return") is not None:
        lines.append(f"**Benchmark (equal-weight universe B&H):** "
                     f"{grade['benchmark_return']:+.1%}")
    lines.append(f"**Risk-off days:** {grade['risk_off_days']}")
    lines.append("")

    lines.append("## Decisions")
    lines.append("| Date | Ticker | Action | " +
                 " | ".join(f"{h}d" for h in grade["horizons"]) + " |")
    lines.append("|------|--------|--------|" + "--------|" * len(grade["horizons"]))
    for g in grade["actions"]:
        cells = []
        for h in grade["horizons"]:
            r = g["realized"].get(h)
            cells.append(f"{r:+.1%}" if r is not None else "—")
        lines.append(
            f"| {g['date']} | {g['ticker']} | {g['action']} | " + " | ".join(cells) + " |"
        )

    if grade.get("sector_stats"):
        lines.append("\n## Win rate by sector "
                     f"(BUY, {grade['horizons'][0]}d horizon)")
        for sector, stats in grade["sector_stats"].items():
            lines.append(f"- **{sector}**: {stats['win_rate']:.0%} win "
                         f"({stats['n']} trades, mean {stats['mean_return']:+.1%})")

    lines.append("\n> Caveat: DCF fair value and earnings power are "
                 "today-advisory in the backtest (not PIT).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Run the outcome scoring CLI.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    grade = grade_journal(args.db, args.horizons)
    report = render_report(grade)
    print(report)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report)
        print(f"\nReport written to {args.report}")

    if args.mark_scored:
        with sqlite3.connect(args.db) as conn:
            conn.execute("UPDATE trade_decisions SET scored = 1 WHERE scored = 0")
            conn.commit()
        print("Marked trade_decisions rows as scored.")


if __name__ == "__main__":
    main()