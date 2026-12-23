"""Drift strategy CLI — advise / apply / replay / show.

Advisory only — never places orders (AGENTS.md). The engine proposes
actions for t+1 (options at the open, shares at the signal close); the
operator decides and applies.

Usage::

    python -m src.strategy.drift advise [--date YYYY-MM-DD]
    python -m src.strategy.drift apply prop-YYYYMMDD-NNN
    python -m src.strategy.drift replay --start 2024-01-01 --end 2024-12-31
    python -m src.strategy.drift show
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

from src.strategy.drift.engine import DEFAULT_DB, DEFAULT_STATE_DIR, DEFAULT_TICKER, DriftEngine


def _parse_date(value: str):
    """Parse YYYY-MM-DD."""
    return datetime.strptime(value, "%Y-%m-%d").date()


def _print_proposals(port) -> None:
    """Print today's proposals in a readable table."""
    if not port.proposals:
        print(f"{port.ticker} {port.as_of}: no action (tree held).")
        return
    print(f"{port.ticker} {port.as_of} — {len(port.proposals)} proposal(s), "
          f"equity ${port.equity:,.2f}, cash ${port.cash:,.2f}:")
    for p in port.proposals:
        print(f"  [{p.id}] {p.action} ({p.sleeve}) @ {p.execute_at}"
              + (f" -> {p.position_id}" if p.position_id else "")
              + (f" {p.pct_equity:.0%} of equity" if p.pct_equity else ""))
        print(f"      {p.rationale}")
        if p.detail:
            print(f"      detail: {json.dumps(p.detail)}")
    print("\nApply with: python -m src.strategy.drift apply <id>")


def cmd_advise(engine: DriftEngine, args) -> int:
    """Run the daily tree walk and print proposals."""
    bars = engine.load_bars()  # fetches from yfinance on cache miss
    day = _parse_date(args.date) if args.date else bars[-1].date
    port = engine.advise(day, bars)
    _print_proposals(port)
    return 0


def cmd_apply(engine: DriftEngine, args) -> int:
    """Apply an accepted proposal (record the fill)."""
    record = engine.apply(args.proposal_id)
    print(json.dumps(record, indent=2, default=str))
    return 0


def cmd_replay(engine: DriftEngine, args) -> int:
    """Dry walk a date range (proposals only)."""
    start, end = _parse_date(args.start), _parse_date(args.end)
    snapshots = engine.replay(start, end)
    fired = [(s.as_of, p.action, p.id) for s in snapshots for p in s.proposals]
    print(f"Replay {start}..{end}: {len(snapshots)} days, {len(fired)} proposals fired")
    for day, action, pid in fired[-40:]:
        print(f"  {day}  {pid}  {action}")
    if len(fired) > 40:
        print(f"  ... ({len(fired) - 40} earlier)")
    return 0


def cmd_show(engine: DriftEngine, args) -> int:
    """Dump the current portfolio state."""
    port = engine.load_state()
    print(json.dumps(json.loads(port.model_dump_json()), indent=2))
    return 0


def main(argv=None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="drift", description=__doc__)
    parser.add_argument("--ticker", default=DEFAULT_TICKER)
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_advise = sub.add_parser("advise", help="daily tree walk -> proposals")
    p_advise.add_argument("--date", help="signal date YYYY-MM-DD (default: latest bar)")
    p_advise.set_defaults(func=cmd_advise)

    p_apply = sub.add_parser("apply", help="record an accepted proposal fill")
    p_apply.add_argument("proposal_id")
    p_apply.set_defaults(func=cmd_apply)

    p_replay = sub.add_parser("replay", help="dry walk a date range")
    p_replay.add_argument("--start", required=True)
    p_replay.add_argument("--end", required=True)
    p_replay.set_defaults(func=cmd_replay)

    p_show = sub.add_parser("show", help="dump portfolio state JSON")
    p_show.set_defaults(func=cmd_show)

    args = parser.parse_args(argv)
    engine = DriftEngine(ticker=args.ticker, db_path=args.db, state_dir=args.state_dir)
    return args.func(engine, args)


if __name__ == "__main__":
    sys.exit(main())