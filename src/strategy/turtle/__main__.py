"""Turtle CLI — daily regime-gated Turtle read + advisory proposals.

Replays the regime state machine (EMA50>200 gate + ADX chop/trend
regimes + System-1 breakout filter) over cached OHLCV history and
prints the classic money management the equity engine cannot express:
ATR-based unit sizing, the 2N stop level, and the regime/filter context
per ticker. Appends the run to the skill's ``state.json`` for the daily
watch loop.

Usage::

    python -m src.strategy.turtle                      # default universe: MAG7+SPYM+QQQ
    python -m src.strategy.turtle --tickers AAPL,NVDA
    python -m src.strategy.turtle --system 2 --no-ema-gate
    python -m src.strategy.turtle --no-fetch --json

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.ingest.technical_storage import TechnicalStorage, get_technical_or_fetch
from src.strategy.turtle.planner import TurtleConfig, TurtlePlanner

DEFAULT_SQLITE = "data/stocks.db"
DEFAULT_STATE = ".agents/skills/osc-breakout/state.json"
#: Default trading universe: MAG7 + SPYM + QQQ (human decision, 2026-12).
DEFAULT_UNIVERSE = "AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA,SPYM,QQQ"
MAX_RUNS_KEPT = 90


def _load_state(path: Path) -> dict:
    """Load the skill state file, or an empty skeleton.

    Args:
        path: Path to ``state.json``.

    Returns:
        Dict with ``last_run`` / ``runs`` keys (missing keys defaulted).
    """
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                data.setdefault("runs", [])
                return data
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [warn] state.json unreadable ({e}) — starting fresh", file=sys.stderr)
    return {"last_run": None, "runs": []}


def _save_state(path: Path, state: dict) -> None:
    """Persist the state file, trimming run history.

    Args:
        path: Path to ``state.json``.
        state: Full state dict (mutated: ``runs`` trimmed to
            ``MAX_RUNS_KEPT``).
    """
    state["runs"] = state["runs"][-MAX_RUNS_KEPT:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str))


def _proposal_to_json(prop) -> dict:
    """Serialize a TickerProposal for JSON output / state.json.

    Args:
        prop: :class:`~src.strategy.turtle.planner.TickerProposal`.

    Returns:
        JSON-safe dict (dataclasses flattened, None-safe).
    """
    data = asdict(prop)
    return data


def _print_report(prop, config: TurtleConfig, equity: float) -> None:
    """Print the human-readable per-ticker block.

    Args:
        prop: The ticker's proposal.
        config: The config used (for the header line).
        equity: Account equity (sizing basis).
    """
    head = (
        f"{prop.ticker:<6} close {prop.close:>9.2f} | "
        f"{config.entry_window}d high {prop.entry_high:>9.2f} / "
        f"{config.exit_window}d low {prop.exit_low:>9.2f} | "
        f"N(ATR{config.atr_window}) {prop.atr_n:>6.2f}"
    )
    if prop.adx is not None:
        head += f" | ADX {prop.adx:>5.1f} {prop.regime}"
    else:
        head += " | ADX n/a (warmup)"
    if (
        config.ema_gate
        and prop.ema_fast is not None
        and prop.ema_slow is not None
    ):
        mark = "✓" if prop.ema_ok else "✗"
        head += (
            f" | EMA{config.ema_fast} {prop.ema_fast:.1f} {mark} "
            f"EMA{config.ema_slow} {prop.ema_slow:.1f}"
        )
    if prop.slope is not None:
        head += f" | slope {prop.slope:+.5f}"
    print(head)

    tag = {"ENTRY": ">> ENTRY", "EXIT": "<< EXIT", "HOLD": "-- HOLD"}[prop.state]
    type_note = f" [{prop.trade_type}]" if prop.trade_type else ""
    extra = ""
    if prop.state == "ENTRY":
        extra = (
            f" | unit {prop.unit_shares} sh "
            f"({config.risk_pct:.0%} of ${equity:,.0f} / 2N) | "
            f"stop {prop.stop:.2f} | risk ${prop.risk_dollars:,.0f}"
        )
    elif prop.long and prop.open_trade is not None:
        extra = (
            f" | long since {prop.open_trade.entry_date} "
            f"@ {prop.open_trade.entry_close:.2f}"
        )
    print(f"   {tag}{type_note}: {prop.reason}{extra}")
    if prop.state == "ENTRY" or prop.system_filter.startswith(("PASS", "SKIP")):
        filt = prop.system_filter
        if prop.last_trade is not None:
            outcome = "WON" if prop.last_trade.won else "LOST"
            ret = prop.last_trade.return_pct
            filt += (
                f" (last breakout {outcome}, "
                f"{prop.last_trade.entry_date} → {prop.last_trade.exit_date}, "
                f"{ret:+.1f}%)"
            )
        print(f"   filter: System {config.system} → {filt}")
    print()


def run(
    tickers: list[str],
    config: TurtleConfig,
    equity: float,
    sqlite_path: str,
    state_path: Path,
    no_fetch: bool,
    as_json: bool,
) -> int:
    """Run the Turtle read for every ticker and log the run.

    Args:
        tickers: Ticker symbols.
        config: Planner config (windows, system, trend gate, risk).
        equity: Account equity for sizing.
        sqlite_path: SQLite DB holding cached OHLCV.
        state_path: Skill ``state.json`` path.
        no_fetch: Use cached rows only (no Yahoo fetch).
        as_json: Emit machine-readable JSON instead of the text report.

    Returns:
        Process exit code (0 ok, 1 when no ticker produced a proposal).
    """
    planner = TurtlePlanner(config, equity=equity)
    storage = TechnicalStorage(sqlite_path)
    results: list[dict] = []
    skipped: list[str] = []

    for ticker in tickers:
        ticker = ticker.upper()
        try:
            if no_fetch:
                rows = storage.query_range(ticker)
                if not rows:
                    raise ValueError(f"{ticker}: no cached rows (--no-fetch)")
            else:
                rows = get_technical_or_fetch(ticker, db_path=sqlite_path)
            prop = planner.propose(ticker, rows)
        except ValueError as e:
            print(f"  [warn] {e} — skipped", file=sys.stderr)
            skipped.append(ticker)
            continue
        results.append(_proposal_to_json(prop))
        if not as_json:
            _print_report(prop, config, equity)

    n_entry = sum(1 for r in results if r["state"] == "ENTRY")
    n_exit = sum(1 for r in results if r["state"] == "EXIT")
    total_risk = sum(r["risk_dollars"] for r in results if r["state"] == "ENTRY")
    summary = {
        "tickers": len(results),
        "entries": n_entry,
        "exits": n_exit,
        "holds": len(results) - n_entry - n_exit,
        "total_risk_if_all_entries": round(total_risk, 2),
        "skipped": skipped,
    }

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_record = {
        "timestamp": timestamp,
        "config": asdict(config),
        "equity": equity,
        "summary": summary,
        "results": results,
    }

    state = _load_state(state_path)
    state["last_run"] = run_record
    state["runs"].append(run_record)
    _save_state(state_path, state)

    if as_json:
        print(json.dumps({"last_run": run_record, "summary": summary}, indent=2, default=str))
    else:
        print(
            f"summary: {summary['tickers']} tickers — "
            f"{n_entry} ENTRY, {n_exit} EXIT, {summary['holds']} HOLD"
            + (f" | total risk if all entries taken: ${total_risk:,.0f}" if n_entry else "")
        )
        print(f"state: {state_path} (runs kept: {len(state['runs'])})")

    return 0 if results else 1


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point.

    Args:
        argv: Argument list (default: ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Regime-gated Turtle read: EMA gate + ADX chop/trend regimes + System-1 filter + ATR sizing (advisory)."
    )
    parser.add_argument("--tickers", default=DEFAULT_UNIVERSE, help=f"Comma-separated tickers (default: {DEFAULT_UNIVERSE})")
    parser.add_argument("--equity", type=float, default=100_000.0, help="Account equity for sizing (default 100000)")
    parser.add_argument("--risk-pct", type=float, default=0.01, help="Fraction of equity risked per unit (default 0.01)")
    parser.add_argument("--system", type=int, choices=(1, 2), default=1, help="Turtle system: 1 = skip after winning breakout (default), 2 = take all")
    parser.add_argument("--ema-gate", action=argparse.BooleanOptionalAction, default=True, help="Require EMA(fast) > EMA(slow) for entries (default: on)")
    parser.add_argument("--ema-fast", type=int, default=50, help="Fast EMA span (default 50)")
    parser.add_argument("--ema-slow", type=int, default=200, help="Slow EMA span (default 200)")
    parser.add_argument("--adx-window", type=int, default=14, help="Wilder ADX lookback (default 14)")
    parser.add_argument("--adx-chop", type=int, default=20, help="ADX below this = chop regime (default 20)")
    parser.add_argument("--adx-trend", type=int, default=40, help="ADX above this = trend regime (default 40)")
    parser.add_argument("--trend-gate", action="store_true", help="Extra gate: 252-bar log-regression slope >= 0 for entries (and exit on slope flip)")
    parser.add_argument("--entry-window", type=int, default=20, help="Donchian entry lookback (default 20)")
    parser.add_argument("--exit-window", type=int, default=10, help="Donchian exit lookback (default 10)")
    parser.add_argument("--atr-window", type=int, default=20, help="Wilder ATR lookback for N (default 20)")
    parser.add_argument("--no-fetch", action="store_true", help="Use cached OHLCV only (no Yahoo fetch)")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of the text report")
    parser.add_argument("--sqlite", default=DEFAULT_SQLITE, help=f"SQLite path (default {DEFAULT_SQLITE})")
    parser.add_argument("--state-path", default=DEFAULT_STATE, help=f"state.json path (default {DEFAULT_STATE})")
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        parser.error("--tickers must name at least one ticker")

    config = TurtleConfig(
        entry_window=args.entry_window,
        exit_window=args.exit_window,
        atr_window=args.atr_window,
        risk_pct=args.risk_pct,
        system=args.system,
        ema_gate=args.ema_gate,
        ema_fast=args.ema_fast,
        ema_slow=args.ema_slow,
        adx_window=args.adx_window,
        adx_chop=args.adx_chop,
        adx_trend=args.adx_trend,
        trend_gate=args.trend_gate,
    )
    return run(
        tickers=tickers,
        config=config,
        equity=args.equity,
        sqlite_path=args.sqlite,
        state_path=Path(args.state_path),
        no_fetch=args.no_fetch,
        as_json=args.json,
    )


if __name__ == "__main__":
    sys.exit(main())