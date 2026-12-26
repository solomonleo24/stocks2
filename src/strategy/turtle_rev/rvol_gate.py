"""RVOL gate for the Turtle workflow — volume-expansion pre-screen.

Sorts candidate tickers by current 20-day relative volume (RVOL20) and
drops any name whose current RVOL20 falls below the 33rd percentile of
its own trailing one-year RVOL20 distribution. This is the volume-side
sibling of the rv floor (:mod:`src.strategy.turtle_rev.rv_floor`): the floor
asks "is there volatility to trade?", the gate asks "is there unusual
volume to trade?". Turtle entries want both — breakout moves on dead
volume fade.

RVOL definition (mirrors the RH scan's ``dayVolume /
volumeAvg(candleCount=20)`` column): today's volume divided by the
average volume of the *prior* ``window`` trading days (shifted, so a
spike does not dilute its own denominator). The current bar and the
trailing distribution use the same definition, so the percentile
comparison is internally consistent.

Candidate flow (turtle skill, step 2):

1. Run the "Turtle RVOL 15D" RH scan (scan_id
   ``f6e1dbf4-a4c0-4512-bffe-8c4b7245191e`` — stocks only, sorted by
   RVOL 15D desc; 15 is the scanner's closest supported length to 20).
2. Pass the sorted tickers here for the hard RVOL20 gate.
3. Survivors feed the turtle read (step 3).

Usage::

    python -m src.strategy.turtle_rev.rvol_gate --tickers MP,HSAI,GNRC,BILI
    python -m src.strategy.turtle_rev.rvol_gate --tickers MP --no-fetch --json
    python -m src.strategy.turtle_rev.rvol_gate --tickers MP --pctile 25
    python -m src.strategy.turtle_rev.rvol_gate --tickers MP --refresh

Advisory only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

import numpy as np
import pandas as pd

from src.ingest.technical_storage import TechnicalStorage, get_technical_or_fetch
from src.strategy.turtle_rev.rv_floor import rv_floor_verdict

DEFAULT_SQLITE = "data/stocks.db"
DEFAULT_PCTILE = 33.0
DEFAULT_LOOKBACK = 252      # ~1 trading year of daily bars
DEFAULT_MIN_OBS = 120       # below this, the verdict is "insufficient"
DEFAULT_WINDOW = 20         # RVOL window (the "20" in RVOL20)


def rvol_series(volumes: pd.Series, window: int = DEFAULT_WINDOW) -> pd.Series:
    """Relative volume: each day's volume vs the prior ``window``-day average.

    ``rvol_t = volume_t / mean(volume_{t-window} .. volume_{t-1})`` — the
    average excludes day ``t`` itself (shifted), so a volume spike is not
    diluted by its own contribution to the denominator. A normal day
    reads ~1.0; a 2x-expansion day reads ~2.0.

    Args:
        volumes: Daily volume series (chronological index).
        window: Rolling average window in trading days (default 20).

    Returns:
        RVOL series, NaN while warming up and wherever the trailing
        average is zero (e.g. halted tape) so zeros cannot poison the
        percentile distribution.
    """
    base = volumes.rolling(window).mean().shift(1)
    rvol = volumes / base
    return rvol.replace([np.inf, -np.inf], np.nan)


def _volumes_from_rows(rows: list[dict]) -> pd.Series:
    """Build a chronological volume series from technical_storage rows."""
    s = pd.Series({r["date"]: float(r["volume"]) for r in rows})
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def run(tickers: list[str], sqlite_path: str = DEFAULT_SQLITE,
        pctile: float = DEFAULT_PCTILE, lookback: int = DEFAULT_LOOKBACK,
        min_obs: int = DEFAULT_MIN_OBS, window: int = DEFAULT_WINDOW,
        no_fetch: bool = False, refresh: bool = False) -> list[dict]:
    """Evaluate the RVOL gate for each ticker.

    Args:
        tickers: Uppercase ticker symbols.
        sqlite_path: SQLite DB holding cached daily OHLCV.
        pctile: Floor percentile (default 33).
        lookback: Trailing distribution window in valid observations
            (default 252 ≈ 1 trading year).
        min_obs: Minimum valid RVOL observations (default 120).
        window: RVOL window in trading days (default 20).
        no_fetch: Stored rows only (no Yahoo fetch on cache miss).
        refresh: Incrementally update the cache from Yahoo first (via
            :func:`sync_technical`), then gate on the refreshed rows —
            use when the cache may be stale and the current bar matters.
            Implies fetch; overrides ``no_fetch``.

    Returns:
        List of per-ticker dicts: ``ticker``, ``rvol_now``, ``floor``,
        ``rvol_pct_rank``, ``verdict``, ``n_obs`` (plus ``error`` on
        failure). Verdicts: ``pass`` / ``drop`` / ``insufficient``.
    """
    storage = TechnicalStorage(sqlite_path)
    results: list[dict] = []
    for ticker in tickers:
        ticker = ticker.upper()
        try:
            if refresh:
                from src.ingest.extract_technical import sync_technical
                sync_technical(ticker, storage, period="max")
                rows = storage.query_range(ticker)
                if not rows:
                    raise ValueError(f"{ticker}: refresh returned no rows")
            elif no_fetch:
                rows = storage.query_range(ticker)
                if not rows:
                    raise ValueError(f"{ticker}: no cached rows (--no-fetch)")
            else:
                rows = get_technical_or_fetch(ticker, db_path=sqlite_path)
            volumes = _volumes_from_rows(rows)
            rvol = rvol_series(volumes, window=window)
            v = rv_floor_verdict(rvol, pctile=pctile, lookback=lookback,
                                 min_obs=min_obs)
            results.append({"ticker": ticker,
                            "rvol_now": v.pop("rv_now"),
                            "rvol_pct_rank": v.pop("rv_pct_rank"),
                            "floor": v["floor"],
                            "verdict": v["verdict"],
                            "n_obs": v["n_obs"]})
        except (ValueError, KeyError, OSError) as e:
            results.append({"ticker": ticker, "rvol_now": None, "floor": None,
                            "rvol_pct_rank": None, "verdict": "error",
                            "n_obs": 0, "error": str(e)})
    return results


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point — prints the verdict table + sorted candidate list."""
    parser = argparse.ArgumentParser(
        description="RVOL gate: sort candidates by RVOL20, drop names "
                    "below the trailing-1y RVOL20 percentile floor.")
    parser.add_argument("--tickers", required=True,
                        help="Comma-separated candidate tickers")
    parser.add_argument("--sqlite", default=DEFAULT_SQLITE,
                        help=f"SQLite path (default {DEFAULT_SQLITE})")
    parser.add_argument("--pctile", type=float, default=DEFAULT_PCTILE,
                        help=f"Floor percentile (default {DEFAULT_PCTILE})")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK,
                        help=f"Trailing distribution window, trading days "
                             f"(default {DEFAULT_LOOKBACK})")
    parser.add_argument("--min-obs", type=int, default=DEFAULT_MIN_OBS,
                        help=f"Minimum valid RVOL observations (default "
                             f"{DEFAULT_MIN_OBS})")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help=f"RVOL window in trading days (default "
                             f"{DEFAULT_WINDOW} — the 20 in RVOL20)")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Stored rows only (no Yahoo fetch)")
    parser.add_argument("--refresh", action="store_true",
                        help="Incrementally update the cache from Yahoo "
                             "first, then gate on the refreshed rows")
    parser.add_argument("--json", action="store_true",
                        help="Emit JSON instead of the report")
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("error: --tickers is empty", file=sys.stderr)
        return 2

    results = run(tickers, sqlite_path=args.sqlite, pctile=args.pctile,
                  lookback=args.lookback, min_obs=args.min_obs,
                  window=args.window, no_fetch=args.no_fetch,
                  refresh=args.refresh)

    if args.json:
        print(json.dumps(results, indent=2, default=float))
        return 0

    print(f"RVOL gate: RVOL{args.window} vs trailing-{args.lookback}d "
          f"p{args.pctile:.0f} (min {args.min_obs} obs)\n")
    print(f"{'ticker':8s} {'rvol':>7s} {'floor':>7s} {'pct-rank':>9s}  verdict")
    for r in results:
        rv = f"{r['rvol_now']:.2f}" if r["rvol_now"] is not None else "  n/a"
        fl = f"{r['floor']:.2f}" if r["floor"] is not None else "  n/a"
        rk = (f"{r['rvol_pct_rank']:.2f}" if r["rvol_pct_rank"] is not None
              else "n/a")
        note = f"  ({r['error']})" if r.get("error") else ""
        print(f"{r['ticker']:8s} {rv:>7s} {fl:>7s} {rk:>9s}  "
              f"{r['verdict']}{note}")

    passers = sorted((r for r in results if r["verdict"] == "pass"),
                     key=lambda r: r["rvol_now"], reverse=True)
    dropped = [r["ticker"] for r in results if r["verdict"] == "drop"]
    other = [r["ticker"] for r in results
             if r["verdict"] not in ("pass", "drop")]
    print(f"\ncandidates (sorted by RVOL{args.window}): "
          f"{','.join(r['ticker'] for r in passers) or '(none)'}")
    if dropped:
        print(f"dropped (RVOL{args.window} < p{args.pctile:.0f} floor): "
              f"{','.join(dropped)}")
    if other:
        print(f"not evaluated (error/insufficient): {','.join(other)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())