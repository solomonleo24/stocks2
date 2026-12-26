"""RV floor pre-screen for the Turtle workflow — sort + filter candidates.

Sorts candidate tickers by 20-day realized volatility and drops any name
whose current rv20 falls below the 33rd percentile of its own trailing
one-year rv20 distribution. Rationale (turtle skill, notebook sections
13/14, 2026-12): low-vol grind days ran 37% WR vs 50% on vol-floor days —
dead tape structurally cannot pay the oscillator's premium (moves too
small to reach TP before theta; band-re-entry churn bleeds premium).

Percentile-relative by design: absolute rv thresholds do not transfer
across names (section 14b G1a — SPY's "low" absolute-vol days still paid
$45k; META's "mid" vol is SPY's "high").

Usage::

    python -m src.strategy.turtle_rev.rv_floor --tickers AAPL,MSFT,GOOGL,META
    python -m src.strategy.turtle_rev.rv_floor --tickers SPY --no-fetch --json
    python -m src.strategy.turtle_rev.rv_floor --tickers SPY --pctile 25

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

DEFAULT_SQLITE = "data/stocks.db"
DEFAULT_PCTILE = 33.0
DEFAULT_LOOKBACK = 252      # ~1 trading year of daily bars
DEFAULT_MIN_OBS = 120       # below this, the verdict is "insufficient"


def rv_series(closes: pd.Series, window: int = 20) -> pd.Series:
    """Annualized realized volatility of daily log returns.

    Args:
        closes: Daily close series (chronological index).
        window: Rolling window in trading days (default 20).

    Returns:
        Rolling std of log returns x sqrt(252), NaN while warming up.
    """
    lr = np.log(closes).diff()
    return lr.rolling(window).std() * np.sqrt(252.0)


def rv_floor_verdict(rv: pd.Series, pctile: float = DEFAULT_PCTILE,
                     lookback: int = DEFAULT_LOOKBACK,
                     min_obs: int = DEFAULT_MIN_OBS) -> dict:
    """Compare the current rv20 against the ticker's trailing-1y rv20 distribution.

    The trailing window is the last ``lookback`` valid rv observations
    (current bar included). Verdicts:

    - ``pass``         — current rv20 >= the ``pctile`` floor
    - ``drop``         — current rv20 < the floor (dead tape)
    - ``insufficient`` — fewer than ``min_obs`` valid rv observations

    Args:
        rv: rv series from :func:`rv_series` (chronological).
        pctile: Floor percentile (default 33).
        lookback: Trailing distribution window in valid observations.
        min_obs: Minimum valid observations for a verdict.

    Returns:
        Dict with ``rv_now``, ``floor``, ``rv_pct_rank`` (fraction of the
        trailing window strictly below the current value), ``verdict``,
        ``n_obs``.
    """
    rv_valid = rv.dropna()
    if len(rv_valid) < min_obs:
        return {"rv_now": None, "floor": None, "rv_pct_rank": None,
                "verdict": "insufficient", "n_obs": int(len(rv_valid))}
    window = rv_valid.iloc[-lookback:].to_numpy(float)
    now = float(rv_valid.iloc[-1])
    floor = float(np.percentile(window, pctile))
    rank = float((window < now).mean())
    return {"rv_now": now, "floor": floor, "rv_pct_rank": rank,
            "verdict": "pass" if now >= floor else "drop",
            "n_obs": int(len(window))}


def _closes_from_rows(rows: list[dict]) -> pd.Series:
    """Build a chronological close series from technical_storage rows."""
    s = pd.Series({r["date"]: float(r["close"]) for r in rows})
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def run(tickers: list[str], sqlite_path: str = DEFAULT_SQLITE,
        pctile: float = DEFAULT_PCTILE, lookback: int = DEFAULT_LOOKBACK,
        min_obs: int = DEFAULT_MIN_OBS, no_fetch: bool = False) -> list[dict]:
    """Evaluate the RV floor for each ticker.

    Args:
        tickers: Uppercase ticker symbols.
        sqlite_path: SQLite DB holding cached daily OHLCV.
        pctile: Floor percentile (default 33).
        lookback: Trailing distribution window (default 252).
        min_obs: Minimum valid rv observations (default 120).
        no_fetch: Stored rows only (no Yahoo fetch on cache miss).

    Returns:
        List of per-ticker dicts: ``ticker``, ``rv_now``, ``floor``,
        ``rv_pct_rank``, ``verdict``, ``n_obs`` (plus ``error`` on failure).
    """
    storage = TechnicalStorage(sqlite_path)
    results: list[dict] = []
    for ticker in tickers:
        ticker = ticker.upper()
        try:
            if no_fetch:
                rows = storage.query_range(ticker)
                if not rows:
                    raise ValueError(f"{ticker}: no cached rows (--no-fetch)")
            else:
                rows = get_technical_or_fetch(ticker, db_path=sqlite_path)
            closes = _closes_from_rows(rows)
            rv = rv_series(closes)
            v = rv_floor_verdict(rv, pctile=pctile, lookback=lookback,
                                 min_obs=min_obs)
            results.append({"ticker": ticker, **v})
        except (ValueError, KeyError, OSError) as e:
            results.append({"ticker": ticker, "rv_now": None, "floor": None,
                            "rv_pct_rank": None, "verdict": "error",
                            "n_obs": 0, "error": str(e)})
    return results


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point — prints the verdict table + sorted candidate list."""
    parser = argparse.ArgumentParser(
        description="RV floor pre-screen: sort candidates by rv20, drop "
                    "names below the trailing-1y percentile floor.")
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
                        help=f"Minimum valid rv observations (default "
                             f"{DEFAULT_MIN_OBS})")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Stored rows only (no Yahoo fetch)")
    parser.add_argument("--json", action="store_true",
                        help="Emit JSON instead of the report")
    args = parser.parse_args(argv)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("error: --tickers is empty", file=sys.stderr)
        return 2

    results = run(tickers, sqlite_path=args.sqlite, pctile=args.pctile,
                  lookback=args.lookback, min_obs=args.min_obs,
                  no_fetch=args.no_fetch)

    if args.json:
        print(json.dumps(results, indent=2, default=float))
        return 0

    print(f"RV floor: rv20 vs trailing-{args.lookback}d p{args.pctile:.0f} "
          f"(min {args.min_obs} obs)\n")
    print(f"{'ticker':8s} {'rv20':>7s} {'floor':>7s} {'pct-rank':>9s}  verdict")
    for r in results:
        rv = f"{r['rv_now']:.3f}" if r["rv_now"] is not None else "  n/a"
        fl = f"{r['floor']:.3f}" if r["floor"] is not None else "  n/a"
        rk = f"{r['rv_pct_rank']:.2f}" if r["rv_pct_rank"] is not None else "n/a"
        note = f"  ({r['error']})" if r.get("error") else ""
        print(f"{r['ticker']:8s} {rv:>7s} {fl:>7s} {rk:>9s}  {r['verdict']}{note}")

    passers = sorted((r for r in results if r["verdict"] == "pass"),
                     key=lambda r: r["rv_now"], reverse=True)
    dropped = [r["ticker"] for r in results if r["verdict"] == "drop"]
    other = [r["ticker"] for r in results
             if r["verdict"] not in ("pass", "drop")]
    print(f"\ncandidates (sorted by rv20): "
          f"{','.join(r['ticker'] for r in passers) or '(none)'}")
    if dropped:
        print(f"dropped (rv20 < p{args.pctile:.0f} floor): {','.join(dropped)}")
    if other:
        print(f"not evaluated (error/insufficient): {','.join(other)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())