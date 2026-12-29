"""One-shot EDGAR 10-Q quarterly history backfill for the ML panel universe.

Companion to backfill_universe.py (annual 10-Ks); same sector groups. Stores
into the ``quarterly_fundamentals`` table of data/stocks.db so TTM multiples
have sub-annual granularity (see src/fundamentals/quarterly.py docstring and
.agents/notes/ml_edge_iterations.md Phase-2b note). Idempotent: cached
period-end dates are skipped on reruns unless --force.

Run standalone (background-friendly)::

    python -m experiments.backfill_universe_quarters \
        | tee .agents/scratch/backfill_quarters.log
"""
from __future__ import annotations

import argparse
import time

from experiments.backfill_universe import UNIVERSE  # single source of truth
from src.fundamentals.quarterly import backfill_quarters_ticker, cached_quarter_periods


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2015,
                    help="Earliest period-end year (default 2015 — ~40 qtrs/ticker "
                         "keeps runtime sane; widen with --start-year for more)")
    ap.add_argument("--end-year", type=int, default=None)
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    for sector, tickers in UNIVERSE.items():
        for tk in tickers:
            have = len(cached_quarter_periods(tk))
            try:
                stored = backfill_quarters_ticker(
                    tk, start_year=args.start_year, end_year=args.end_year,
                    skip_cached=not args.force, include_text=not args.no_text,
                )
                print(f"[qbackfill] {tk} ({sector}): +{stored} stored "
                      f"({have + stored} total cached)", flush=True)
            except ValueError as e:
                # raised when nothing new was stored in range — fine if fully cached
                print(f"[qbackfill] {tk} ({sector}): none new ({e})", flush=True)
    print(f"[qbackfill] universe done in {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()