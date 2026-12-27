"""One-shot EDGAR 10-K history backfill for the multi-ticker ML panel universe.

Skips fiscal years already present in data/stocks.db so reruns are cheap.
Run standalone: python -m experiments.backfill_universe [--start-year N]
Logs to stdout (tee into .agents/scratch/backfill.log when run in background).
"""
from __future__ import annotations

import argparse
import sqlite3
import time

from src.fundamentals.cli_backfill import backfill_ticker

# Sector groups mirror SECTORS in experiments/multi_panel.py -- keep in sync.
UNIVERSE = {
    "mega_cap_tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
    "semis": ["AMD", "INTC", "QCOM", "TXN", "MU"],
}


def cached_years(ticker: str, db_path: str = "data/stocks.db") -> set[int]:
    """Fiscal years already stored for a ticker (from period_end_date prefix)."""
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT period_end_date FROM fundamentals WHERE ticker = ?", (ticker.upper(),)
    ).fetchall()
    conn.close()
    years = set()
    for (d,) in rows:
        s = str(d or "")[:4]
        if s.isdigit():
            years.add(int(s))
    return years


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2000)
    ap.add_argument("--end-year", type=int, default=2025)
    args = ap.parse_args()

    t_all = time.time()
    for sector, tickers in UNIVERSE.items():
        for tk in tickers:
            have = cached_years(tk)
            missing = [y for y in range(args.start_year, args.end_year + 1) if y not in have]
            if not missing:
                print(f"[backfill] {tk}: complete ({len(have)} filings cached)", flush=True)
                continue
            # contiguous runs keep the per-year loop simple; gaps just skip inside backfill_ticker
            stored = backfill_ticker(tk, start_year=min(missing), end_year=max(missing))
            print(f"[backfill] {tk} ({sector}): requested {len(missing)} FYs "
                  f"{min(missing)}-{max(missing)}, stored {stored}", flush=True)
    print(f"[backfill] universe done in {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
