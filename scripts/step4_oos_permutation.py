#!/usr/bin/env python
"""Step 4/4 — Permutation test of the OOS window (2025 → present).

Same protocol as step 2 (``src/validation/annual.py``), applied to the
out-of-sample window instead of a calendar year: the observed backtest runs
on real warmup (strategy-required lookback) + the real 2025 → present
window with fresh capital; then N permutation paths keep the real warmup
into day 0 and append a block-bootstrap random-walk window on the real
window's trading calendar, continuing the walk-forward as normal. Compare
window profit factors (one-sided p-value).

The bootstrap pool is pre-2025 history only, so the null never samples the
OOS era it is being compared against.

Usage:
    # Observed probe first:
    .venv/bin/python scripts/step4_oos_permutation.py --probe-only

    # Full permutation test (background recommended):
    TQDM_DISABLE=1 nohup .venv/bin/python scripts/step4_oos_permutation.py \
        --n-paths 300 > /tmp/step4_perm.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np

import step_common as sc

from src.validation.annual import (
    LOOKBACK_YEARS,
    resolve_lookback_years,
    run_observed_window,
    run_window_permutation,
)


def main() -> None:
    """Parse args, run observed (+ optional permutations), print and save."""
    parser = argparse.ArgumentParser(
        description="Step 4: OOS-window permutation test"
    )
    parser.add_argument("--tickers", default=None)
    parser.add_argument("--start", default=sc.OOS_START,
                        help="Window start (day 0, YYYY-MM-DD)")
    parser.add_argument("--end", default=None,
                        help="Window end (exclusive); default = present")
    parser.add_argument("--n-paths", type=int, default=300,
                        help="Permutation paths per ticker (0 = probe only)")
    parser.add_argument("--lookback-years", type=int, default=None,
                        help="Warmup years (default: strategy-declared or "
                        f"{LOOKBACK_YEARS})")
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--drift", default="preserve",
                        choices=["preserve", "zero"],
                        help="Bootstrap drift mode (step 2 uses preserve)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--cash", type=float, default=10_000.0)
    parser.add_argument("--rf", type=float, default=0.02)
    parser.add_argument("--db", default=None)
    parser.add_argument("--probe-only", action="store_true",
                        help="Run only the observed backtest (no permutations)")
    args = parser.parse_args()

    tickers = (
        [t.strip().upper() for t in args.tickers.split(",")]
        if args.tickers
        else sc.DEFAULT_UNIVERSE
    )
    n_paths = 0 if args.probe_only else args.n_paths
    lookback = resolve_lookback_years(sc.FROZEN_SPEC, args.lookback_years)

    print(
        f"step 4 (OOS permutation): tickers={tickers} "
        f"window=[{args.start}, {args.end or 'present'}) n_paths={n_paths} "
        f"lookback={lookback}y block={args.block_size} drift={args.drift} "
        f"seed={args.seed}",
        flush=True,
    )

    results = []
    for ticker in tickers:
        t0 = time.time()
        frames = sc.load_frames([ticker], sc.DATA_START, db=args.db)
        frame = frames[ticker]
        frame.name = ticker

        if n_paths == 0:
            ym = run_observed_window(
                sc.FROZEN_SPEC, frame, sc.FROZEN_ENGINE, args.start, args.end,
                lookback, args.cash, args.rf,
            )
            print(
                f"[{ticker}] observed window ({time.time() - t0:.0f}s): "
                f"{ym.n_trades} trades, PF {sc.fmt_pf(ym.profit_factor)}, "
                f"expectancy {ym.expectancy:+.0f}, maxDD {ym.max_drawdown_pct:.1f}%",
                flush=True,
            )
            for _, tr in ym.trades.iterrows():
                print(
                    f"    {str(tr['entry_time'])[:10]} → {str(tr['exit_time'])[:10]} "
                    f"pl={tr['pl']:+.0f} ({tr['pl_pct']:+.1f}%)",
                    flush=True,
                )
            continue

        result = run_window_permutation(
            sc.FROZEN_SPEC, frame, sc.FROZEN_ENGINE, args.start, args.end,
            n_paths=n_paths, lookback_years=lookback,
            block_size=args.block_size, seed=args.seed,
            cash=args.cash, risk_free_rate=args.rf,
            max_workers=args.workers, drift_mode=args.drift,
        )
        obs = result.observed
        q = (
            np.nanpercentile(result.null_pfs, [5, 25, 50, 75, 95])
            if len(result.null_pfs)
            else [np.nan] * 5
        )
        print(
            f"[{ticker}] {result.window_start} → {result.window_end} "
            f"({time.time() - t0:.0f}s): "
            f"observed {obs.n_trades} trades PF {sc.fmt_pf(obs.profit_factor)} | "
            f"null PF median "
            f"{sc.fmt_pf(float(np.nanmedian(result.null_pfs))) if len(result.null_pfs) else 'nan'} "
            f"q5/25/50/75/95 = {', '.join(f'{x:.2f}' for x in q)} | "
            f"p = {result.p_value:.3f}",
            flush=True,
        )
        results.append(result)

    if results:
        rows = []
        for r in results:
            rows.append(
                {
                    "ticker": r.ticker,
                    "window_start": r.window_start,
                    "window_end": r.window_end,
                    "lookback_years": lookback,
                    "drift_mode": args.drift,
                    "observed_trades": r.observed.n_trades,
                    "observed_pf": r.observed.profit_factor,
                    "observed_expectancy": r.observed.expectancy,
                    "null_pf_median": (
                        float(np.nanmedian(r.null_pfs)) if len(r.null_pfs) else None
                    ),
                    "null_p5": (
                        float(np.nanpercentile(r.null_pfs, 5))
                        if len(r.null_pfs)
                        else None
                    ),
                    "null_p95": (
                        float(np.nanpercentile(r.null_pfs, 95))
                        if len(r.null_pfs)
                        else None
                    ),
                    "p_value": r.p_value,
                    "n_paths": r.n_paths,
                }
            )
        out_path = sc.save_step_csv(rows, "step4_oos_perm")
        print(f"\nsaved: {out_path}", flush=True)

    print(
        "\n=== FLOW COMPLETE: review step-4 results — the OOS window's "
        "performance has now been permutation-tested like every prior step ===",
        flush=True,
    )


if __name__ == "__main__":
    main()