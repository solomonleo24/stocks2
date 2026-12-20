#!/usr/bin/env python
"""Step 2/4 — Annual permutation test: target year vs. randomized years.

Protocol (``src/validation/annual.py``): run the observed backtest ONCE on
real data (strategy-required warmup ending at day 0 of the target year +
the real year, fresh capital), then N permutation paths that keep the real
warmup into day 0 and append a block-bootstrap random-walk year on the
year's real trading calendar, continuing the walk-forward as normal.
Compare test-year profit factors (one-sided p-value).

The warmup length defaults to the strategy's declared
``required_lookback_years`` (override with ``--lookback-years``).

Usage:
    # Observed probe first (fast — one run per ticker, no permutations):
    .venv/bin/python scripts/step2_annual_permutation.py \
        --tickers AAPL,MCD,NVDA --test-year 2025 --probe-only

    # Full permutation test (background recommended):
    TQDM_DISABLE=1 nohup .venv/bin/python scripts/step2_annual_permutation.py \
        --tickers AAPL,MCD,NVDA --test-year 2025 --n-paths 300 \
        > /tmp/step2_perm.log 2>&1 &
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
    run_annual_permutation,
    run_observed_year,
)


def main() -> None:
    """Parse args, run observed (+ optional permutations), print and save."""
    parser = argparse.ArgumentParser(
        description="Step 2: annual permutation test"
    )
    parser.add_argument("--tickers", default=None)
    parser.add_argument("--test-year", type=int, default=2025,
                        help="Calendar year to permutation-test (day 0 = Jan 1)")
    parser.add_argument("--n-paths", type=int, default=300,
                        help="Permutation paths per ticker (0 = probe only)")
    parser.add_argument("--lookback-years", type=int, default=None,
                        help="Warmup years (default: strategy-declared or "
                        f"{LOOKBACK_YEARS})")
    parser.add_argument("--block-size", type=int, default=20)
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
        f"step 2 (annual permutation): tickers={tickers} "
        f"year={args.test_year} n_paths={n_paths} lookback={lookback}y "
        f"block={args.block_size} seed={args.seed}",
        flush=True,
    )

    results = []
    for ticker in tickers:
        t0 = time.time()
        frames = sc.load_frames([ticker], sc.DATA_START, db=args.db)
        frame = frames[ticker]
        frame.name = ticker

        if n_paths == 0:
            ym = run_observed_year(
                sc.FROZEN_SPEC, frame, sc.FROZEN_ENGINE, args.test_year,
                lookback, args.cash, args.rf,
            )
            print(
                f"[{ticker}] observed {args.test_year} ({time.time() - t0:.0f}s): "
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

        result = run_annual_permutation(
            sc.FROZEN_SPEC, frame, sc.FROZEN_ENGINE, args.test_year,
            n_paths=n_paths, lookback_years=lookback,
            block_size=args.block_size, seed=args.seed,
            cash=args.cash, risk_free_rate=args.rf, max_workers=args.workers,
        )
        obs = result.observed
        q = (
            np.nanpercentile(result.null_pfs, [5, 25, 50, 75, 95])
            if len(result.null_pfs)
            else [np.nan] * 5
        )
        print(
            f"[{ticker}] {args.test_year} ({time.time() - t0:.0f}s): "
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
                    "test_year": r.test_year,
                    "lookback_years": lookback,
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
        out_path = sc.save_step_csv(rows, f"step2_annual_perm_{args.test_year}")
        print(f"\nsaved: {out_path}", flush=True)

    print(
        "\n=== CHECK-IN: review permutation results before step 3 "
        "(out-of-sample validation, 2025 → present) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()