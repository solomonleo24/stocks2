#!/usr/bin/env python
"""Step 3/4 — Out-of-sample validation, 2025 → present (frozen config).

Runs the frozen v5 config walk-forward on full history (2007 → present, so
regression windows have warmup) and scores only trades entered on/after
``--eval-start`` (default 2025-01-01). Every validation trade is printed
individually (forensics), then the pre-registered generalization verdict
is applied against the train-era observed metrics.

Train metrics are loaded from the latest ``results/step1_train_*.csv``
(pass ``--train-csv`` to pick a specific file) when available; otherwise
the train era is recomputed on the fly (cheap — one backtest per ticker).

Usage:
    .venv/bin/python scripts/step3_oos_validation.py
    .venv/bin/python scripts/step3_oos_validation.py --tickers AAPL,MCD
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import step_common as sc

from src.validation.forward import (
    DEFAULT_EVAL_START,
    generalization_verdict,
    validation_run,
)
from src.validation.permutation import run_observed
from src.validation.report import print_verdict, validation_rows, verdict_rows


def main() -> None:
    """Run the frozen-config OOS validation and print the verdict."""
    parser = argparse.ArgumentParser(
        description="Step 3: out-of-sample validation (2025 → present)"
    )
    parser.add_argument("--tickers", default=None)
    parser.add_argument("--eval-start", default=DEFAULT_EVAL_START,
                        help="Eval window start (YYYY-MM-DD)")
    parser.add_argument("--train-csv", default=None,
                        help="Step-1 CSV with train metrics (default: latest "
                        "results/step1_train_*.csv, else recompute)")
    parser.add_argument("--cash", type=float, default=10_000.0)
    parser.add_argument("--rf", type=float, default=0.02)
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    tickers = (
        [t.strip().upper() for t in args.tickers.split(",")]
        if args.tickers
        else sc.DEFAULT_UNIVERSE
    )
    print(
        f"step 3 (OOS validation): tickers={tickers} "
        f"eval>={args.eval_start}",
        flush=True,
    )

    # Train-era reference metrics (for the verdict).
    train_csv = args.train_csv
    if train_csv is None:
        latest = sc.latest_step1_csv()
        train_csv = str(latest) if latest else None
    if train_csv:
        train = sc.load_observed_from_csv(train_csv)
        print(f"train metrics loaded from: {train_csv}", flush=True)
    else:
        print(
            "no step-1 CSV found — recomputing train-era observed metrics "
            f"({sc.TRAIN_START} → {sc.TRAIN_END}) ...",
            flush=True,
        )
        train_frames = sc.load_frames(tickers, sc.DATA_START, sc.TRAIN_END, db=args.db)
        train, _ = run_observed(
            sc.FROZEN_SPEC.build, train_frames, sc.FROZEN_ENGINE,
            cash=args.cash, risk_free_rate=args.rf,
        )

    # Frozen-config OOS run on full history.
    frames_full = sc.load_frames(tickers, sc.DATA_START, db=args.db)
    t0 = time.time()
    validation = validation_run(
        sc.FROZEN_SPEC, frames_full, sc.FROZEN_ENGINE,
        eval_start=args.eval_start, cash=args.cash, risk_free_rate=args.rf,
    )
    print(f"validation run done in {time.time() - t0:.0f}s", flush=True)

    print(
        f"\nPOOLED: {validation.n_trades} validation trades, "
        f"PF {sc.fmt_pf(validation.profit_factor)}, "
        f"expectancy {validation.expectancy:+.0f}, "
        f"worst trade {validation.worst_trade_pl_pct:+.1f}%",
        flush=True,
    )
    for ticker, report in validation.per_ticker.items():
        print(f"  [{ticker}] {report.metrics.n_trades} trades", flush=True)
        for _, tr in report.trades.iterrows():
            print(
                f"      {str(tr['entry_time'])[:10]} → {str(tr['exit_time'])[:10]} "
                f"{tr['entry_price']:.2f} → {tr['exit_price']:.2f} "
                f"pl={tr['pl']:+.0f} ({tr['pl_pct']:+.1f}%)",
                flush=True,
            )

    verdict = generalization_verdict(train, validation)
    print_verdict(verdict)

    rows = (
        validation_rows(validation, None, args.eval_start)
        + verdict_rows(verdict)
    )
    out_path = sc.save_step_csv(rows, "step3_oos")
    print(f"\nsaved: {out_path}", flush=True)
    print(
        "\n=== CHECK-IN: review the verdict before step 4 "
        "(permutation of the 2025 → present window) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()