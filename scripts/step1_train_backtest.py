#!/usr/bin/env python
"""Step 1/4 — Train-era portfolio backtest (2007–2024), observed only.

Runs the frozen v5 config walk-forward on real data for every ticker as a
single portfolio — equal cash sleeves (default $10,000 per ticker),
sleeves trading independently, results aggregated into one equity curve —
and reports portfolio-level plus per-ticker metrics. No permutations
run here.

Outputs:
- ``results/step1_train_<ts>.csv``      — per-ticker trade metrics
  (consumed by step 3 for the generalization verdict).
- ``results/step1_portfolio_<ts>.csv``  — portfolio + per-ticker stats
  (return vs. equal-weight buy & hold, Sharpe, DD, exposure).

Usage:
    .venv/bin/python scripts/step1_train_backtest.py
    .venv/bin/python scripts/step1_train_backtest.py --tickers AAPL,MCD
"""

from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np

import step_common as sc

from src.backtest.portfolio import run_portfolio
from src.validation.permutation import (
    ObservedMetrics,
    profit_factor,
    trade_metrics,
)


def main() -> None:
    """Run the observed train-era portfolio backtest and save artifacts."""
    parser = argparse.ArgumentParser(
        description="Step 1: train-era portfolio backtest"
    )
    parser.add_argument("--tickers", default=None, help="Comma-separated tickers")
    parser.add_argument("--start", default=sc.DATA_START)
    parser.add_argument("--end", default=sc.TRAIN_END)
    parser.add_argument("--cash", type=float, default=10_000.0,
                        help="Cash sleeve per ticker ($)")
    parser.add_argument("--rf", type=float, default=0.02)
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    tickers = (
        [t.strip().upper() for t in args.tickers.split(",")]
        if args.tickers
        else sc.DEFAULT_UNIVERSE
    )
    print(
        f"step 1 (train portfolio backtest): tickers={tickers} "
        f"window=[{args.start}, {args.end}] cash=${args.cash:,.0f}/ticker",
        flush=True,
    )

    frames = sc.load_frames(tickers, args.start, args.end, db=args.db)
    t0 = time.time()
    portfolio = run_portfolio(
        sc.FROZEN_SPEC.build,
        frames,
        sc.FROZEN_ENGINE,
        cash_per_ticker=args.cash,
        risk_free_rate=args.rf,
    )
    print(f"portfolio run done in {time.time() - t0:.0f}s", flush=True)

    # --- Portfolio headline ---
    s = portfolio.stats
    print(
        f"\nPORTFOLIO ({len(tickers)} sleeves × ${args.cash:,.0f}): "
        f"{s['return_pct']:+.1f}% vs equal-weight B&H "
        f"{portfolio.benchmark_return_pct:+.1f}% | "
        f"ann. {s['annualized_return_pct']:+.1f}%, "
        f"sharpe {s['sharpe']:.2f}, "
        f"rf-adj sharpe "
        f"{portfolio.rf_adjusted_sharpe:.2f}, "
        f"maxDD {s['max_drawdown_pct']:.1f}%, "
        f"exposure {s['exposure_pct']:.1f}%",
        flush=True,
    )
    print(
        f"  {s['n_trades']} trades, win rate {s['win_rate_pct']:.0f}%, "
        f"final equity ${s['equity_final']:,.0f} "
        f"(start ${args.cash * len(tickers):,.0f})",
        flush=True,
    )

    # --- Per-ticker trade metrics (step-3-compatible CSV) ---
    per_ticker = {t: trade_metrics(r) for t, r in portfolio.per_ticker.items()}
    all_pls = np.array(
        [
            pl
            for r in portfolio.per_ticker.values()
            for pl in (r.trades["pl"].tolist() if len(r.trades) else [])
        ]
    )
    worst_pct = min(
        (
            tm.worst_trade_pl_pct
            for tm in per_ticker.values()
            if not math.isnan(tm.worst_trade_pl_pct)
        ),
        default=math.nan,
    )
    observed = ObservedMetrics(
        per_ticker=per_ticker,
        pooled_profit_factor=profit_factor(all_pls),
        pooled_expectancy=float(all_pls.mean()) if len(all_pls) else 0.0,
        worst_trade_pl_pct=worst_pct,
        max_drawdown_pct=min(tm.max_drawdown_pct for tm in per_ticker.values()),
        n_trades=int(sum(tm.n_trades for tm in per_ticker.values())),
    )

    print(
        f"\nPOOLED trades: {observed.n_trades}, "
        f"PF {sc.fmt_pf(observed.pooled_profit_factor)}, "
        f"expectancy {observed.pooled_expectancy:+.0f}, "
        f"worst trade {observed.worst_trade_pl_pct:+.1f}%",
        flush=True,
    )
    for ticker, result in portfolio.per_ticker.items():
        tm = per_ticker[ticker]
        print(
            f"  [{ticker}] {result.stats['return_pct']:+8.1f}% "
            f"(B&H {result.benchmark_return_pct:+9.1f}%) | "
            f"{tm.n_trades} trades, PF {sc.fmt_pf(tm.profit_factor)}, "
            f"maxDD {tm.max_drawdown_pct:.1f}%, "
            f"exposure {result.stats['exposure_pct']:.0f}%",
            flush=True,
        )

    metrics_path = sc.save_step_csv(
        sc.train_metrics_rows(observed), "step1_train"
    )
    portfolio_path = sc.save_step_csv(
        sc.portfolio_rows(portfolio), "step1_portfolio"
    )
    print(f"\nsaved: {metrics_path}", flush=True)
    print(f"saved: {portfolio_path}", flush=True)
    print(
        "\n=== CHECK-IN: review portfolio metrics before step 2 "
        "(permutation of a target year) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()