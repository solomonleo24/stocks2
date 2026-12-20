#!/usr/bin/env python
"""Backtest matrix runner — edit CONFIG/VARIANTS, run, observe.

Usage:
    # Foreground:
    .venv/bin/python scripts/backtest_matrix.py

    # Background (observe with: tail -f /tmp/bt_matrix.log):
    TQDM_DISABLE=1 nohup .venv/bin/python scripts/backtest_matrix.py \
        > /tmp/bt_matrix.log 2>&1 &

    # Override tickers/window without editing:
    .venv/bin/python scripts/backtest_matrix.py --tickers AAPL,NVDA --start 2010-01-01

Each run prints one CSV-ish row as it completes, then a summary table is
printed and the full results are saved to ``results/backtest_<ts>.csv``.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Quiet the tqdm progress bars before backtesting imports.
os.environ.setdefault("TQDM_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.engine import run_backtest
from src.signals.log_regression_bands import LogRegressionBandsStrategy
from src.signals.regression_bands import RegressionBandsStrategy

# ---------------------------------------------------------------------------
# EDIT BETWEEN RUNS
# ---------------------------------------------------------------------------

CONFIG = {
    # Universe. Survivor check: top-5 megacaps + earlier sample.
    "tickers": ["AAPL", "GOOGL", "NVDA", "MSFT", "AMZN", "AMD", "MCD", "ADBE"],
    "start": "2007-01-01",     # don't reach back to the 1980s
    "cash": 10_000,            # starting paper capital ($)
    "risk_free_rate": 0.02,    # for rf-adjusted Sharpe
    "db": None,                # None = default data/stocks.db
    "position_fraction": 1.0,
}

# Each variant: strategy class + kwargs, plus engine execution kwargs.
VARIANTS = [
    {
        "name": "10y -2.5σ (prev)",
        "strategy": dict(
            cls=LogRegressionBandsStrategy,
            window_years=10.0,
            buy_below_sigma=2.5,
            sell_above_sigma=2.0,
            require_ema_reclaim=True,
        ),
        "engine": dict(tp_half_sigma=2.0, tp_full_sigma=None, target_vol=0.15),
    },
    {
        "name": "5y -2.5σ (new)",
        "strategy": dict(
            cls=LogRegressionBandsStrategy,
            window_years=5.0,
            buy_below_sigma=2.5,
            sell_above_sigma=2.0,
            require_ema_reclaim=True,
        ),
        "engine": dict(tp_half_sigma=2.0, tp_full_sigma=None, target_vol=0.15),
    },
]

# ---------------------------------------------------------------------------
# Runner (no edits needed below this line)
# ---------------------------------------------------------------------------


def rnd(value, nd: int = 1):
    """Round a possibly-None stat for display."""
    return round(value, nd) if value is not None else None


def run_variant(ticker: str, variant: dict, config: dict):
    """Run one variant on one ticker with fresh strategy state.

    Args:
        ticker: Stock ticker symbol.
        variant: Variant dict from VARIANTS.
        config: Global CONFIG dict (possibly CLI-overridden).

    Returns:
        (row dict, BacktestResult).
    """
    params = {k: v for k, v in variant["strategy"].items() if k != "cls"}
    strategy = variant["strategy"]["cls"](**params)
    raw = load_raw(ticker, db_path=config["db"], start_date=config["start"])
    df = to_ohlcv_frame(raw)
    result = run_backtest(
        strategy,
        df,
        ticker=ticker,
        cash=config["cash"],
        position_fraction=config["position_fraction"],
        risk_free_rate=config["risk_free_rate"],
        **variant["engine"],
    )
    row = {
        "variant": variant["name"],
        "ticker": ticker,
        "return %": rnd(result.stats["return_pct"]),
        "B&H %": rnd(result.benchmark_return_pct, 0),
        "sharpe_rf": rnd(result.rf_adjusted_sharpe, 2),
        "maxDD %": rnd(result.stats["max_drawdown_pct"]),
        "trades": result.stats["n_trades"],
        "win %": rnd(result.stats["win_rate_pct"], 0),
        "expo %": rnd(result.stats["exposure_pct"], 0),
    }
    return row, result


def main() -> None:
    """Run the full variant × ticker matrix and save results."""
    parser = argparse.ArgumentParser(description="Backtest matrix runner")
    parser.add_argument("--tickers", default=None,
                        help="Comma-separated tickers (overrides CONFIG)")
    parser.add_argument("--start", default=None,
                        help="Start date YYYY-MM-DD (overrides CONFIG)")
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.tickers:
        config["tickers"] = [t.strip().upper() for t in args.tickers.split(",")]
    if args.start:
        config["start"] = args.start

    print(f"config: {config}")
    print(f"variants: {[v['name'] for v in VARIANTS]}\n", flush=True)

    rows = []
    for variant in VARIANTS:
        for ticker in config["tickers"]:
            t0 = time.time()
            row, _ = run_variant(ticker, variant, config)
            rows.append(row)
            print(f"[{time.time() - t0:5.1f}s] {row}", flush=True)

    table = pd.DataFrame(rows)
    print("\n=== SUMMARY ===")
    print(table.to_string(index=False), flush=True)

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"backtest_{datetime.now():%Y%m%d_%H%M%S}.csv"
    table.to_csv(out_path, index=False)
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()