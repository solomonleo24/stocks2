"""Permutation test for the ETF-regime CORE sleeve (EtfRegimeStrategy).

Protocol (pre-registered, per user request 2026-12-25):

- **Universe:** SPY, AAPL, MSFT, GOOGL, NVDA, AMZN (well-known names;
  META excluded — only ~6 months of cached history).
- **Test window:** 2026-01-01 → 2026-12-24 (1 year, updated 2026-12-25
  per request — the previous 2021–2026 5-year window was too slow).
- **Observed:** real warmup (5y, the strategy's declared lookback) + real
  window, one fresh-capital walk-forward run per ticker.
- **Null:** 200 paths per ticker. Each path = the *same real warmup*
  (band state + account at day 0 match the observed run) + a window of
  20-day block-bootstrap log returns resampled from the pre-day-0 pool
  (drift preserved) — i.e. 200 shufflings of the backtest data's return
  blocks, run through the untouched engine.
- **Statistics:** window profit factor, window equity return, and
  excess return vs same-window buy & hold; one-sided Phipson–Smyth
  p-values.

**Note on the core sleeve (found in smoke testing, 2026-12-25):** the
core signal is BUY at ≤ −1.5σ with SELL only on a negative-slope trend
gate. The engine records a *closed trade* only on a SELL, and in a
drift-preserved universe the fitted 5y slope stays positive — so the
core sleeve is structurally buy-and-hold-on-dips with **zero closed
trades** on real data (SPY 2021–2025: 133 BUY signals, 0 SELLs, 0
closed trades). Profit factor is therefore undefined for the observed
run, and the meaningful comparison is the **window equity return /
excess return vs buy & hold**. PF columns are kept for protocol
completeness but are informational only for this strategy.

Usage::

    .venv/bin/python scripts/run_etf_regime_permutation.py \
        [--tickers SPY AAPL MSFT GOOGL NVDA AMZN] \
        [--n-paths 200] [--seed 42] [--drift-mode preserve]

Writes ``data/etf_regime_core_permutation.json``. Advisory / research only
— never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.strategy.etf_regime.strategy import EtfRegimeStrategy
from src.validation.annual import run_window_permutation
from src.validation.permutation import StrategySpec

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etf_regime_perm")

# Pre-registered protocol constants.
WINDOW_START = "2026-01-01"
WINDOW_END = "2026-12-24"  # exclusive; last real bar is 2026-12-23
DEFAULT_TICKERS = ["SPY", "AAPL", "MSFT", "GOOGL", "NVDA", "AMZN"]
DEFAULT_N_PATHS = 200
LOOKBACK_YEARS = 5  # EtfRegimeStrategy.required_lookback_years (warmup)
CASH = 100_000.0    # SPY is the trading vehicle at $100k (skill convention)
P_THRESHOLD = 0.10  # validation-plan gate

OUTPUT_PATH = Path("data/etf_regime_core_permutation.json")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Returns:
        Parsed-argument parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--n-paths", type=int, default=DEFAULT_N_PATHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--drift-mode",
        choices=("preserve", "zero"),
        default="preserve",
        help="Bootstrap drift mode: preserve keeps the historical drift "
        "(default, matches prior turtle protocol); zero mean-subtracts.",
    )
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=str, default=str(OUTPUT_PATH))
    return parser


def run_ticker(
    ticker: str,
    n_paths: int,
    seed: int,
    drift_mode: str,
    block_size: int,
    workers: int | None,
) -> dict:
    """Run the full observed-vs-null permutation test for one ticker.

    Args:
        ticker: Ticker symbol.
        n_paths: Number of bootstrap paths.
        seed: Base RNG seed.
        drift_mode: ``"preserve"`` or ``"zero"``.
        block_size: Bootstrap block length in trading days.
        workers: Process pool size (None = CPU count).

    Returns:
        JSON-serializable result dict for the ticker.
    """
    raw = load_raw(ticker)
    frame = to_ohlcv_frame(raw)
    frame.name = ticker
    logger.info(
        "%s: %d bars %s -> %s", ticker, len(frame), frame.index[0].date(), frame.index[-1].date()
    )

    spec = StrategySpec(cls=EtfRegimeStrategy, params={})
    t0 = time.time()
    result = run_window_permutation(
        spec,
        frame,
        engine_kwargs={},
        start=WINDOW_START,
        end=WINDOW_END,
        n_paths=n_paths,
        lookback_years=LOOKBACK_YEARS,
        block_size=block_size,
        seed=seed,
        cash=CASH,
        max_workers=workers,
        drift_mode=drift_mode,
    )
    elapsed = time.time() - t0

    obs = result.observed
    null_pfs = result.null_pfs
    null_excess = result.null_excess_returns

    def _null_summary(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0, "mean": None, "std": None, "q05": None, "q50": None, "q95": None}
        return {
            "n": int(len(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "q05": float(np.quantile(arr, 0.05)),
            "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95)),
        }

    return {
        "ticker": ticker,
        "window": [result.window_start, result.window_end],
        "n_paths": n_paths,
        "observed": {
            "n_trades": obs.n_trades,
            "profit_factor": obs.profit_factor,
            "expectancy": obs.expectancy,
            "max_drawdown_pct": obs.max_drawdown_pct,
            "strategy_return_pct": obs.strategy_return_pct,
            "buy_hold_return_pct": obs.buy_hold_return_pct,
            "excess_return_pct": obs.excess_return_pct,
        },
        "null_pf": _null_summary(null_pfs),
        "null_excess_return_pct": _null_summary(null_excess),
        "p_value_pf": result.p_value,
        "p_value_excess": result.p_value_excess,
        "passed_pf": bool(result.p_value < P_THRESHOLD),
        "passed_excess": bool(result.p_value_excess < P_THRESHOLD),
        "elapsed_sec": round(elapsed, 1),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point: run permutation tests for all tickers, write JSON.

    Args:
        argv: CLI arguments (default: sys.argv).

    Returns:
        Process exit code (0 = ran to completion).
    """
    args = build_parser().parse_args(argv)
    logger.info(
        "ETF-regime core permutation: tickers=%s n_paths=%d drift=%s window=[%s, %s)",
        args.tickers, args.n_paths, args.drift_mode, WINDOW_START, WINDOW_END,
    )

    results = []
    for ticker in args.tickers:
        try:
            r = run_ticker(
                ticker, args.n_paths, args.seed, args.drift_mode,
                args.block_size, args.workers,
            )
            results.append(r)
            obs = r["observed"]
            logger.info(
                "%s: %d closed trades, ret %.1f%% vs B&H %.1f%% "
                "(excess %+.1f%%) | p_excess=%.4f (%.0fs)",
                ticker, obs["n_trades"], obs["strategy_return_pct"],
                obs["buy_hold_return_pct"], obs["excess_return_pct"],
                r["p_value_excess"], r["elapsed_sec"],
            )
        except Exception as exc:  # noqa: BLE001 — keep going across tickers
            logger.error("%s: FAILED — %s", ticker, exc)
            results.append({"ticker": ticker, "error": str(exc)})

    payload = {
        "protocol": {
            "strategy": "EtfRegimeStrategy (core sleeve)",
            "window": [WINDOW_START, WINDOW_END],
            "n_paths": args.n_paths,
            "seed": args.seed,
            "drift_mode": args.drift_mode,
            "block_size": args.block_size,
            "lookback_years": LOOKBACK_YEARS,
            "cash": CASH,
            "p_threshold": P_THRESHOLD,
            "generated": pd.Timestamp.now(tz="UTC").isoformat(),
        },
        "results": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Wrote %s", out)

    # Console summary table.
    print("\n=== ETF-Regime Core — Permutation Summary "
          f"({args.n_paths} paths, drift={args.drift_mode}) ===")
    print(f"{'Ticker':<7} {'Trades':>6} {'ObsRet%':>8} {'B&H%':>8} "
          f"{'Excess%':>8} {'NullExMed%':>10} {'NullEx95%':>9} "
          f"{'p(excess)':>9} {'Pass':>5}")
    for r in results:
        if "error" in r:
            print(f"{r['ticker']:<7} ERROR: {r['error']}")
            continue
        o = r["observed"]
        nex = r["null_excess_return_pct"]
        print(
            f"{r['ticker']:<7} {o['n_trades']:>6} "
            f"{o['strategy_return_pct']:>8.1f} "
            f"{o['buy_hold_return_pct']:>8.1f} "
            f"{o['excess_return_pct']:>8.1f} "
            f"{(nex['q50'] if nex['q50'] is not None else float('nan')):>10.1f} "
            f"{(nex['q95'] if nex['q95'] is not None else float('nan')):>9.1f} "
            f"{r['p_value_excess']:>9.3f} "
            f"{('YES' if r['passed_excess'] else 'no'):>5}"
        )
    print("\nNote: core sleeve = buy-on-dips + trend-gate exits; zero closed")
    print("trades is structural (positive-slope drift never trips the gate).")
    print("Primary comparison: excess return vs same-window buy & hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())