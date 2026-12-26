"""Return-shuffle permutation test for the ETF-regime core sleeve.

Null protocol (per user request 2026-12-25, replacing the block-bootstrap
approach):

1. Compute the true data's daily returns between consecutive closes.
2. Shuffle the returns (random order — same return set, destroyed order).
3. Build a new price path by compounding the shuffled returns from the
   **true starting point**.

Each of the N iterations is one such shuffle-and-rebuild. The real warmup
is kept, so the band state and account at day 0 match the observed run —
the only difference between observed and null is the *timing* of the
window's returns.

This is the honest timing-skill null: it preserves each day's exact
return (vol clustering aside) but randomizes WHEN it happened, so any
observed edge must come from the strategy's reaction to price *sequence*,
not from the returns themselves.

Usage::

    .venv/bin/python scripts/run_etf_regime_shuffle_permutation.py \
        --tickers SPY --n-shuffles 100 --seed 42

Writes ``data/etf_regime_core_shuffle_permutation.json``. Advisory /
research only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.engine import run_backtest
from src.strategy.etf_regime.strategy import EtfRegimeStrategy
from src.validation.annual import (
    window_bounds,
    warmup_window,
    observed_window_frame,
    window_metrics,
)
from src.validation.permutation import (
    permutation_pvalue,
    synthesize_ohlcv,
    daily_vol,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etf_regime_shuffle")

WINDOW_START = "2026-01-01"
WINDOW_END = "2026-12-24"  # exclusive; last real bar 2026-12-23
LOOKBACK_YEARS = 5  # strategy's declared lookback (warmup)
CASH = 100_000.0
P_THRESHOLD = 0.10

OUTPUT_PATH = Path("data/etf_regime_core_shuffle_permutation.json")


def _shuffle_worker(task: tuple) -> dict:
    """Run one shuffled-return path through the engine (worker).

    Args:
        task: (ticker, warm, real_window_closes, real_window_index,
            real_window_opens/highs/lows/volumes, daily_sigma, seed,
            shuffle_idx).

    Returns:
        Dict with shuffle_idx, profit_factor, expectancy, strategy_return_pct,
        buy_hold_return_pct, excess_return_pct, max_drawdown_pct, n_trades.
    """
    (
        ticker,
        warm,
        real_closes,
        index,
        daily_sigma,
        seed,
        shuffle_idx,
    ) = task

    rng = np.random.default_rng(seed * 1_000_003 + shuffle_idx)

    # Return-shuffle null (per user protocol, 2026-12-25):
    #   1. Compute the true data's returns between consecutive points.
    #   2. Shuffle the returns (random order, same return set).
    #   3. Build a new price path from the TRUE starting point by
    #      compounding the shuffled returns.
    # Anchored at the window's first true close so every null path starts
    # where the real window starts (the warmup before it is identical to
    # the observed run, so day-0 band state and account match too).
    start_price = float(real_closes[0])
    true_returns = np.diff(real_closes) / real_closes[:-1]
    shuffled_returns = rng.permutation(true_returns)
    closes = np.concatenate([[start_price], start_price * np.cumprod(1.0 + shuffled_returns)])

    frame = synthesize_ohlcv(closes, index, daily_sigma, seed=seed + shuffle_idx)
    full = pd.concat([warm, frame])

    day0 = pd.Timestamp(WINDOW_START)
    day1 = pd.Timestamp(WINDOW_END)

    result = run_backtest(
        EtfRegimeStrategy(),
        full,
        ticker=ticker,
        cash=CASH,
    )
    ym = window_metrics(result, day0, day1, frame=full)

    return {
        "shuffle_idx": shuffle_idx,
        "n_trades": ym.n_trades,
        "profit_factor": ym.profit_factor,
        "expectancy": ym.expectancy,
        "strategy_return_pct": ym.strategy_return_pct,
        "buy_hold_return_pct": ym.buy_hold_return_pct,
        "excess_return_pct": ym.excess_return_pct,
        "max_drawdown_pct": ym.max_drawdown_pct,
    }


def run_ticker(
    ticker: str,
    n_shuffles: int,
    seed: int,
    workers: int | None,
) -> dict:
    """Run the observed backtest + N point-shuffle permutations for one ticker.

    Args:
        ticker: Ticker symbol.
        n_shuffles: Number of shuffle iterations.
        seed: Base RNG seed.
        workers: Process pool size.

    Returns:
        Result dict with observed metrics, null distribution, p-values.
    """
    raw = load_raw(ticker)
    frame = to_ohlcv_frame(raw)
    frame.name = ticker
    logger.info(
        "%s: %d bars %s -> %s",
        ticker, len(frame), frame.index[0].date(), frame.index[-1].date(),
    )

    day0, day1 = window_bounds(WINDOW_START, WINDOW_END)
    warm = warmup_window(frame, day0, LOOKBACK_YEARS)
    real_window = frame[(frame.index >= day0) & (frame.index < day1)]
    real_closes = real_window["Close"].to_numpy(dtype=float)
    n_window_bars = len(real_window)
    logger.info(
        "%s: warmup %d bars, window %d bars [%s → %s]",
        ticker, len(warm), n_window_bars,
        real_window.index[0].date(), real_window.index[-1].date(),
    )

    # Step 1: observed run (real warmup + real window).
    obs_frame = observed_window_frame(frame, day0, day1, LOOKBACK_YEARS)
    result = run_backtest(EtfRegimeStrategy(), obs_frame, ticker=ticker, cash=CASH)
    ym = window_metrics(result, day0, day1, frame=obs_frame)
    logger.info(
        "%s observed: %d trades, ret %.1f%% vs B&H %.1f%% (excess %+.1f%%), "
        "PF=%s, maxDD=%.1f%%",
        ticker, ym.n_trades, ym.strategy_return_pct, ym.buy_hold_return_pct,
        ym.excess_return_pct,
        f"{ym.profit_factor:.2f}" if not math.isnan(ym.profit_factor) else "nan",
        ym.max_drawdown_pct,
    )

    # Step 2: N point-shuffle permutations.
    sigma = daily_vol(real_window)
    tasks = [
        (
            ticker,
            warm,
            real_closes,
            real_window.index,
            sigma,
            seed,
            i,
        )
        for i in range(n_shuffles)
    ]

    t0 = time.time()
    path_results: list[dict] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_shuffle_worker, tasks, chunksize=1):
                path_results.append(r)
    elapsed = time.time() - t0

    # Step 3: aggregate null distributions.
    null_rets = np.array([r["strategy_return_pct"] for r in path_results])
    null_excess = np.array([r["excess_return_pct"] for r in path_results])
    null_pfs = np.array(
        [r["profit_factor"] for r in path_results if not math.isnan(r["profit_factor"])]
    )

    p_value_ret = permutation_pvalue(ym.strategy_return_pct, null_rets)
    p_value_excess = permutation_pvalue(ym.excess_return_pct, null_excess)
    p_value_pf = permutation_pvalue(ym.profit_factor, null_pfs)

    def _summary(arr: np.ndarray) -> dict:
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

    logger.info(
        "%s: %d shuffles in %.0fs | null ret med=%.1f%% [%.1f, %.1f] | "
        "p(ret)=%.4f p(excess)=%.4f p(PF)=%.4f",
        ticker, n_shuffles, elapsed,
        null_rets.mean() if len(null_rets) else float("nan"),
        np.quantile(null_rets, 0.05) if len(null_rets) else float("nan"),
        np.quantile(null_rets, 0.95) if len(null_rets) else float("nan"),
        p_value_ret, p_value_excess, p_value_pf,
    )

    return {
        "ticker": ticker,
        "window": [WINDOW_START, WINDOW_END],
        "n_shuffles": n_shuffles,
        "observed": {
            "n_trades": ym.n_trades,
            "profit_factor": ym.profit_factor,
            "expectancy": ym.expectancy,
            "max_drawdown_pct": ym.max_drawdown_pct,
            "strategy_return_pct": ym.strategy_return_pct,
            "buy_hold_return_pct": ym.buy_hold_return_pct,
            "excess_return_pct": ym.excess_return_pct,
        },
        "null_return_pct": _summary(null_rets),
        "null_excess_return_pct": _summary(null_excess),
        "null_pf": _summary(null_pfs),
        "p_value_return": p_value_ret,
        "p_value_excess": p_value_excess,
        "p_value_pf": p_value_pf,
        "passed_return": bool(p_value_ret < P_THRESHOLD),
        "passed_excess": bool(p_value_excess < P_THRESHOLD),
        "elapsed_sec": round(elapsed, 1),
        "per_shuffle": path_results,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=["SPY"])
    parser.add_argument("--n-shuffles", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=str, default=str(OUTPUT_PATH))
    args = parser.parse_args(argv)

    logger.info(
        "ETF-regime core SHUFFLE permutation: tickers=%s n=%d seed=%d window=[%s, %s)",
        args.tickers, args.n_shuffles, args.seed, WINDOW_START, WINDOW_END,
    )

    results = []
    for ticker in args.tickers:
        try:
            r = run_ticker(ticker, args.n_shuffles, args.seed, args.workers)
            results.append(r)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s: FAILED — %s", ticker, exc)
            results.append({"ticker": ticker, "error": str(exc)})

    payload = {
        "protocol": {
            "strategy": "EtfRegimeStrategy (core sleeve)",
            "null": "point-shuffle of real window daily returns (timing null)",
            "window": [WINDOW_START, WINDOW_END],
            "n_shuffles": args.n_shuffles,
            "seed": args.seed,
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

    print("\n=== ETF-Regime Core — Shuffle Permutation Summary ===")
    print(f"{'Ticker':<7} {'Trades':>6} {'ObsRet%':>8} {'B&H%':>8} "
          f"{'Excess%':>8} {'NullRetMed%':>11} {'NullRet95%':>11} "
          f"{'p(ret)':>8} {'Pass':>5}")
    for r in results:
        if "error" in r:
            print(f"{r['ticker']:<7} ERROR: {r['error']}")
            continue
        o = r["observed"]
        nr = r["null_return_pct"]
        print(
            f"{r['ticker']:<7} {o['n_trades']:>6} "
            f"{o['strategy_return_pct']:>8.1f} "
            f"{o['buy_hold_return_pct']:>8.1f} "
            f"{o['excess_return_pct']:>8.1f} "
            f"{(nr['q50'] if nr['q50'] is not None else float('nan')):>11.1f} "
            f"{(nr['q95'] if nr['q95'] is not None else float('nan')):>11.1f} "
            f"{r['p_value_return']:>8.3f} "
            f"{('YES' if r['passed_return'] else 'no'):>5}"
        )
    print("\nNote: null paths = true window returns shuffled, rebuilt from the")
    print("true starting point (100 iterations). A pass means the strategy's")
    print("reaction to the return SEQUENCE adds edge beyond the return set.")
    return 0


if __name__ == "__main__":
    sys.exit(main())