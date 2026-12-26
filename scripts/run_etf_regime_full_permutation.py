"""FULL-strategy (core + options) return-shuffle permutation test.

Runs the COMPLETE field strategy — core dip-buying + put credit spreads +
enhanced LEAPS + dip-cash staging — via :func:`run_options_backtest`, and
compares the observed window against 100 return-shuffle null paths.

**Window protocol (per user request 2026-12-25):** The window is run
*without a warmup* — the strategy starts fresh with $100k at the window's
first bar. This is the honest field comparison: the shuffled paths and the
real path start from the same capital and the same first close, and the
only difference is the *order* of the window's daily returns.

Null protocol:
1. Compute the true data's daily returns between consecutive closes.
2. Shuffle the returns (random order, same return set).
3. Build a new price path from the **true starting point**.
4. Repeat 100 times, each through the full options backtester.

**Finding (2026-12-25):** With a warmup, the 2026 window is degenerate —
the 2021-2025 warmup includes the 2022 bear, dip staging depletes cash to
~$877, and the PCS sleeve (needs 10% of cash for margin) is structurally
starved. The no-warmup protocol restores the options sleeve's activity.

Usage::

    .venv/bin/python scripts/run_etf_regime_full_permutation.py \
        --tickers SPY --n-shuffles 100 --seed 42 \
        --window-start 2020-03-01 --window-end 2021-03-01

Writes ``data/etf_regime_full_shuffle_permutation.json``. Advisory /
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
from src.backtest.options_backtest import run_options_backtest
from src.strategy.etf_regime.planner import RegimeConfig
from src.validation.permutation import (
    permutation_pvalue,
    synthesize_ohlcv,
    daily_vol,
    profit_factor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etf_regime_full_perm")

CASH = 100_000.0
P_THRESHOLD = 0.10

OUTPUT_PATH = Path("data/etf_regime_full_shuffle_permutation.json")


def _window_stats(result, day0: pd.Timestamp, day1: pd.Timestamp) -> dict:
    """Extract window-scoped stats from an OptionsBacktestResult.

    Args:
        result: OptionsBacktestResult from a full run.
        day0: Window start (inclusive).
        day1: Window end (exclusive).

    Returns:
        Dict with window equity return, option trade count/PF, core trades,
        premiums, max DD.
    """
    equity = result.equity_curve
    segment = equity.loc[day0 : day1 - pd.Timedelta(days=1)]
    if len(segment) < 2:
        window_return = 0.0
    else:
        first = float(segment.iloc[0])
        last = float(segment.iloc[-1])
        window_return = (last / first - 1.0) * 100.0 if first > 0 else 0.0

    running_max = segment.cummax()
    dd = float((segment / running_max - 1.0).min() * 100.0) if len(segment) else 0.0

    # Option trades CLOSED within the window.
    opt = result.option_trades
    if len(opt):
        mask = (opt["exit_time"] >= day0) & (opt["exit_time"] < day1)
        win_opt = opt[mask]
        pls = win_opt["pl"].to_numpy(dtype=float) if len(win_opt) else np.array([])
        pf = profit_factor(pls) if len(pls) else math.nan
        n_opt = int(len(win_opt))
        short_structures = win_opt[win_opt["structure"] != "leaps"]
        premiums = float(
            (short_structures["entry_premium"] * short_structures["contracts"] * 100).sum()
        ) if len(short_structures) else 0.0
    else:
        pf = math.nan
        n_opt = 0
        premiums = 0.0

    dip_opens = pd.DatetimeIndex(result.dip_opens) if result.dip_opens else None
    n_dip_opens = (
        int(((dip_opens >= day0) & (dip_opens < day1)).sum())
        if dip_opens is not None and len(dip_opens) else 0
    )

    # Window Sharpe: annualized window return / annualized window vol
    # (rf = 0, matching the backtester's convention). Computed from the
    # window-segment equity curve so observed and null compare matched.
    bar_rets = np.diff(segment.to_numpy(dtype=float)) / segment.to_numpy(dtype=float)[:-1]
    if len(bar_rets) > 2:
        vol_ann = float(np.std(bar_rets, ddof=1) * math.sqrt(252) * 100.0)
        ann_ret = ((1.0 + window_return / 100.0) ** (252.0 / len(segment)) - 1.0) * 100.0
        sharpe = ann_ret / vol_ann if vol_ann > 0 else math.nan
    else:
        sharpe = math.nan

    return {
        "window_return_pct": window_return,
        "max_drawdown_pct": dd,
        "n_option_trades": n_opt,
        "option_profit_factor": pf,
        "premiums_collected": premiums,
        "n_dip_opens": n_dip_opens,
        "equity_final": float(equity.iloc[-1]) if len(equity) else CASH,
        "window_sharpe": sharpe,
    }


def _shuffle_worker(task: tuple) -> dict:
    """Run one shuffled-return path through the FULL options backtest.

    Args:
        task: (ticker, window_frame, real_closes, daily_sigma,
            config_kwargs, seed, shuffle_idx).

    Returns:
        Dict with shuffle_idx and window stats.
    """
    (
        ticker,
        window_frame,
        real_closes,
        daily_sigma,
        config_kwargs,
        seed,
        shuffle_idx,
    ) = task

    rng = np.random.default_rng(seed * 1_000_003 + shuffle_idx)

    # Return-shuffle null: shuffle the window's daily simple returns,
    # rebuild the path from the true starting point.
    start_price = float(real_closes[0])
    true_returns = np.diff(real_closes) / real_closes[:-1]
    shuffled_returns = rng.permutation(true_returns)
    closes = np.concatenate(
        [[start_price], start_price * np.cumprod(1.0 + shuffled_returns)]
    )

    synth = synthesize_ohlcv(closes, window_frame.index, daily_sigma, seed=seed + shuffle_idx)

    config = RegimeConfig(**config_kwargs) if config_kwargs else RegimeConfig()
    result = run_options_backtest(
        synth, config=config, ticker=ticker, cash=CASH,
    )

    day0 = window_frame.index[0]
    day1 = window_frame.index[-1] + pd.Timedelta(days=1)
    stats = _window_stats(result, day0, day1)

    return {"shuffle_idx": shuffle_idx, **stats}


def run_ticker(
    ticker: str,
    window_start: str,
    window_end: str,
    n_shuffles: int,
    seed: int,
    workers: int | None,
    config_kwargs: dict | None = None,
) -> dict:
    """Run the observed full-strategy backtest + N shuffle permutations.

    The window runs WITHOUT a warmup (fresh $100k at the first bar) —
    the honest field comparison where observed and null start matched.

    Args:
        ticker: Ticker symbol.
        window_start: Window start (inclusive, YYYY-MM-DD).
        window_end: Window end (exclusive, YYYY-MM-DD).
        n_shuffles: Number of shuffle iterations.
        seed: Base RNG seed.
        workers: Process pool size.
        config_kwargs: Optional RegimeConfig overrides.

    Returns:
        Result dict with observed metrics, null distributions, p-values.
    """
    raw = load_raw(ticker)
    frame = to_ohlcv_frame(raw)
    frame.name = ticker

    day0 = pd.Timestamp(window_start)
    day1 = pd.Timestamp(window_end)
    window = frame[(frame.index >= day0) & (frame.index < day1)]
    real_closes = window["Close"].to_numpy(dtype=float)
    logger.info(
        "%s: window %d bars [%s → %s] (no warmup, fresh $%.0fk)",
        ticker, len(window), window.index[0].date(), window.index[-1].date(), CASH / 1000,
    )

    # Step 1: observed full-strategy run (window only, no warmup).
    config = RegimeConfig(**config_kwargs) if config_kwargs else RegimeConfig()
    t0 = time.time()
    obs_result = run_options_backtest(
        window, config=config, ticker=ticker, cash=CASH,
    )
    obs_stats = _window_stats(obs_result, day0, day1)
    logger.info(
        "%s observed: window ret %+.1f%%, %d option trades (PF=%s), "
        "%d dip opens, $%.0f premiums, maxDD %.1f%% (%.0fs)",
        ticker, obs_stats["window_return_pct"], obs_stats["n_option_trades"],
        f"{obs_stats['option_profit_factor']:.2f}"
        if not math.isnan(obs_stats["option_profit_factor"]) else "nan",
        obs_stats["n_dip_opens"], obs_stats["premiums_collected"],
        obs_stats["max_drawdown_pct"], time.time() - t0,
    )

    # Step 2: N return-shuffle permutations through the FULL backtester.
    sigma = daily_vol(window)
    tasks = [
        (ticker, window, real_closes, sigma,
         config_kwargs or {}, seed, i)
        for i in range(n_shuffles)
    ]

    t0 = time.time()
    path_results: list[dict] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_shuffle_worker, tasks, chunksize=1):
                path_results.append(r)
    elapsed = time.time() - t0

    # Step 3: aggregate + p-values.
    null_rets = np.array([r["window_return_pct"] for r in path_results])
    null_opt_pfs = np.array(
        [r["option_profit_factor"] for r in path_results
         if not math.isnan(r["option_profit_factor"])]
    )
    null_premiums = np.array([r["premiums_collected"] for r in path_results])
    null_sharpe = np.array(
        [r["window_sharpe"] for r in path_results
         if not math.isnan(r["window_sharpe"])]
    )

    p_value_ret = permutation_pvalue(obs_stats["window_return_pct"], null_rets)
    p_value_premium = permutation_pvalue(obs_stats["premiums_collected"], null_premiums)
    p_value_opt_pf = permutation_pvalue(obs_stats["option_profit_factor"], null_opt_pfs)
    p_value_sharpe = permutation_pvalue(obs_stats["window_sharpe"], null_sharpe)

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
        "%s: %d shuffles in %.0fs | null sharpe med %.2f | "
        "p(ret)=%.4f p(premium)=%.4f p(optPF)=%.4f p(sharpe)=%.4f",
        ticker, n_shuffles, elapsed,
        np.median(null_sharpe) if len(null_sharpe) else float("nan"),
        p_value_ret, p_value_premium, p_value_opt_pf, p_value_sharpe,
    )

    return {
        "ticker": ticker,
        "window": [window_start, window_end],
        "n_shuffles": n_shuffles,
        "observed": obs_stats,
        "null_window_return_pct": _summary(null_rets),
        "null_option_profit_factor": _summary(null_opt_pfs),
        "null_premiums_collected": _summary(null_premiums),
        "null_window_sharpe": _summary(null_sharpe),
        "p_value_return": p_value_ret,
        "p_value_premium": p_value_premium,
        "p_value_option_pf": p_value_opt_pf,
        "p_value_sharpe": p_value_sharpe,
        "passed_return": bool(p_value_ret < P_THRESHOLD),
        "passed_premium": bool(p_value_premium < P_THRESHOLD),
        "passed_sharpe": bool(p_value_sharpe < P_THRESHOLD),
        "elapsed_sec": round(elapsed, 1),
        "per_shuffle": path_results,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=["SPY"])
    parser.add_argument("--window-start", default="2020-03-01")
    parser.add_argument("--window-end", default="2021-03-01")
    parser.add_argument("--n-shuffles", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=str, default=str(OUTPUT_PATH))
    args = parser.parse_args(argv)

    logger.info(
        "ETF-regime FULL strategy shuffle permutation: tickers=%s n=%d "
        "window=[%s, %s) (no warmup)",
        args.tickers, args.n_shuffles, args.window_start, args.window_end,
    )

    results = []
    for ticker in args.tickers:
        try:
            r = run_ticker(
                ticker, args.window_start, args.window_end,
                args.n_shuffles, args.seed, args.workers,
            )
            results.append(r)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s: FAILED — %s", ticker, exc, exc_info=True)
            results.append({"ticker": ticker, "error": str(exc)})

    payload = {
        "protocol": {
            "strategy": "FULL: core + PCS + LEAPS + dip-cash (run_options_backtest)",
            "null": "return-shuffle: true window returns shuffled, path rebuilt "
                    "from true starting point, run through full options backtester",
            "window_mode": "no warmup — fresh capital at window start (matched observed/null)",
            "window": [args.window_start, args.window_end],
            "n_shuffles": args.n_shuffles,
            "seed": args.seed,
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

    print("\n=== ETF-Regime FULL Strategy — Shuffle Permutation Summary ===")
    print(f"{'Ticker':<7} {'ObsSharpe':>9} {'NullShMed':>9} {'NullSh95':>8} "
          f"{'p(sharpe)':>9} {'Pass':>5} {'ObsRet%':>8} {'p(ret)':>8} {'p(prem)':>8}")
    for r in results:
        if "error" in r:
            print(f"{r['ticker']:<7} ERROR: {r['error']}")
            continue
        o = r["observed"]
        ns = r["null_window_sharpe"]
        print(
            f"{r['ticker']:<7} "
            f"{o['window_sharpe']:>9.2f} "
            f"{(ns['q50'] if ns['q50'] is not None else float('nan')):>9.2f} "
            f"{(ns['q95'] if ns['q95'] is not None else float('nan')):>8.2f} "
            f"{r['p_value_sharpe']:>9.3f} "
            f"{('YES' if r['passed_sharpe'] else 'no'):>5} "
            f"{o['window_return_pct']:>8.1f} "
            f"{r['p_value_return']:>8.3f} "
            f"{r['p_value_premium']:>8.3f}"
        )
    print("\nNote: FULL strategy = core dip-buying + PCS + LEAPS + dip staging.")
    print("Window runs WITHOUT warmup (fresh capital) — matched observed/null.")
    print("Null paths shuffle the true window returns, rebuilt from true start.")
    return 0


if __name__ == "__main__":
    sys.exit(main())