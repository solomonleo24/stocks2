"""Permutation testing for the turtle_rev oscillator backtest.

Block-bootstrap nulls of the 5m price path: log returns are resampled in
fixed-size blocks (default 78 bars = one trading day, preserving intraday
structure and vol clustering) to build synthetic close paths, which are
injected into :func:`run_osc_backtest` via ``close_ov``. The real daily
ADX tape is kept — the null reshuffles price *timing*, not the regime.

This is the 5m-bar companion of :mod:`src.validation.permutation` (which
bootstraps daily returns for the signal-strategy engine). Verdict
convention matches the validation plan: profit factor is the primary
statistic, one-sided Phipson–Smyth p-value against the null distribution.

``--drift-mode zero`` (default) mean-subtracts returns first — the honest
null testing timing/selection skill beyond riding the drift everyone gets
from buy-and-hold. ``--drift-mode preserve`` keeps the historical drift.

Advisory / research only — never places orders (AGENTS.md).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.strategy.turtle_rev.backtest import run_osc_backtest
from src.strategy.turtle_rev.features import compute_adx, map_adx_to_index
from src.validation.permutation import PF_CAP, permutation_pvalue, profit_factor

#: 5m bars per block — one trading day (6.5h x 60 / 5).
BARS_PER_BLOCK = 78

#: Realistic-pricing preset (VRP x1.15, 3%/9% spreads, short-DTE skew,
#: trading-minute clock) — the verdict mode for this harness.
REALISTIC_KWARGS = dict(
    VRP_MULT=1.15,
    SKEW_SLOPE=0.5,
    SPREAD_LONG=0.03,
    SPREAD_SHORT=0.09,
    SPREAD_SHORT_DTE=7,
    TRADING_CLOCK_MAX_DTE=2,
)

# Per-process cache: ticker CSV path -> (close, mapped daily ADX). Loading
# + Wilder ADX is wasted work when a pool worker runs hundreds of paths on
# the same ticker.
_CACHE: dict[str, tuple[pd.Series, pd.Series]] = {}


def load_ticker(path: str) -> tuple[pd.Series, pd.Series]:
    """Load a 5m bar CSV and compute the mapped daily ADX(14) tape.

    Args:
        path: Path to a 5m OHLCV CSV (Datetime/Open/High/Low/Close/Volume;
            mixed DST offsets are normalized to America/New_York).

    Returns:
        (close, adx_5m) — 5m close series and daily Wilder ADX(14) mapped
        onto the 5m index by date + ffill.
    """
    if path in _CACHE:
        return _CACHE[path]
    df = pd.read_csv(path)
    df["Datetime"] = (
        pd.to_datetime(df["Datetime"], utc=True).dt.tz_convert("America/New_York")
    )
    df = df.set_index("Datetime").sort_index()
    close = df["Close"]
    daily = df.groupby(df.index.normalize()).agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna()
    adx = compute_adx(daily["High"], daily["Low"], daily["Close"], period=14)
    adx_5m = map_adx_to_index(adx, close.index)
    _CACHE[path] = (close, adx_5m)
    return close, adx_5m


def bootstrap_5m_returns(
    close: pd.Series,
    n_paths: int,
    block_size: int = BARS_PER_BLOCK,
    seed: int | None = None,
    drift_mode: str = "zero",
) -> list[np.ndarray]:
    """Block-bootstrap 5m log returns into synthetic return paths.

    Args:
        close: Real 5m close series (return source).
        n_paths: Number of synthetic paths to generate.
        block_size: Block length in bars (default 78 = one trading day).
        seed: RNG seed (required for reproducible verdict runs).
        drift_mode: "zero" mean-subtracts returns first (honest null);
            "preserve" resamples as-is.

    Returns:
        List of ``n_paths`` arrays, each ``len(close) - 1`` long.
    """
    log_ret = np.diff(np.log(close.to_numpy(float)))
    if drift_mode == "zero":
        log_ret = log_ret - log_ret.mean()
    elif drift_mode != "preserve":
        raise ValueError(f"drift_mode must be 'zero' or 'preserve', got {drift_mode!r}")
    n = len(log_ret)
    if block_size <= 0 or block_size > n:
        raise ValueError(f"block_size must be in [1, {n}], got {block_size}")
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_size))
    max_start = n - block_size
    paths: list[np.ndarray] = []
    for _ in range(n_paths):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sampled = np.concatenate([log_ret[s : s + block_size] for s in starts])[:n]
        paths.append(sampled)
    return paths


def _path_metrics(
    close_syn: pd.Series, adx_5m: pd.Series, bt_kwargs: dict
) -> dict:
    """Run the oscillator backtest on one path and extract verdict stats."""
    trades, equity = run_osc_backtest(close_syn, adx_ov=adx_5m, **bt_kwargs)
    if not len(trades):
        return {"n_trades": 0, "pf": math.nan, "pnl": 0.0, "max_dd_pct": 0.0, "pls": []}
    peak = equity.cummax()
    dd = float(((equity - peak) / peak).min() * 100.0)
    return {
        "n_trades": int(len(trades)),
        "pf": profit_factor(trades["pnl"].to_numpy(float)),
        "pnl": float(trades["pnl"].sum()),
        "max_dd_pct": dd,
        "pls": trades["pnl"].tolist(),
    }


def _worker(task: tuple) -> dict:
    """Run one bootstrap path through the backtest (pool worker).

    Module-level for pickling. The ticker CSV is loaded once per worker
    process via :func:`load_ticker`'s cache.

    Args:
        task: (path_idx, ticker, csv_path, returns, bt_kwargs).

    Returns:
        Path metrics dict with ``path_idx`` and ``ticker`` added.
    """
    path_idx, ticker, csv_path, returns, bt_kwargs = task
    close, adx_5m = load_ticker(csv_path)
    start = float(close.iloc[0])
    # Anchor at the real first close: [close_0, close_0*exp(cumsum(returns))]
    closes = np.concatenate(
        [[start], start * np.exp(np.cumsum(returns))]
    )
    close_syn = pd.Series(closes, index=close.index)
    m = _path_metrics(close_syn, adx_5m, bt_kwargs)
    m["path_idx"] = path_idx
    m["ticker"] = ticker
    return m


def run_permutation(
    tickers: list[str],
    data_dir: str,
    bt_kwargs: dict,
    n_paths: int = 200,
    block_size: int = BARS_PER_BLOCK,
    drift_mode: str = "zero",
    seed: int = 42,
    max_workers: int | None = None,
) -> dict:
    """Run observed + null permutations for a ticker set.

    Args:
        tickers: Ticker symbols (CSVs must exist at ``data_dir``).
        data_dir: Directory holding ``<ticker>_5m_ext.csv`` files.
        bt_kwargs: Backtest kwargs (pricing realism, band, trigger, ...).
        n_paths: Bootstrap paths per ticker.
        block_size: Bootstrap block length in 5m bars.
        drift_mode: "zero" (honest null) or "preserve".
        seed: Base RNG seed; per-ticker seed = seed * 1_000_003 + CRC32.
        max_workers: Process pool size (default: CPU count).

    Returns:
        JSON-serializable verdict dict (per-ticker observed vs null PF +
        p-values, pooled statistics, config echo).
    """
    per_ticker: dict[str, dict] = {}
    observed_pls: list[float] = []

    tasks: list[tuple] = []
    for ticker in tickers:
        csv_path = f"{data_dir}/{ticker.lower()}_5m_ext.csv"
        close, _ = load_ticker(csv_path)
        ticker_seed = seed * 1_000_003 + zlib.crc32(ticker.encode()) % 10_000
        paths = bootstrap_5m_returns(
            close, n_paths, block_size=block_size, seed=ticker_seed,
            drift_mode=drift_mode,
        )
        for path_idx, returns in enumerate(paths):
            tasks.append((path_idx, ticker, csv_path, returns, bt_kwargs))

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        null_results = list(pool.map(_worker, tasks, chunksize=4))

    # Observed runs (real paths) — cheap, run inline.
    for ticker in tickers:
        csv_path = f"{data_dir}/{ticker.lower()}_5m_ext.csv"
        close, adx_5m = load_ticker(csv_path)
        trades_obs, equity_obs = run_osc_backtest(close, adx_ov=adx_5m, **bt_kwargs)
        if len(trades_obs):
            peak = equity_obs.cummax()
            obs = {
                "n_trades": int(len(trades_obs)),
                "pf": profit_factor(trades_obs["pnl"].to_numpy(float)),
                "pnl": float(trades_obs["pnl"].sum()),
                "max_dd_pct": float(((equity_obs - peak) / peak).min() * 100.0),
            }
            observed_pls.extend(trades_obs["pnl"].tolist())
        else:
            obs = {"n_trades": 0, "pf": math.nan, "pnl": 0.0, "max_dd_pct": 0.0}
        null_pf = np.array(
            [r["pf"] for r in null_results if r["ticker"] == ticker], dtype=float
        )
        p = permutation_pvalue(obs["pf"], null_pf)
        finite = null_pf[~np.isnan(null_pf)]
        per_ticker[ticker] = {
            "observed": obs,
            "null_pf_median": float(np.median(finite)) if len(finite) else None,
            "null_pf_p90": float(np.percentile(finite, 90)) if len(finite) else None,
            "null_pnl_median": float(
                np.median([r["pnl"] for r in null_results if r["ticker"] == ticker])
            ),
            "p_value": p,
            "n_paths": n_paths,
        }

    # Pooled universe verdict: observed PF over all tickers' trades vs the
    # null PF pooling all tickers' trade P&L per path index (same convention
    # as src.validation.permutation's cross-ticker pooling).
    pooled_observed_pf = profit_factor(np.array(observed_pls)) if observed_pls else math.nan
    by_path: dict[int, list[dict]] = {}
    for r in null_results:
        by_path.setdefault(r["path_idx"], []).append(r)
    pooled_null_pfs: list[float] = []
    for idx in sorted(by_path):
        pls = np.array([pl for r in by_path[idx] for pl in r["pls"]], dtype=float)
        pf = profit_factor(pls) if len(pls) else math.nan
        if not math.isnan(pf):
            pooled_null_pfs.append(pf)
    pooled_null_arr = np.array(pooled_null_pfs, dtype=float)
    pooled_p = permutation_pvalue(pooled_observed_pf, pooled_null_arr)

    return {
        "config": {
            "bt_kwargs": bt_kwargs,
            "n_paths": n_paths,
            "block_size_bars": block_size,
            "drift_mode": drift_mode,
            "seed": seed,
        },
        "per_ticker": per_ticker,
        "pooled": {
            "observed_pf": pooled_observed_pf,
            "null_pf_median": float(np.nanmedian(pooled_null_arr)) if len(pooled_null_arr) else None,
            "p_value": pooled_p,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Permutation test for the turtle_rev oscillator backtest "
        "(5m block-bootstrap nulls, realistic pricing by default)."
    )
    parser.add_argument("--tickers", nargs="+", default=["SPY"])
    parser.add_argument("--data-dir", default="data/turtle_rev")
    parser.add_argument("--n-paths", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=BARS_PER_BLOCK)
    parser.add_argument("--drift-mode", choices=["zero", "preserve"], default="zero")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--bound-mult", type=float, default=3.0)
    parser.add_argument("--legacy-pricing", action="store_true",
                        help="Use legacy optimistic pricing instead of the "
                             "realistic preset (default: realistic)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    bt_kwargs: dict = dict(
        BOUND_MULT=args.bound_mult,
    )
    if not args.legacy_pricing:
        bt_kwargs.update(REALISTIC_KWARGS)

    verdict = run_permutation(
        tickers=args.tickers,
        data_dir=args.data_dir,
        bt_kwargs=bt_kwargs,
        n_paths=args.n_paths,
        block_size=args.block_size,
        drift_mode=args.drift_mode,
        seed=args.seed,
        max_workers=args.workers,
    )

    if args.json:
        print(json.dumps(verdict, indent=2, default=str))
        return 0

    cfg = verdict["config"]
    print(f"permutation: {cfg['n_paths']} paths/ticker, blocks={cfg['block_size_bars']} bars, "
          f"drift={cfg['drift_mode']}, seed={cfg['seed']}")
    print(f"pricing: {'legacy' if args.legacy_pricing else 'realistic'}  "
          f"bound={cfg['bt_kwargs'].get('BOUND_MULT')}")
    print(f"\n{'ticker':8s} {'obs PF':>7s} {'obs P&L':>10s} {'trades':>6s} | "
          f"{'null PF med':>11s} {'null PF p90':>11s} {'p-value':>8s}")
    for ticker, v in verdict["per_ticker"].items():
        o = v["observed"]
        print(f"{ticker:8s} {o['pf']:>7.2f} {o['pnl']:>+10,.0f} {o['n_trades']:>6d} | "
              f"{v['null_pf_median']:>11.2f} {v['null_pf_p90']:>11.2f} {v['p_value']:>8.3f}")
    p = verdict["pooled"]
    print(f"\npooled: observed PF {p['observed_pf']:.2f} vs null median "
          f"{p['null_pf_median']:.2f}  ->  p={p['p_value']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
