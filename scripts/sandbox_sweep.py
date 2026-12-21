#!/usr/bin/env python
"""Sandbox sweep — run a batch of strategy variants across the universe.

The strategy-improvement loop: throw a guided batch at the wall, pool
profit factor / win rate / drawdowns across tickers, pick the winners,
then send them through the formal 4-step validation flow.

Usage:
    .venv/bin/python scripts/sandbox_sweep.py
    .venv/bin/python scripts/sandbox_sweep.py --tickers AAPL,NVDA
    .venv/bin/python scripts/sandbox_sweep.py --filter rsi2   # name substring
    TQDM_DISABLE=1 nohup .venv/bin/python scripts/sandbox_sweep.py \
        > /tmp/sweep.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.engine import run_backtest
from src.signals.crash_reversal import CrashReversalStrategy
from src.signals.ensemble import EnsembleStrategy
from src.signals.high52 import High52ProximityStrategy
from src.signals.log_regression_bands import LogRegressionBandsStrategy
from src.signals.pullback_in_strength import PullbackInStrengthStrategy
from src.signals.rsi2_pullback import Rsi2PullbackStrategy
from src.signals.turtle import TurtleLongOnlyStrategy
from src.signals.turtle_trend import TurtleTrendGateStrategy

# ---------------------------------------------------------------------------
# EDIT BETWEEN RUNS
# ---------------------------------------------------------------------------

CONFIG = {
    "tickers": [
        "AAPL", "GOOGL", "NVDA", "MSFT", "AMZN", "AMD", "MCD", "ADBE",
        "INTC", "TSM", "MU", "LRCX", "JPM", "KO",
    ],
    "start": "2007-01-01",
    "cash": 10_000,
    "db": None,
}

# Shared execution config (comparability with the v5 findings): vol-target
# entries, no TP ladder (these strategies expose no band levels).
ENGINE_BASE = dict(
    tp_half_sigma=None,
    tp_full_sigma=None,
    target_vol=0.15,
    stop_loss_pct=None,
)


def _v(name, cls, params, **engine_overrides):
    engine = dict(ENGINE_BASE)
    engine.update(engine_overrides)
    return {"name": name, "cls": cls, "params": params, "engine": engine}


ROUND1 = [
    # Reference: the current house strategy (v5 working config).
    _v("ref_bands_v5", LogRegressionBandsStrategy,
       dict(window_years=5.0, buy_below_sigma=2.5, sell_above_sigma=2.0,
            require_ema_reclaim=True),
       tp_half_sigma=2.0),

    # Turtle family (L1 + trend-gate combo).
    _v("turtle_20_10", TurtleLongOnlyStrategy,
       dict(entry_window=20, exit_window=10)),
    _v("turtle_20_10_sma", TurtleLongOnlyStrategy,
       dict(entry_window=20, exit_window=10, trend_sma=200)),
    _v("turtle_20_10_sma_x", TurtleLongOnlyStrategy,
       dict(entry_window=20, exit_window=10, trend_sma=200, trend_exit=True)),
    _v("turtle_55_20_sma", TurtleLongOnlyStrategy,
       dict(entry_window=55, exit_window=20, trend_sma=200)),
    _v("turtle_trendgate", TurtleTrendGateStrategy,
       dict(entry_window=20, exit_window=10, slope_lookback=252)),
    _v("turtle_trendgate_x", TurtleTrendGateStrategy,
       dict(entry_window=20, exit_window=10, slope_lookback=252,
            slope_exit=False)),

    # RSI(2) pullback family (S1).
    _v("rsi2_base", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, trend_sma=200)),
    _v("rsi2_no_x", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, trend_sma=200, trend_exit=False)),
    _v("rsi2_buy5", Rsi2PullbackStrategy,
       dict(buy_rsi=5.0, exit_rsi=65.0, trend_sma=200)),
    _v("rsi2_buy15", Rsi2PullbackStrategy,
       dict(buy_rsi=15.0, exit_rsi=70.0, trend_sma=200)),
    _v("rsi2_exit80", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=80.0, trend_sma=200)),

    # Crash reversal family (S2, close-based).
    _v("crash_3s", CrashReversalStrategy,
       dict(crash_sigma=3.0, vol_window=60, reclaim_sma=20)),
    _v("crash_25s", CrashReversalStrategy,
       dict(crash_sigma=2.5, vol_window=60, reclaim_sma=20)),
    _v("crash_4s", CrashReversalStrategy,
       dict(crash_sigma=4.0, vol_window=60, reclaim_sma=20)),
    _v("crash_3s_r10", CrashReversalStrategy,
       dict(crash_sigma=3.0, vol_window=60, reclaim_sma=10)),

    # 52-week-high proximity (L2).
    _v("high52_95_80", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.95, exit_ratio=0.80)),
    _v("high52_90_75", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.90, exit_ratio=0.75)),

    # Combination: pullback in strength (S1 x L2).
    _v("pis_85", PullbackInStrengthStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, min_ratio=0.85, exit_ratio=0.70)),
    _v("pis_75", PullbackInStrengthStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, min_ratio=0.75, exit_ratio=0.60)),
]

# Round 2 — directed improvements from round-1 results:
#  * high52 won on PF but bled -84% DD → tail protection (engine stops)
#    and tighter exit bands.
#  * turtle works (fat tail, 41% WR) → stop protection test.
#  * rsi2 has a small per-trade edge with a long left tail → tight stop.
#  * committee ensembles — cancel opposing regimes by construction.
ROUND2 = [
    # high52 with tail protection.
    _v("h52_90s25", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.90, exit_ratio=0.75),
       stop_loss_pct=0.25),
    _v("h52_90s35", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.90, exit_ratio=0.75),
       stop_loss_pct=0.35),
    _v("h52_92_85", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.92, exit_ratio=0.85)),
    _v("h52_92_85s25", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.92, exit_ratio=0.85),
       stop_loss_pct=0.25),
    _v("h52_85_70", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.85, exit_ratio=0.70)),

    # Turtle with tail protection.
    _v("turtle20s25", TurtleLongOnlyStrategy,
       dict(entry_window=20, exit_window=10), stop_loss_pct=0.25),
    _v("turtle20s25_sma", TurtleLongOnlyStrategy,
       dict(entry_window=20, exit_window=10, trend_sma=200),
       stop_loss_pct=0.25),

    # RSI(2) with a tight disaster stop.
    _v("rsi2_s10", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, trend_sma=200),
       stop_loss_pct=0.10),
    _v("rsi2nox_s10", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, trend_sma=200, trend_exit=False),
       stop_loss_pct=0.10),
    _v("pis75_s10", PullbackInStrengthStrategy,
       dict(buy_rsi=10.0, exit_rsi=65.0, min_ratio=0.75, exit_ratio=0.60),
       stop_loss_pct=0.10),

    # Committee ensembles (quorum thresholds on signed-action mean).
    _v("ens_h52_turtle", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),
    _v("ens_h52_turtle_s25", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
       ], buy_threshold=0.5, sell_threshold=-0.5),
       stop_loss_pct=0.25),
    _v("ens_h52_rsi2", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),
    _v("ens_tri", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5),
       stop_loss_pct=0.25),
]

# Round 3 — round-2 diagnosis: high52's -84% DD is AMD 2008, a
# momentum-crash re-entry loop (near-high entry → -25% exit → re-entry
# on every bear rally). Fix: 200-SMA entry gate on high52, and gated
# ensembles built from it. Engine stops proved redundant (strategy
# exits are tighter) — dropped from round 3.
ROUND3 = [
    _v("h52_90_75_sma", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.90, exit_ratio=0.75, trend_sma=200)),
    _v("h52_85_70_sma", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.85, exit_ratio=0.70, trend_sma=200)),
    _v("h52_95_80_sma", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.95, exit_ratio=0.80, trend_sma=200)),
    _v("h52_90_75_sma100", High52ProximityStrategy,
       dict(window=252, buy_ratio=0.90, exit_ratio=0.75, trend_sma=100)),

    # Gated ensembles.
    _v("ens3_sma", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75, "trend_sma": 200}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),
    _v("ens_h52sma_turtle", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75, "trend_sma": 200}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),
    _v("ens_h52sma_rsi2", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75, "trend_sma": 200}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),

    # RSI(2) exit-speed variants (round 1: exit65/80 ≈ same; try fast).
    _v("rsi2_exit50", Rsi2PullbackStrategy,
       dict(buy_rsi=10.0, exit_rsi=50.0, trend_sma=200)),
]

# Round 4 — OOS post-mortem (step 3 FAIL): validation PF 1.73 (decay
# from 9.12) and one -27.5% trade breaching the worst-trade guard.
# Diagnosis: (a) quorum broken — h52 at 2× weight with threshold 0.5
# fires BUYs alone (2/4 = 0.5); (b) no regime brake — the committee
# buys bull traps in declining tape (see 2022 permutation year);
# (c) no disaster stop. Tuning runs on the TRAIN era only (--end).
ROUND4 = [
    _v("ens_q75", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}, 2.0),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.75, sell_threshold=-0.5)),
    _v("ens_q75_s20", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}, 2.0),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.75, sell_threshold=-0.5),
       stop_loss_pct=0.20),
    _v("ens4_tg", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}, 2.0),
           (TurtleTrendGateStrategy, {"entry_window": 20,
                                      "exit_window": 10,
                                      "slope_lookback": 252}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5)),
    _v("ens4_tg_q75_s20", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}, 2.0),
           (TurtleTrendGateStrategy, {"entry_window": 20,
                                      "exit_window": 10,
                                      "slope_lookback": 252}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.75, sell_threshold=-0.5),
       stop_loss_pct=0.20),
    _v("ens_h52x2_s20", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}, 2.0),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.5, sell_threshold=-0.5),
       stop_loss_pct=0.20),
    _v("ens_equal_q67", EnsembleStrategy,
       dict(members=[
           (High52ProximityStrategy, {"window": 252, "buy_ratio": 0.90,
                                      "exit_ratio": 0.75}),
           (TurtleLongOnlyStrategy, {"entry_window": 20,
                                     "exit_window": 10}),
           (Rsi2PullbackStrategy, {"buy_rsi": 10.0, "exit_rsi": 65.0,
                                   "trend_sma": 200}),
       ], buy_threshold=0.67, sell_threshold=-0.34),
       stop_loss_pct=0.20),
]

ROUNDS = {"1": ROUND1, "2": ROUND2, "3": ROUND3, "4": ROUND4}
VARIANTS = ROUND1  # default; --round selects

# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", default=None,
                        help="Comma-separated universe override")
    parser.add_argument("--filter", default=None,
                        help="Only run variants whose name contains this")
    parser.add_argument("--start", default=None, help="Data start override")
    parser.add_argument("--end", default=None,
                        help="Data end override (e.g. 2024-12-31 to keep "
                             "OOS clean while tuning)")
    parser.add_argument("--round", default="1", choices=sorted(ROUNDS),
                        help="Variant round to run (default 1)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tickers = (args.tickers.split(",") if args.tickers
               else CONFIG["tickers"])
    start = args.start or CONFIG["start"]

    variants = ROUNDS[args.round]
    if args.filter:
        variants = [v for v in VARIANTS if args.filter in v["name"]]
    if not variants:
        print("No variants match filter", file=sys.stderr)
        sys.exit(1)

    # Load frames once per ticker.
    frames = {}
    for t in tickers:
        try:
            raw = load_raw(t, db_path=CONFIG["db"], start_date=start)
            frame = to_ohlcv_frame(raw)
            if args.end:
                frame = frame.loc[:args.end]
            frames[t] = frame
        except Exception as e:  # noqa: BLE001
            print(f"WARN: {t} data load failed: {e}", file=sys.stderr)

    rows = []
    detail_rows = []
    t0 = time.time()
    for v in variants:
        per_ticker = []
        all_pls: list[float] = []
        for t, frame in frames.items():
            strat = v["cls"](**v["params"])
            try:
                res = run_backtest(strat, frame, ticker=t,
                                   cash=CONFIG["cash"], **v["engine"])
            except Exception as e:  # noqa: BLE001
                print(f"WARN: {v['name']} {t} failed: {e}", file=sys.stderr)
                continue
            stats = res.stats
            if len(res.trades):
                all_pls.extend(res.trades["pl"].tolist())
            per_ticker.append({
                "variant": v["name"], "ticker": t,
                "return_pct": round(stats["return_pct"], 2),
                "max_dd_pct": round(stats["max_drawdown_pct"], 2),
                "exposure_pct": round(stats["exposure_pct"], 1),
                "n_trades": stats["n_trades"],
                "win_rate_pct": round(stats["win_rate_pct"], 1),
                "pl": round(float(res.trades["pl"].sum()), 2)
                      if len(res.trades) else 0.0,
                "benchmark_pct": round(stats["benchmark_return_pct"], 2),
            })
            detail_rows.append(per_ticker[-1])
        df = pd.DataFrame(per_ticker)
        if len(df) == 0:
            continue

        # True pooled profit factor: every trade leg across all tickers.
        pls = np.asarray(all_pls, dtype=float)
        wins = float(pls[pls > 0].sum()) if len(pls) else 0.0
        losses = float(-pls[pls < 0].sum()) if len(pls) else 0.0
        if losses > 0:
            pooled = wins / losses
        elif wins > 0:
            pooled = float("inf")
        else:
            pooled = float("nan")

        row = {
            "variant": v["name"],
            "tickers_run": len(df),
            "pooled_pf": round(pooled, 2) if np.isfinite(pooled) else "inf",
            "sum_pl": round(float(df["pl"].sum()), 2),
            "mean_return_pct": round(float(df["return_pct"].mean()), 2),
            "median_return_pct": round(float(df["return_pct"].median()), 2),
            "worst_dd_pct": round(float(df["max_dd_pct"].min()), 2),
            "mean_exposure_pct": round(float(df["exposure_pct"].mean()), 1),
            "total_trades": int(df["n_trades"].sum()),
            "pooled_win_rate": round(float((pls > 0).mean() * 100), 1)
                               if len(pls) else 0.0,
            "names_beating_bh": int(
                (df["return_pct"] > df["benchmark_pct"]).sum()
            ),
        }
        rows.append(row)
        print(
            f"[{time.time() - t0:6.1f}s] {v['name']:22s} "
            f"PF={str(row['pooled_pf']):>6}  sumPL={row['sum_pl']:>12,.0f}  "
            f"trades={row['total_trades']:>4}  "
            f"beatB&H={row['names_beating_bh']}/{row['tickers_run']}",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    summary["_pf"] = pd.to_numeric(summary["pooled_pf"], errors="coerce")
    summary = summary.sort_values("_pf", ascending=False).drop(columns="_pf")
    print("\n=== SANDBOX SWEEP SUMMARY ===\n")
    print(summary.to_string(index=False))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = REPO_ROOT / "results" / f"sandbox_sweep_{ts}.csv"
    out.parent.mkdir(exist_ok=True)
    summary.to_csv(out, index=False)
    pd.DataFrame(detail_rows).to_csv(
        out.with_name(out.stem + "_detail.csv"), index=False
    )
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()