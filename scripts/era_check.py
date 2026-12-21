#!/usr/bin/env python
"""Era-split stability check for candidate strategies.

A strategy whose edge lives in one era is a regime bet, not an edge.
This splits 2007→2024 into two eras per ticker and reports pooled PF
per era, so era-concentrated winners can be rejected before spending
the permutation/OOS budget on them.

Usage:
    .venv/bin/python scripts/era_check.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.backtest.engine import run_backtest
from src.signals.ensemble import EnsembleStrategy
from src.signals.high52 import High52ProximityStrategy
from src.signals.rsi2_pullback import Rsi2PullbackStrategy
from src.signals.turtle import TurtleLongOnlyStrategy

TICKERS = [
    "AAPL", "GOOGL", "NVDA", "MSFT", "AMZN", "AMD", "MCD", "ADBE",
    "INTC", "TSM", "MU", "LRCX", "JPM", "KO",
]
ERAS = [("2007-2015", "2007-01-01", "2015-12-31"),
        ("2016-2024", "2016-01-01", "2024-12-31")]
ENGINE = dict(tp_half_sigma=None, tp_full_sigma=None, target_vol=0.15,
              stop_loss_pct=None)

H52 = (High52ProximityStrategy,
       {"window": 252, "buy_ratio": 0.90, "exit_ratio": 0.75})
TUR = (TurtleLongOnlyStrategy, {"entry_window": 20, "exit_window": 10})
RSI = (Rsi2PullbackStrategy,
       {"buy_rsi": 10.0, "exit_rsi": 65.0, "trend_sma": 200})

CANDIDATES = {
    "h52_90_75": H52,
    "turtle_20_10": TUR,
    "rsi2_base": RSI,
    "ens_h52_turtle": (EnsembleStrategy, {
        "members": [H52, TUR], "buy_threshold": 0.5,
        "sell_threshold": -0.5}),
    "ens_tri": (EnsembleStrategy, {
        "members": [H52, TUR, RSI], "buy_threshold": 0.5,
        "sell_threshold": -0.5}),
    "ens_h52x2_tri": (EnsembleStrategy, {
        "members": [(H52[0], H52[1], 2.0), TUR, RSI],
        "buy_threshold": 0.5, "sell_threshold": -0.5}),
}


def pooled_pf(pls):
    pls = np.asarray(pls, dtype=float)
    if not len(pls):
        return float("nan")
    wins, losses = pls[pls > 0].sum(), -pls[pls < 0].sum()
    if losses > 0:
        return wins / losses
    return float("inf") if wins > 0 else float("nan")


def main():
    frames = {}
    for t in TICKERS:
        try:
            frames[t] = to_ohlcv_frame(load_raw(t, start_date="2007-01-01"))
        except Exception as e:  # noqa: BLE001
            print(f"WARN {t}: {e}", file=sys.stderr)

    rows = []
    for name, (cls, params) in CANDIDATES.items():
        era_stats = {era[0]: [] for era in ERAS}
        era_trades = {era[0]: 0 for era in ERAS}
        for t, frame in frames.items():
            for era_name, start, end in ERAS:
                era_frame = frame.loc[start:end]
                if len(era_frame) < 300:
                    continue
                strat = cls(**params)
                try:
                    res = run_backtest(strat, era_frame, ticker=t,
                                       cash=10_000, **ENGINE)
                except Exception:  # noqa: BLE001
                    continue
                era_stats[era_name].extend(res.trades["pl"].tolist())
                era_trades[era_name] += len(res.trades)
        row = {"candidate": name}
        for era_name, _, _ in ERAS:
            row[f"pf_{era_name}"] = round(pooled_pf(era_stats[era_name]), 2)
            row[f"trades_{era_name}"] = era_trades[era_name]
            row[f"pl_{era_name}"] = round(sum(era_stats[era_name]), 0)
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    print("\n=== ERA STABILITY ===\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()