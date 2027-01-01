"""FREEZE READ — the ONE logged TEST-era touch of the optimization loop's chosen configs.

Frozen candidates (selected on TRAIN era only, protocol notes #1-#4 in
.agents/notes/strategy_optimization_loop.md):

  MOM program : raw momentum candidates (mom_long spec, no model gate),
                exit = trail 10% / timeout 60 bars, sizing vol target 0.30.
  REV program : reversion candidates gated by deployed nn/pruned-70 artifact P(+1) >= q60 cut,
                exit = take-profit +8%, sizing vol target 0.20.

TEST window: signal dates >= 2024-01-01 through the last cached bar, per ticker, vs same-window
buy-and-hold. Reports capture/dd/P/exposure, trade stats overall and bucketed by entry-day SPY
regime, next to the hold-through baseline for context. This file reads TEST EXACTLY ONCE per
artifact name — re-running without a new pre-registration in the notes violates the ledger.

Usage: python scripts/freeze_read_opt_loop.py            (refuses if a read marker exists)
       python scripts/freeze_read_opt_loop.py --force    (logged violation; update notes first)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sleeve_opt import ExitPolicy, SizingPolicy, load_prices, regime_by_date, replay_sleeve
from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]
SPAN_NS = 86_400_000_000_000
CASH0 = 100_000.0
READ_MARKER = ROOT / "data" / "sandbox_reports" / ".freeze_read_opt_loop.done"


def daykey(ts) -> int:
    return int(pd.Timestamp(ts).normalize().value // SPAN_NS)


def mdd(vals):
    v = np.asarray(vals, float); pk = np.maximum.accumulate(v)
    return float(np.nanmax(1 - v / pk)) if len(v) else 0.0


def sleeve_report(ctx_prices, reg_map, tk, entries, exits, sizing, label):
    px = ctx_prices[tk].sort_index()
    wm = np.asarray((px.index >= TEST_START))
    win_px = px[wm]
    labs = {daykey(d): (str(reg_map.get(pd.Timestamp(d).date())) if reg_map.get(pd.Timestamp(d).date()) else None)
            for d in win_px.index}
    curve, trades = replay_sleeve(win_px, [d for d in entries if pd.Timestamp(d) >= TEST_START],
                                  exits=exits, sizing=sizing)
    years = max(len(curve) / 252.0, 1e-9)
    mult = float(curve.iloc[-1]) / CASH0
    bh_mult = float(win_px.iloc[-1]) / float(win_px.iloc[0])
    cagr_s = mult ** (1 / years) - 1 if mult > 0 else 0.0
    cagr_b = bh_mult ** (1 / years) - 1 if bh_mult > 0 else 0.0
    r_eq = curve.pct_change().fillna(0).to_numpy(float)
    r_px = win_px.pct_change().fillna(0).reindex(curve.index).to_numpy(float)
    expo = float(np.mean(np.clip(np.abs(r_eq) / (np.abs(r_px) + 1e-12), 0, 1)))
    buckets = {}
    if len(trades):
        tr = trades.copy()
        tr["regime"] = [labs.get(daykey(t)) or "unlabeled" for t in tr["entry"]]
        for rg, g in tr.groupby("regime"):
            r_ = g["net_ret"].to_numpy(float)
            buckets[str(rg)] = {"n": int(len(g)), "ev%": round(float(r_.mean()) * 100, 2),
                                "win%": round(float((r_ > 0).mean()) * 100, 1)}
    return {"program": label, "ticker": tk, "n_signals_test": int(sum(1 for d in entries if pd.Timestamp(d) >= TEST_START)),
            "n_trades": int(len(trades)), "mult": round(mult, 3), "bh_mult_window": round(bh_mult, 3),
            "capture_cagr_ratio": round(cagr_s / cagr_b, 3) if cagr_b > 0 else None,
            "maxdd_pct": round(mdd(curve.to_numpy(float)) * 100, 1),
            "bh_maxdd_pct": round(mdd(win_px.to_numpy(float)) * 100, 1),
            "exposure": round(expo, 3), "regime_buckets": buckets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if READ_MARKER.exists() and not args.force:
        print(f"[refused] freeze read already performed ({READ_MARKER}); update the notes ledger first or pass --force (logged violation).")
        return 1

    out_dir = ROOT / "data" / "sandbox_reports" / f"freeze_read_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prices = load_prices(TICKERS)
    reg_map = regime_by_date()
    spy_close = prices["SPY"].sort_index()

    with open(CACHE_DIR / "scored_reversion.pkl", "rb") as f:
        br = pickle.load(f)
    rev_cut = br["q60_cut"]

    MOM_EX = ExitPolicy(trail_pct=0.10, timeout_bars=60, name="trail10_to60")
    REV_EX = ExitPolicy(tp_pct=0.08, name="tp8")
    MOM_SZ = SizingPolicy(target_vol=0.30)
    REV_SZ = SizingPolicy(target_vol=0.20)

    rows = []
    for tk in TICKERS:
        mp = candidate_frame(tk, "momentum", spy_close)
        mx = mp["X"]; mm = np.asarray(mx.signal_date >= TEST_START)
        mom_dates = sorted(pd.DatetimeIndex(mx.loc[mm, "signal_date"]).unique())

        rp = candidate_frame(tk, "reversion", spy_close)
        rx = rp["X"]; rm = np.asarray(rx.signal_date >= TEST_START)
        rx_te = rx.loc[rm]
        feats = br["feats"]
        Z = __import__("experiments.sleeve_signals", fromlist=["apply_prep"]).apply_prep(
            rx_te.reindex(columns=feats).to_numpy(dtype=np.float64), br.get("stats_full")) \
            if br.get("stats_full") is not None else None
        # test_scores already carry deployed-artifact P(+1); join by date to avoid refitting here:
        ts_df = br["test_scores"]
        ts_df = ts_df[ts_df.ticker == tk]
        fire = set(pd.DatetimeIndex(ts_df.loc[ts_df.p_plus1 >= rev_cut, "date"]).unique())
        rev_dates = [d for d in pd.DatetimeIndex(rx_te["signal_date"]).unique() if d in fire]

        rows.append(sleeve_report(prices, reg_map, tk, mom_dates, MOM_EX, MOM_SZ, f"MOM|{tk}"))
        rows.append(sleeve_report(prices, reg_map, tk, rev_dates, REV_EX, REV_SZ, f"REV|{tk}"))
        rows.append(sleeve_report(prices, reg_map, tk, sorted(set(mom_dates) | set(rev_dates)),
                                  ExitPolicy(), SizingPolicy(), f"BASELINE_hold_union|{tk}"))

    df = pd.DataFrame(rows)
    print(df.drop(columns=["regime_buckets"]).to_string(index=False))
    with open(out_dir / "freeze_read.json", "w") as f:
        json.dump(rows, f, indent=1, default=str)
    df.to_csv(out_dir / "freeze_read.csv", index=False)
    READ_MARKER.write_text(out_dir.name + "\n")
    print(f"\n[saved] {out_dir.relative_to(ROOT)} | marker written (future runs refuse without --force)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
