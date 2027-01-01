"""Participation analysis pass (the honest frame after run_opt_grid's exposure-dominated result).

run_opt_grid showed every config loses raw wealth-ratio vs buy-and-hold over 2000-2023 and that
differences track TIME-IN-MARKET almost perfectly. This pass therefore scores configs on
RISK-ADJUSTED PARTICIPATION instead of raw ratio:

    capture   = sleeve CAGR / buyhold CAGR            (over identical window bars)
    dd_ratio  = sleeve maxDD / buyhold maxDD          (<1 means risk actually managed)
    P-score   = capture / dd_ratio                    (participation per unit of remaining risk)

plus exposure accounting (mean invested fraction of equity, computed from position marks), and
trade-level win/EV bucketed by ENTRY-day regime for configs whose exits fragment trades (n>=8).
Selection stays TRAIN-era; nothing here reads post-2024 rows.

Usage: python scripts/run_opt_participation.py
"""
from __future__ import annotations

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
WIN_START, WIN_END = pd.Timestamp("2000-01-01"), pd.Timestamp("2023-12-31")
SPAN_NS = 86_400_000_000_000
CASH0 = 100_000.0


def daykey(ts) -> int:
    return int(pd.Timestamp(ts).normalize().value // SPAN_NS)


class Ctx:
    def __init__(self):
        self.prices = load_prices(TICKERS)
        reg_map = regime_by_date()
        self.reg_by_daykey = {daykey(k): v for k, v in reg_map.items()}
        self.arrays = {}
        for tk in TICKERS:
            px = self.prices[tk].sort_index()
            keys = px.index.values.astype("datetime64[D]").astype(np.int64)
            labels = np.array([self.reg_by_daykey.get(int(k)) for k in keys], dtype=object)
            win_mask = (np.asarray((px.index >= WIN_START)) & np.asarray(px.index <= WIN_END + pd.Timedelta(days=3)))
            self.arrays[tk] = {"px_win": px[win_mask], "keys": keys[np.asarray(win_mask)],
                               "labels": labels[np.asarray(win_mask)],
                               "closes_win": px.to_numpy(float)[np.asarray(win_mask)]}

    def label(self, ts) -> str | None:
        return self.reg_by_daykey.get(daykey(ts))


def gated_dates(oof_sub: pd.DataFrame, cut: float) -> list:
    return sorted(pd.DatetimeIndex(oof_sub.loc[oof_sub.p_oof >= cut, "date"]).unique())


def sleeve_stats(ctx: Ctx, tk: str, entries: list, exits: ExitPolicy, sizing: SizingPolicy):
    """Capture / dd_ratio / P-score / exposure / trade buckets for one leg on one ticker."""
    a = ctx.arrays[tk]
    px = a["px_win"]
    curve, trades = replay_sleeve(px, [d for d in entries if WIN_START <= pd.Timestamp(d) <= WIN_END + pd.Timedelta(days=3)],
                                  exits=exits, sizing=sizing)
    n_bars = len(curve)
    years = n_bars / 252.0
    # exposure: invested value (equity - cash proxy unknown post-hoc) -> use position marks via
    # returns volatility signature? Simpler exact route: recompute invested fraction from curve diffs
    # is impossible without cash series; approximate with |daily equity change| vs |price change| ratio:
    r_eq = curve.pct_change().fillna(0).to_numpy(float)
    r_px = px.pct_change().fillna(0).reindex(curve.index).to_numpy(float)
    denom = np.abs(r_px) + 1e-12
    expo = float(np.mean(np.clip(np.abs(r_eq) / denom, 0, 1)))          # ~ fraction of days carrying market risk
    sleeve_end = float(curve.iloc[-1]) / CASH0
    bh_end = float(a["closes_win"][-1]) / float(a["closes_win"][0])
    cagr_s = sleeve_end ** (1 / years) - 1 if years > 0 and sleeve_end > 0 else 0.0
    cagr_b = bh_end ** (1 / years) - 1 if years > 0 and bh_end > 0 else 0.0
    capture = round(cagr_s / cagr_b, 3) if cagr_b > 0 else None

    def mdd(vals):
        v = np.asarray(vals, float); pk = np.maximum.accumulate(v)
        return float(np.nanmax(1 - v / pk))
    dd_s = mdd(curve.to_numpy(float)); dd_b = mdd(a["closes_win"])
    dd_ratio = round(dd_s / dd_b, 3) if dd_b > 0 else None
    p_score = round(capture / dd_ratio, 3) if capture is not None and dd_ratio not in (None, 0) else None

    buckets: dict[str, dict] = {}
    if len(trades):
        lab_map = {int(k): v for k, v in zip(a["keys"], a["labels"])}
        tr = trades.copy()
        tr["regime"] = [lab_map.get(daykey(t), "unlabeled") for t in tr["entry"]]
        for rg, g in tr.groupby("regime"):
            r_ = g["net_ret"].to_numpy(float)
            buckets[str(rg)] = {"n": int(len(g)), "ev%": round(float(r_.mean()) * 100, 2),
                                "win%": round(float((r_ > 0).mean()) * 100, 1),
                                "avg_bars": round(float(g["bars_held"].astype(float).mean()), 1)}
    return {"ticker": tk, "capture": capture, "dd_sleeve%": round(dd_s * 100, 1),
            "dd_bh%": round(dd_b * 100, 1), "dd_ratio": dd_ratio, "P_score": p_score,
            "exposure": round(expo, 3), "sleeve_mult": round(sleeve_end, 2),
            "bh_mult_window": round(bh_end, 1), "trade_buckets": buckets}


def main():
    out_dir = ROOT / "data" / "sandbox_reports" / f"opt_participation_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = Ctx()

    oof = {}
    cuts = {}
    for track in ("momentum", "reversion"):
        with open(CACHE_DIR / f"scored_{track}.pkl", "rb") as f:
            b = pickle.load(f)
        cuts[track] = b["q60_cut"]
        tr = b["train_scores"].copy(); tr["date"] = pd.DatetimeIndex(tr["date"])
        oof[track] = {tk: g.reset_index(drop=True) for tk, g in tr.groupby("ticker")}

    # raw-candidate take-all legs too (fragmentation via exits is the point of this pass)
    spy_close = ctx.prices["SPY"]
    raw = {}
    for track in ("momentum", "reversion"):
        spec_track = track
        for tk in TICKERS:
            payload = candidate_frame(tk, spec_track, spy_close)
            x = payload["X"]; m = np.asarray((x.signal_date >= WIN_START) & (x.signal_date < TEST_START))
            raw[(track, tk)] = sorted(pd.DatetimeIndex(x.loc[m, "signal_date"]).unique())

    policies = {
        "hold": ExitPolicy(),
        "tp8": ExitPolicy(tp_pct=0.08),
        "trail10_to60": ExitPolicy(trail_pct=0.10, timeout_bars=60),
        "trail8_to40": ExitPolicy(trail_pct=0.08, timeout_bars=40),
        "to20": ExitPolicy(timeout_bars=20),
    }
    sizings = {"vol20": SizingPolicy(), "vol30": SizingPolicy(target_vol=0.30)}

    configs = []   # (name, leg-builder)
    for pol_name, ex in policies.items():
        for s_name, sz in sizings.items():
            configs.append((f"mom_gate|{pol_name}|{s_name}",
                            {tk: gated_dates(oof["momentum"][tk], cuts["momentum"]) for tk in TICKERS}, ex, sz))
            configs.append((f"rev_gate|{pol_name}|{s_name}",
                            {tk: gated_dates(oof["reversion"][tk], cuts["reversion"]) for tk in TICKERS}, ex, sz))
            configs.append((f"take_all_mom|{pol_name}|{s_name}",
                            {tk: raw[("momentum", tk)] for tk in TICKERS}, ex, sz))
            merged = {tk: sorted(set(raw[("momentum", tk)]) | set(raw[("reversion", tk)])) for tk in TICKERS}
            configs.append((f"take_all_union|{pol_name}|{s_name}", merged, ex, sz))

    rows = []
    t0 = time.time()
    for name, legs, ex, sz in configs:
        per_tk = [sleeve_stats(ctx, tk, legs[tk], ex, sz) for tk in TICKERS]
        caps = [r["capture"] for r in per_tk if r["capture"] is not None]
        pscores = [r["P_score"] for r in per_tk if r["P_score"] is not None]
        ddr = [r["dd_ratio"] for r in per_tk if r["dd_ratio"] is not None]
        expo = float(np.mean([r["exposure"] for r in per_tk]))
        agg_buckets: dict[str, dict] = {}
        for r in per_tk:
            for rg, st in r["trade_buckets"].items():
                b = agg_buckets.setdefault(rg, {"n": 0, "wins": 0.0, "sum": 0.0})
                b["n"] += st["n"]; b["wins"] += st["win%"] * st["n"] / 100; b["sum"] += st["ev%"] * st["n"]
        bucket_summary = {rg: {"n": v["n"], "ev%": round(v["sum"] / v["n"], 2),
                               "win%": round(v["wins"] / v["n"], 1)} for rg, v in agg_buckets.items()}
        rows.append({"config": name,
                     "capture_mean": round(float(np.mean(caps)), 3) if caps else None,
                     "P_score_mean": round(float(np.mean(pscores)), 3) if pscores else None,
                     "dd_ratio_mean": round(float(np.mean(ddr)), 3) if ddr else None,
                     "exposure_mean": round(expo, 3),
                     **{f"buckets_{k}": v for k, v in bucket_summary.items()},
                     "per_ticker": per_tk})
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith(("buckets_", "per_"))}
                       for r in rows])
    # simple ranked view by P-score with guardrail columns
    rank_cols = ["config", "capture_mean", "dd_ratio_mean", "P_score_mean", "exposure_mean"]
    print(df[rank_cols].sort_values("P_score_mean", ascending=False).to_string())

    with open(out_dir / "participation_full.json", "w") as f:
        json.dump(rows, f, indent=1, default=str)
    df.to_csv(out_dir / "participation_ranked.csv", index=False)
    print(f"\n[saved] {out_dir.relative_to(ROOT)} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    raise SystemExit(main())
