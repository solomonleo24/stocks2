"""Iteration-7 composite configs: per-entry exit geometry + regime source routing.

Synthesis of the participation-pass findings (opt_participation_*): reversion trades want a
take-profit (+8% locked at entry close beat every other reversion policy on P-score), momentum
trades want to RIDE with a trailing stop (+ timeout). This pass builds merged sleeves where each
entry date carries ITS SOURCE TRACK's exit policy via replay_sleeve(exits_by_date=...), and
tests three source-routing rules on top:

  comp_always_both   : every candidate date fires under its own track's policy (no router)
  comp_regime_router : drift_up/pullback days -> momentum entries only; sideways/bear -> reversion only
  comp_mom_priority  : both fire same day -> momentum wins (trend context assumed dominant)

Scored with the note-#4/participation lens (capture, dd_ratio, P-score, exposure) plus the
regime trade buckets; split-half stability (pre/post ~2012) reported for whoever leads.

Usage: python scripts/run_opt_composite.py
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

from experiments.sleeve_opt import ExitPolicy, SizingPolicy, load_prices, max_drawdown_pct, \
    regime_by_date, replay_sleeve
from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]
WIN_START, WIN_END = pd.Timestamp("2000-01-01"), pd.Timestamp("2023-12-31")
SPLIT = pd.Timestamp("2012-01-01")            # split-half stability boundary (era-neutral choice)
SPAN_NS = 86_400_000_000_000
CASH0 = 100_000.0

# winner geometries from the participation pass (+ conservative alternates for comparison)
MOM_EXITS = {"trail10_to60": ExitPolicy(trail_pct=0.10, timeout_bars=60),
             "hold": ExitPolicy()}
REV_EXITS = {"tp8": ExitPolicy(tp_pct=0.08),
             "trail10_to60": ExitPolicy(trail_pct=0.10, timeout_bars=60)}


def daykey(ts) -> int:
    return int(pd.Timestamp(ts).normalize().value // SPAN_NS)


def main():
    out_dir = ROOT / "data" / "sandbox_reports" / f"opt_composite_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = load_prices(TICKERS)
    reg_map = regime_by_date()
    oof, cuts, raw = {}, {}, {}
    spy_close = prices["SPY"].sort_index()
    for track in ("momentum", "reversion"):
        with open(CACHE_DIR / f"scored_{track}.pkl", "rb") as f:
            b = pickle.load(f)
        cuts[track] = b["q60_cut"]
        tr = b["train_scores"].copy(); tr["date"] = pd.DatetimeIndex(tr["date"])
        oof[track] = {tk: g.reset_index(drop=True) for tk, g in tr.groupby("ticker")}
        for tk in TICKERS:
            payload = candidate_frame(tk, track, spy_close)
            x = payload["X"]; m = np.asarray((x.signal_date >= WIN_START) & (x.signal_date < TEST_START))
            raw[(track, tk)] = sorted(pd.DatetimeIndex(x.loc[m, "signal_date"]).unique())

    def gated(track, tk):
        sub = oof[track][tk]
        return sorted(pd.DatetimeIndex(sub.loc[sub.p_oof >= cuts[track], "date"]).unique())

    configs = []
    for mom_ex_name, mom_ex in MOM_EXITS.items():
        for rev_ex_name, rev_ex in REV_EXITS.items():
            for rule in ("always_both", "regime_router", "mom_priority"):
                if rule == "always_both" and (mom_ex_name != "trail10_to60" or rev_ex_name != "tp8"):
                    continue                      # keep factorial bounded around the winners
                configs.append((f"comp_{rule}|mom={mom_ex_name}|rev={rev_ex_name}",
                                {tk: (gated("momentum", tk), gated("reversion", tk)) for tk in TICKERS},
                                mom_ex, rev_ex, rule))

    # per-ticker day->regime-string maps computed ONCE from real index timestamps
    # (the earlier int-daykey -> pd.Timestamp roundtrip misread days as ns and silently
    #  produced None labels that groupby then dropped — fixed here).
    label_maps: dict[str, dict[int, str | None]] = {}
    for tk in TICKERS:
        px = prices[tk].sort_index()
        label_maps[tk] = {daykey(d): (str(reg_map.get(pd.Timestamp(d).normalize().date()))
                                      if reg_map.get(pd.Timestamp(d).normalize().date()) else None)
                          for d in px.index}

    rows = []
    for name, per_tk_dates, mom_ex, rev_ex, rule in configs:
        agg = {"capture": [], "dd_ratio": [], "P": [], "expo": [], "buckets": {}, "halves": {}}
        for tk in TICKERS:
            px = prices[tk].sort_index()
            win_mask = np.asarray((px.index >= WIN_START) & (px.index <= WIN_END + pd.Timedelta(days=3)))
            win_px = px[win_mask]
            keys = px.index.values.astype("datetime64[D]").astype(np.int64)[np.asarray(win_mask)]
            labels_by_key = label_maps[tk]

            m_dates, r_dates = per_tk_dates[tk]
            if rule == "regime_router":
                use_m = [d for d in m_dates if labels_by_key.get(daykey(d)) in ("drift_up", "pullback")]
                use_r = [d for d in r_dates if labels_by_key.get(daykey(d)) in ("sideways", "bear")]
            elif rule == "mom_priority":
                r_set = {daykey(d) for d in m_dates}
                use_m, use_r = m_dates, [d for d in r_dates if daykey(d) not in r_set]
            else:
                use_m, use_r = m_dates, r_dates

            ex_by_day = {}
            for d in use_m: ex_by_day[daykey(d)] = mom_ex
            for d in use_r: ex_by_day.setdefault(daykey(d), rev_ex)   # momentum wins collisions by insertion order? no—
            # explicit collision rule already applied above; setdefault guards double-listed days toward the first loop's policy
            entries = sorted(set(use_m) | set(use_r))
            curve, trades = replay_sleeve(win_px, entries, exits=ExitPolicy(), sizing=SizingPolicy(),
                                          exits_by_date=ex_by_day)
            years = len(curve) / 252.0
            sleeve_end = float(curve.iloc[-1]) / CASH0
            bh_end = float(win_px.iloc[-1]) / float(win_px.iloc[0])
            cagr_s = sleeve_end ** (1 / years) - 1 if years > 0 and sleeve_end > 0 else 0.0
            cagr_b = bh_end ** (1 / years) - 1 if years > 0 and bh_end > 0 else 0.0
            capture = cagr_s / cagr_b if cagr_b > 0 else None

            def mdd(vals):
                v = np.asarray(vals, float); pk = np.maximum.accumulate(v)
                return float(np.nanmax(1 - v / pk))
            dd_s, dd_b = mdd(curve.to_numpy(float)), mdd(win_px.to_numpy(float))
            dd_ratio = dd_s / dd_b if dd_b > 0 else None
            P = capture / dd_ratio if capture is not None and dd_ratio else None
            r_eq = curve.pct_change().fillna(0).to_numpy(float)
            r_px = win_px.pct_change().fillna(0).reindex(curve.index).to_numpy(float)
            expo = float(np.mean(np.clip(np.abs(r_eq) / (np.abs(r_px) + 1e-12), 0, 1)))
            if capture is not None: agg["capture"].append(capture)
            if dd_ratio is not None: agg["dd_ratio"].append(dd_ratio)
            if P is not None: agg["P"].append(P)
            agg["expo"].append(expo)

            if len(trades):
                tr = trades.copy()
                tr["regime"] = [labels_by_key.get(daykey(t), "unlabeled") for t in tr["entry"]]
                bmap = agg["buckets"]
                for rg, g in tr.groupby("regime"):
                    bb = bmap.setdefault(str(rg), {"n": 0, "sum_ret": 0.0, "wins": 0})
                    r_ = g["net_ret"].to_numpy(float)
                    bb["n"] += len(g); bb["sum_ret"] += float(r_.sum()); bb["wins"] += int((r_ > 0).sum())
            # split-half wealth multiples (stability)
            mid_i = int(np.searchsorted(keys, np.datetime64(SPLIT, "D").astype("datetime64[D]").astype(np.int64)))
            for tag_name, sl in (("h1", slice(0, max(mid_i, 1))), ("h2", slice(mid_i, len(curve)))):
                c_sub = curve.iloc[sl]
                px_sub = win_px.iloc[sl]
                ys = len(c_sub) / 252.0
                if ys < 2: continue
                ms = float(c_sub.iloc[-1]) / CASH0
                mb = float(px_sub.iloc[-1]) / float(px_sub.iloc[0])
                agg["halves"].setdefault(tag_name, []).append(round(ms / mb if mb > 0 else np.nan, 3))

        bucket_summary = {rg: {"n": v["n"], "ev%": round(v["sum_ret"] / v["n"] * 100, 2),
                               "win%": round(v["wins"] / v["n"] * 100, 1)}
                          for rg, v in sorted(agg["buckets"].items())}
        rows.append({"config": name,
                     "capture_mean": round(float(np.mean(agg["capture"])), 3) if agg["capture"] else None,
                     "dd_ratio_mean": round(float(np.mean(agg["dd_ratio"])), 3) if agg["dd_ratio"] else None,
                     "P_score_mean": round(float(np.mean(agg["P"])), 3) if agg["P"] else None,
                     "exposure_mean": round(float(np.mean(agg["expo"])), 3),
                     "half1_ratio_mean": round(float(np.nanmean(agg["halves"].get("h1", [np.nan]))), 3),
                     "half2_ratio_mean": round(float(np.nanmean(agg["halves"].get("h2", [np.nan]))), 3),
                     "regime_buckets": bucket_summary})

    df = pd.DataFrame(rows).sort_values("P_score_mean", ascending=False)
    print(df.to_string())
    with open(out_dir / "composite_full.json", "w") as f:
        json.dump(rows, f, indent=1, default=str)
    df.to_csv(out_dir / "composite_ranked.csv", index=False)
    print(f"\n[saved] {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    raise SystemExit(main())
