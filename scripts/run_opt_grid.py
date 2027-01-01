"""Locked-metric factorial grid for the sleeve optimization loop (protocol note #4).

One pass evaluates exits x sizing x gate-quantile x entry-filters x router assignments on the
TRAIN-era window (2000-01-01..2023-12-31) for SPY/AAPL/TSLA/NVDA:

    S(config) = mean_ticker ln(sleeve_final / buyhold_final)   [same bars both sides]

Guardrails (reported, never optimized): worst-leg maxDD, trade counts by entry-regime bucket.
Selection writes a ranked CSV; the operator picks a winner, re-runs split-half stability on it,
then scripts/freeze_read_opt_loop.py does the single TEST-era read.

Usage: python scripts/run_opt_grid.py [--top 25]
"""
from __future__ import annotations

import argparse
import itertools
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
    regime_by_date, replay_sleeve, sharpe_annual, trade_stats
from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]
WIN_START, WIN_END = pd.Timestamp("2000-01-01"), pd.Timestamp("2023-12-31")
SPAN_NS = 86_400_000_000_000


# --------------------------------------------------------------------------- shared context

class Ctx:
    def __init__(self):
        self.prices = load_prices(TICKERS)
        reg_map = regime_by_date()
        self.reg_by_daykey = {int(pd.Timestamp(k).value // SPAN_NS): v for k, v in reg_map.items()}
        self.arrays: dict[str, dict] = {}
        for tk in TICKERS:
            px = self.prices[tk].sort_index()
            daykeys = px.index.values.astype("datetime64[D]").astype(np.int64)
            labels = np.array([self.reg_by_daykey.get(int(k)) for k in daykeys], dtype=object)
            self.arrays[tk] = {"px": px, "closes": px.to_numpy(float), "daykeys": daykeys,
                               "labels": labels}
        # SMA cache for trend filters
        self.sma = {tk: {"sma100": px.rolling(100).mean(), "sma200": px.rolling(200).mean()}
                    for tk, px in ((t, self.arrays[t]["px"]) for t in TICKERS)}

    def label(self, tk: str, ts) -> str | None:
        a = self.arrays[tk]
        key = int(pd.Timestamp(ts).normalize().value // SPAN_NS)
        pos = int(np.searchsorted(a["daykeys"], key))
        if pos < len(a["daykeys"]) and a["daykeys"][pos] == key:
            return a["labels"][pos]
        return None


def build_signal_pool(ctx: Ctx):
    """TRAIN-era candidate dates + OOF scores per (track-leg, ticker); frozen q60 cuts scaled later."""
    spy_close = ctx.prices["SPY"]
    pool: dict[tuple[str, str], list] = {}
    oof: dict[tuple[str, str], pd.DataFrame] = {}
    cuts: dict[str, float] = {}
    for track in ("momentum", "reversion"):
        with open(CACHE_DIR / f"scored_{track}.pkl", "rb") as f:
            b = pickle.load(f)
        cuts[track] = b["q60_cut"]
        tr = b["train_scores"].copy(); tr["date"] = pd.DatetimeIndex(tr["date"])
        leg_raw = "mom_raw" if track == "momentum" else "rev_raw"
        for tk in TICKERS:
            sub = tr[tr.ticker == tk].reset_index(drop=True)
            oof[(leg_raw, tk)] = sub
            payload = candidate_frame(tk, track, spy_close)
            x = payload["X"]; m = np.asarray(x.signal_date < TEST_START) & \
                (x.signal_date >= WIN_START)
            pool[(leg_raw, tk)] = sorted(pd.DatetimeIndex(x.loc[m, "signal_date"]).unique())
    return pool, oof, cuts


# --------------------------------------------------------------------------- config evaluation

def filtered_dates(ctx, dates, mode: str | None, tk: str) -> list:
    """Optional ticker-level trend filter at signal day (note: uses only past SMA values)."""
    if mode is None:
        return dates
    px, sma = ctx.prices[tk], ctx.sma[tk]["sma100" if mode == "below100" else "sma200"]
    out = []
    for d in dates:
        ts = pd.Timestamp(d)
        v = sma.get(ts)
        c = px.get(ts)
        if v is None or pd.isna(v) or c is None or pd.isna(c):
            continue
        if (mode == "above200" and float(c) > float(v)) or (mode == "below100" and float(c) <= float(v)):
            out.append(d)
    return out


def gated(pool_oof, cut: float, tk: str, leg_raw: str, qscale: float) -> list:
    sub = pool_oof[(leg_raw, tk)]
    fired = sub.loc[sub.p_oof >= cut * qscale, "date"]
    return sorted(pd.DatetimeIndex(fired).unique())


def eval_config(name: str, legs: dict[str, dict], exits_by_leg: dict, sizing_by_leg: dict,
                scores_by_key: dict | None, ctx: Ctx) -> dict:
    """S per note #4 + guardrails. legs: {leg_name: {ticker: [entry dates]}}."""
    ratios, dds, rows = [], [], []
    regime_trade_counts: dict[str, int] = {}
    for leg_name, by_tk in legs.items():
        ex = exits_by_leg.get(leg_name, ExitPolicy())
        sz = sizing_by_leg.get(leg_name, SizingPolicy())
        for tk in TICKERS:
            a = ctx.arrays[tk]
            win = (a["px"].index >= WIN_START) & (a["px"].index <= WIN_END + pd.Timedelta(days=3))
            win_px = a["px"][win]
            sc = (scores_by_key or {}).get((leg_name, tk))
            entries = by_tk.get(tk, [])
            curve, trades = replay_sleeve(win_px, entries, exits=ex, sizing=sz, scores=sc)
            day_ns = lambda x: np.datetime64(x, "D").astype("datetime64[D]").astype(np.int64)
            first_i = int(np.searchsorted(a["daykeys"], day_ns(WIN_START)))
            last_i = min(len(a["closes"]) - 1,
                         int(np.searchsorted(a["daykeys"], day_ns(WIN_END), side="right")) - 1)
            px_start, px_end = float(a["closes"][first_i]), float(a["closes"][max(first_i, last_i)])
            sleeve_mult = float(curve.iloc[-1]) / 100_000.0 if len(curve) else 1.0
            bh_mult_w = px_end / px_start if px_start > 0 else 1.0
            ratio = sleeve_mult / bh_mult_w if bh_mult_w > 0 else np.nan
            ratios.append(ratio)
            dd = max_drawdown_pct(curve) if len(curve) else 0.0
            dds.append(dd)
            if len(trades):
                lab_now = {int(k): v for k, v in zip(a["daykeys"], a["labels"])}
                ent_labels = [lab_now.get(int(pd.Timestamp(t).normalize().value // SPAN_NS)) for t in trades["entry"]]
                for rg, n in pd.Series(ent_labels).value_counts().items():
                    regime_trade_counts[str(rg)] = regime_trade_counts.get(str(rg), 0) + int(n)
            rows.append({"ticker": tk, "leg": leg_name, "sleeve_mult": round(sleeve_mult, 3),
                         "bh_mult_window": round(bh_mult_w, 3), "ratio": round(float(ratio), 4),
                         "maxdd%": dd, "n_trades": int(len(trades)),
                         **{f"tr_{k}": v for k, v in trade_stats(trades).items()}})
    S = round(float(np.mean(np.log(np.asarray(ratios, float)))), 4) if ratios and np.isfinite(ratios).all() else None
    return {"config": name, "S_wealth_ratio_log": S,
            "worst_maxdd%": round(max(dds), 2) if dds else None,
            "mean_ratio": round(float(np.nanmean(ratios)), 4) if ratios else None,
            "regime_entry_counts": regime_trade_counts, "per_ticker_leg": rows}


# --------------------------------------------------------------------------- factorial grid

def run_grid(ctx: Ctx, pool, oof, cuts, top: int = 25):
    results = []
    exits = {
        "hold": ExitPolicy(),
        "tp8": ExitPolicy(tp_pct=0.08),
        "trail10": ExitPolicy(trail_pct=0.10),
        "to40": ExitPolicy(timeout_bars=40),
        "tp8_to60": ExitPolicy(tp_pct=0.08, timeout_bars=60),
        "trail10_to60": ExitPolicy(trail_pct=0.10, timeout_bars=60),
    }
    sizings = {"vol20": SizingPolicy(), "vol30": SizingPolicy(target_vol=0.30)}
    qscales = [0.8, 1.0, 1.3]                       # relative to frozen q60 cut (lower=q more selective)
    mom_filters = [None, "above200"]
    rev_filters = [None, "below100"]
    routers = ["both_gates", "mom_only", "rev_only_sideways", "router_regime_split"]

    t0 = time.time()
    n_cfg = 0
    for ex_name, r_name, q, mf, rf in itertools.product(exits, routers, qscales, mom_filters, rev_filters):
        legs: dict[str, dict] = {}
        if r_name == "both_gates":
            legs["mom"] = {tk: gated(oof, cuts["momentum"], tk, "mom_raw", q) and
                              filtered_dates(ctx, gated(oof, cuts["momentum"], tk, "mom_raw", q), mf, tk)
                           for tk in TICKERS}
            legs["rev"] = {tk: filtered_dates(ctx, gated(oof, cuts["reversion"], tk, "rev_raw", q), rf, tk)
                           for tk in TICKERS}
        elif r_name == "mom_only":
            legs["mom"] = {tk: filtered_dates(ctx, gated(oof, cuts["momentum"], tk, "mom_raw", q), mf, tk)
                           for tk in TICKERS}
        elif r_name == "rev_only_sideways":
            legs["rev"] = {tk: [d for d in gated(oof, cuts["reversion"], tk, "rev_raw", q)
                                if ctx.label(tk, d) == "sideways"] for tk in TICKERS}
        else:  # router_regime_split: momentum entries only on drift_up days; reversion only sideways/bear
            legs["routed"] = {}
            merged = {}
            for tk in TICKERS:
                m_d = [d for d in gated(oof, cuts["momentum"], tk, "mom_raw", q) if ctx.label(tk, d) in ("drift_up", "pullback")]
                m_d = filtered_dates(ctx, m_d, mf, tk)
                r_d = [d for d in gated(oof, cuts["reversion"], tk, "rev_raw", q) if ctx.label(tk, d) in ("sideways", "bear")]
                r_d = filtered_dates(ctx, r_d, rf, tk)
                merged[tk] = sorted(set(m_d) | set(r_d))
            legs["routed"] = merged

        pol = ExitPolicy(tp_pct=exits[ex_name].tp_pct, trail_pct=exits[ex_name].trail_pct,
                         timeout_bars=exits[ex_name].timeout_bars)
        exits_by_leg = {ln: pol for ln in legs}
        cfg_name = f"{r_name}|{ex_name}|q{q:.1f}|mf={mf}|rf={rf}"
        res = eval_config(cfg_name, legs, exits_by_leg, {ln: sizings["vol20"] for ln in legs}, None, ctx)
        results.append(res)
        n_cfg += 1

    # second pass: sizing variants on the exit family x router space at frozen cut only
    for ex_name, r_name in itertools.product(exits, routers):
        legs = _legs_for(r_name, q=1.0, mf=None, rf=None, oof=oof, cuts=cuts, ctx=ctx)
        exits_by_leg = {ln: ExitPolicy(**{k: getattr(exits[ex_name], k) for k in ("tp_pct", "trail_pct", "timeout_bars")})
                        for ln in legs}
        for s_name, sz in (("vol10", SizingPolicy(target_vol=0.10)), ("vol30", SizingPolicy(target_vol=0.30))):
            res = eval_config(f"SIZING|{r_name}|{ex_name}|{s_name}", legs, exits_by_leg,
                              {ln: sz for ln in legs}, None, ctx)
            results.append(res); n_cfg += 1

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("per_ticker_leg",)} for r in results])
    df = df.sort_values("S_wealth_ratio_log", ascending=False).reset_index(drop=True)
    print(df.head(top).to_string())
    print(f"\n[grid] {n_cfg} configs in {time.time()-t0:.1f}s")
    return df, results


def _legs_for(r_name, q, mf, rf, oof, cuts, ctx):
    legs = {}
    if r_name == "both_gates":
        legs["mom"] = {tk: filtered_dates(ctx, gated(oof, cuts["momentum"], tk, "mom_raw", q), mf, tk) for tk in TICKERS}
        legs["rev"] = {tk: filtered_dates(ctx, gated(oof, cuts["reversion"], tk, "rev_raw", q), rf, tk) for tk in TICKERS}
    elif r_name == "mom_only":
        legs["mom"] = {tk: filtered_dates(ctx, gated(oof, cuts["momentum"], tk, "mom_raw", q), mf, tk) for tk in TICKERS}
    elif r_name == "rev_only_sideways":
        legs["rev"] = {tk: [d for d in gated(oof, cuts["reversion"], tk, "rev_raw", q) if ctx.label(tk, d) == "sideways"] for tk in TICKERS}
    else:
        merged = {}
        for tk in TICKERS:
            m_d = filtered_dates(ctx, [d for d in gated(oof, cuts["momentum"], tk, "mom_raw", q)
                                       if ctx.label(tk, d) in ("drift_up", "pullback")], mf, tk)
            r_d = filtered_dates(ctx, [d for d in gated(oof, cuts["reversion"], tk, "rev_raw", q)
                                       if ctx.label(tk, d) in ("sideways", "bear")], rf, tk)
            merged[tk] = sorted(set(m_d) | set(r_d))
        legs["routed"] = merged
    return legs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args(argv)
    out_dir = ROOT / "data" / "sandbox_reports" / f"opt_grid_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ctx = Ctx()
    pool, oof, cuts = build_signal_pool(ctx)
    print(f"[init] {time.time()-t0:.1f}s | cuts={cuts}")
    df, results = run_grid(ctx, pool, oof, cuts, top=args.top)
    df.to_csv(out_dir / "grid_ranked.csv", index=False)
    with open(out_dir / "grid_full.json", "w") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"[saved] {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
