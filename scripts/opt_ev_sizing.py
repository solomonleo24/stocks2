"""EV-as-sizing-conviction pass: fire EVERY candidate from both tracks; size by predicted EV.

Uses experiments.sleeve_opt.replay_sleeve(ev_map=..., ev_sizing=EVSizing(...)): per-day EV comes
from each track's own model (r̄-class means x full softmax; addendum-4 artifacts). Transforms swept
on TRAIN era under the locked lens:

  ref     : flat union, no EV scaling (reference; hold exits via union default)
  step_gN : mult = base below floor(q10), else clip(((ev-floor)/span)**gamma, lo, hi); gamma in {1,2,3}
  tanh_kK : smooth approximation mult = base + (hi-base)*tanh(K*(ev-mean)/std), implemented as
            gamma-1 power of a shifted-normalized EV with matching curvature at center

Calibration constants come ONLY from pooled TRAIN-OOF EVs (q10/mean/std/span). TEST-era reads would
reuse these exact constants on deployed-artifact EVs — nothing here recalibrates per window.

Usage: python scripts/opt_ev_sizing.py [--test]   # --test performs the single marker-guarded read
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

from experiments.sleeve_opt import CASH0, ExitPolicy, SizingPolicy, load_prices, replay_sleeve, \
    EVSizing
from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]
SPAN_NS = 86_400_000_000_000
TRAIN_LO, TRAIN_HI = pd.Timestamp("2000-01-01"), pd.Timestamp("2023-12-31")
MOM_EX = ExitPolicy(trail_pct=0.10, timeout_bars=60)
REV_EX = ExitPolicy(tp_pct=0.08)


def daykey(ts) -> int:
    return int(pd.Timestamp(ts).normalize().value // SPAN_NS)


def mdd(v):
    v = np.asarray(v, float); pk = np.maximum.accumulate(v)
    return float(np.nanmax(1 - v / pk)) * 100 if len(v) else 0.0


class TrackEV:
    """Per-track OOF (train-era) and deployed (test-era) EV maps keyed (ticker, daykey)."""

    def __init__(self, track: str):
        with open(CACHE_DIR / f"ev_{track}.pkl", "rb") as f:
            b = pickle.load(f)
        rb = {int(k): float(v) for k, v in b["rbar"].items()}
        oof = b["oof_frame"]; te = b["test_frame"]
        self.oof_map = {(tk, daykey(d)): float(ps * rb[0] + pt * rb[1] + pg * rb[2])
                        for tk, d, ps, pt, pg in zip(oof.ticker, oof.date, oof.p_stop, oof.p_to, oof.p_tgt)}
        self.te_map = {}
        if len(te):
            self.te_map = {(tk, daykey(d)): float(ps * rb[0] + pt * rb[1] + pg * rb[2])
                           for tk, d, ps, pt, pg in zip(te.ticker, te.date, te.p_stop, te.p_to, te.p_tgt)}


def build_legs(tracks: dict[str, TrackEV], tk: str, lo: pd.Timestamp, hi: pd.Timestamp):
    """Union candidate dates both tracks in window -> (entries, exits_by_day, ev_by_day)."""
    era_test = lo >= TEST_START
    spy_close = None
    ex_by_day: dict[int, ExitPolicy] = {}
    ev_by_day: dict[int, float] = {}
    from experiments.sleeve_opt import load_prices as _lp   # local alias to avoid recompute; caller passes prices via closure normally
    return None  # replaced below (kept signature simple; real builder needs price handle)


class Runner:
    def __init__(self, prices: dict[str, pd.Series], tracks: dict[str, TrackEV]):
        self.prices = prices
        self.tracks = tracks
        self.spy_close = prices["SPY"].sort_index()

    def legs(self, tk: str, lo, hi):
        era_test = lo >= TEST_START
        ex_by_day: dict[int, ExitPolicy] = {}
        ev_by_day: dict[int, float] = {}
        for name, t in self.tracks.items():
            x = candidate_frame(tk, name, self.spy_close)["X"]
            m = np.asarray((x.signal_date >= lo) & (x.signal_date <= hi + pd.Timedelta(days=3)))
            for d in pd.DatetimeIndex(x.loc[m, "signal_date"]).unique():
                k = daykey(d)
                if k not in ex_by_day:                       # first track listed wins collisions (mom priority)
                    ex_by_day[k] = MOM_EX if name == "momentum" else REV_EX
                ev = (t.te_map if era_test else t.oof_map).get((tk, k))
                if ev is not None:
                    ev_by_day.setdefault(k, ev)              # keep the winning-leg's EV on dupe days
        entries = sorted(pd.Timestamp(k * SPAN_NS, unit="ns") for k in ex_by_day)
        return entries, ex_by_day, ev_by_day

    def window_px(self, tk: str, lo, hi):
        px = self.prices[tk].sort_index()
        return px[np.asarray((px.index >= lo) & (px.index <= hi + pd.Timedelta(days=3)))]


def evaluate(runner: Runner, cfg_name: str, lo, hi, sz: SizingPolicy, ev_spec: dict | None,
             half_split=False):
    per, curves_h = {}, {}
    for tk in TICKERS:
        entries, ex_by_day, ev_by_day = runner.legs(tk, lo, hi)
        win_px = runner.window_px(tk, lo, hi)
        evs = EVSizing(**ev_spec) if ev_spec is not None else None
        curve, trades = replay_sleeve(win_px, entries, ExitPolicy(), sz,
                                      exits_by_date=ex_by_day, ev_map=ev_by_day, ev_sizing=evs)
        yrs = max(len(curve) / 252.0, 1e-9)
        mult = float(curve.iloc[-1]) / CASH0
        bhm = float(win_px.iloc[-1] / win_px.iloc[0])
        cagr_b = bhm ** (1 / yrs) - 1 if bhm > 0 else 0.0
        capture = (max(mult, 1e-9) ** (1 / yrs) - 1) / cagr_b if cagr_b > 0 else None
        dd_ratio = mdd(curve.to_numpy()) / mdd(win_px.to_numpy(float))
        rets = curve.pct_change().dropna()
        sh = float(np.sqrt(252) * rets.mean() / rets.std()) if len(rets) > 1 else np.nan
        per[tk] = {"capture": round(capture, 3) if capture is not None else None,
                   "P_score": round(capture / dd_ratio, 3) if capture and dd_ratio else None,
                   "sharpe": round(sh, 3), "dd%": round(mdd(curve.to_numpy()), 1),
                   "n_trades": int(len(trades))}
        curves_h[tk] = curve
    caps = [v["capture"] for v in per.values() if v["capture"] is not None]
    ps = [v["P_score"] for v in per.values() if v["P_score"] is not None]
    out = {"config": cfg_name,
           "fires_total": int(sum(v["n_trades"] for v in per.values())),
           "capture_mean": round(float(np.mean(caps)), 3) if caps else None,
           "P_score_mean": round(float(np.mean(ps)), 3) if ps else None,
           "sharpe_mean4": round(float(np.nanmean([v["sharpe"] for v in per.values()])), 3),
           **{f"{t[:3]}_sh": per[t]["sharpe"] for t in TICKERS},
           **{f"{t[:3]}_dd%": per[t]["dd%"] for t in TICKERS}}
    if half_split:
        SPLIT = pd.Timestamp("2012-01-01")
        h1s, h2s = [], []
        for tk in TICKERS:
            wp = runner.window_px(tk, lo, hi)
            mid = int(np.searchsorted(wp.index.values.astype("datetime64[D]").astype(np.int64),
                                      np.datetime64(SPLIT, "D").astype("datetime64[D]").astype(np.int64)))
            c = curves_h[tk]
            r1, r2 = c.iloc[:mid].pct_change().dropna(), c.iloc[mid:].pct_change().dropna()
            h1s.append(float(np.sqrt(252) * r1.mean() / r1.std()) if len(r1) > 1 else np.nan)
            h2s.append(float(np.sqrt(252) * r2.mean() / r2.std()) if len(r2) > 1 else np.nan)
        out["h1_sharpe"] = round(float(np.nanmean(h1s)), 3)
        out["h2_sharpe"] = round(float(np.nanmean(h2s)), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    prices = load_prices(TICKERS)
    tracks = {"momentum": TrackEV("momentum"), "reversion": TrackEV("reversion")}
    runner = Runner(prices, tracks)

    all_oof_ev = np.concatenate([np.fromiter(t.oof_map.values(), float) for t in tracks.values()])
    q10, med, q90 = np.quantile(all_oof_ev, [0.10, 0.50, 0.90])
    span = float(max(q90 - q10, 1e-6))
    mu_c = float(all_oof_ev.mean()); sd_c = float(max(all_oof_ev.std(), 1e-6))
    print(f"pooled TRAIN-OOF EV: q10={q10:+.4f} med={med:+.4f} q90={q90:+.4f} span={span:.4f} mean={mu_c:+.4f} std={sd_c:.4f}")

    if args.test:
        marker = ROOT / "data" / "sandbox_reports" / ".ev_sizing_freeze.done"
        if marker.exists():
            print(f"[refused] EV-sizing freeze read done ({marker.read_text().strip()}); pre-register or --force.")
            return 1
        hi = pd.Timestamp("2099-01-01")
        rows = []
        for name, spec in [("REF_flat_union_vol25", None),
                           ("step_g2_b0.35", dict(enabled=True, floor=float(q10), span=span, gamma=2.0,
                                                  base_mult=0.35, hi_cap=1.0, lo_cap=0.05)),
                           ("tanh_k1_approx", dict(enabled=True, floor=float(mu_c - sd_c), span=sd_c, gamma=1.0,
                                                   base_mult=0.30, hi_cap=1.0, lo_cap=0.05))]:
            r = evaluate(runner, name, TEST_START, hi, SizingPolicy(target_vol=0.25), spec)
            rows.append(r); print(json.dumps(r, indent=1))
        out_dir = ROOT / "data" / "sandbox_reports" / f"ev_sizing_test_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "test_read.json", "w") as f: json.dump(rows, f, indent=1, default=str)
        marker.write_text(out_dir.name + "\n")
        return 0

    SZ25 = SizingPolicy(target_vol=0.25)
    configs = [("REF_flat_union_hold_vol25", None)]
    for g in (1.0, 2.0, 3.0):
        for b in (0.20, 0.35):
            configs.append((f"step_g{g:g}_b{b:.2f}", dict(enabled=True, floor=float(q10), span=span,
                            gamma=g, base_mult=b, hi_cap=1.0, lo_cap=0.05)))
    # tanh-like: normalized EV shifted so center sits at midpoint of [base..hi]; power-1 on positive part approximates S-curve curvature
    for k in (0.5, 1.0, 2.0):
        configs.append((f"scurve_k{k:g}", dict(enabled=True, floor=float(mu_c - sd_c / max(k, 1e-9)),
                        span=float(sd_c), gamma=1.0, base_mult=0.30, hi_cap=1.0, lo_cap=0.05)))

    rows = []
    for name, spec in configs:
        r = evaluate(runner, f"{name}", TRAIN_LO, TRAIN_HI, SZ25, spec, half_split=True)
        rows.append(r)
        print(f"[{time.time()-t0:6.1f}s] {r['config']:<24} cap {r['capture_mean']} P {r['P_score_mean']} "
              f"sh {r['sharpe_mean4']} h1 {r.get('h1_sharpe')} h2 {r.get('h2_sharpe')}")
    df = pd.DataFrame(rows).sort_values(["P_score_mean", "sharpe_mean4"], ascending=False)
    out_dir = ROOT / "data" / "sandbox_reports" / f"ev_sizing_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ev_sizing_train.json", "w") as f:
        json.dump({"calibration": {"q10": float(q10), "med": float(med), "q90": float(q90),
                                   "span": span, "mean": mu_c, "std": sd_c}, "configs": rows}, f, indent=1, default=str)
    df.to_csv(out_dir / "ev_sizing_train.csv", index=False)
    print(f"\n[saved] {out_dir.relative_to(ROOT)} | {len(configs)} configs ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    raise SystemExit(main())
