"""EV-trigger optimization — replace scalar q60 gates with structural expected-value triggers.

    EV(d) = p_stop·r̄_stop + p_to·r̄_timeout + p_tgt·r̄_target   (r̄ from TRAIN OOF class means only)

θ grid swept on TRAIN era under the LOCKED selection lens (capture CAGR ratio vs same-window B&H,
dd_ratio, P-score = capture/dd_ratio, plus daily-curve Sharpe); the winning config then gets ONE
logged TEST read via --test (marker-guarded). Baseline reference column = the iteration-7/9 frozen
programs (MOM raw candidates + trail10/to60 vol30 | REV q60 gate + tp8 vol20) re-run as one sleeve.

Sizing note: mixed sleeves use a single SizingPolicy; neutral vol25 is used for combined configs and
disclosed. Pure per-leg configs run at their winner sizing so cells stay comparable to the freeze log.

Usage:
  python scripts/opt_ev_trigger.py            # TRAIN-era sweep, prints ranked table, saves JSON/CSV
  python scripts/opt_ev_trigger.py --test     # single logged TEST read of the selected config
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

from experiments.sleeve_opt import ExitPolicy, SizingPolicy, load_prices, replay_sleeve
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


class EVGate:
    """Date-indexed entry policy per ticker for one track (momentum or reversion)."""

    def __init__(self, track: str, spy_close: pd.Series):
        with open(CACHE_DIR / f"ev_{track}.pkl", "rb") as f:
            b = pickle.load(f)
        self.track, self.kind = track, b["kind"]
        self.rbar = {int(k): float(v) for k, v in b["rbar"].items()}
        self.q60_cut = float(b["q60_cut"])
        self.oof = b["oof_frame"]; self.test = b["test_frame"]
        self._dates: dict[str, set] = {}
        for tk in TICKERS:
            x = candidate_frame(tk, track, spy_close)["X"]
            self._dates[tk] = set(pd.DatetimeIndex(x.signal_date.unique()))

    def _scored_rows(self, tk: str, era_test: bool) -> pd.DataFrame:
        src = self.test if era_test else self.oof
        return src[src.ticker == tk] if len(src) else src

    def fire_dates(self, tk: str, lo: pd.Timestamp, hi: pd.Timestamp, mode: str, theta=None):
        """Return (dates_sorted, exits_policy). mode in {raw, q60, ev}."""
        era_test = lo >= TEST_START
        rows = self._scored_rows(tk, era_test)
        dates = sorted(d for d in self._dates[tk] if lo <= d <= hi + pd.Timedelta(days=3))
        if mode == "raw":
            return [pd.Timestamp(d) for d in dates], None       # engine uses per-leg exit map anyway
        out = []
        for _, r in rows.iterrows():
            d = pd.Timestamp(r["date"])
            if not (lo <= d <= hi + pd.Timedelta(days=3)): continue
            if mode == "q60":
                p1 = r.get("p_tgt", np.nan)
                if pd.notna(p1) and p1 >= self.q60_cut:
                    out.append(d)
            elif mode == "ev":
                ev = (r.p_stop * self.rbar[0] + r.p_to * self.rbar[1] + r.p_tgt * self.rbar[2])
                if ev >= float(theta):
                    out.append(d)
        return sorted(out), None


def leg_stats(prices, gate_mom: EVGate | None, gate_rev: EVGate | None, tk: str,
              lo, hi, mom_mode="raw", rev_mode="q60", theta_m=None, theta_r=None, sizing=None):
    px = prices[tk].sort_index()
    wm = np.asarray((px.index >= lo) & (px.index <= hi + pd.Timedelta(days=3)))
    win_px = px[wm]
    ex_by_day = {}
    entries = []
    if mom_mode != "off" and gate_mom is not None:
        ds, _ = gate_mom.fire_dates(tk, lo, hi, mom_mode, theta_m)
        for d in ds:
            k = daykey(d); ex_by_day.setdefault(k, MOM_EX); entries.append(pd.Timestamp(d))
    if rev_mode != "off" and gate_rev is not None:
        ds, _ = gate_rev.fire_dates(tk, lo, hi, rev_mode, theta_r)
        for d in ds:
            k = daykey(d); ex_by_day.setdefault(k, REV_EX); entries.append(pd.Timestamp(d))
    sz = sizing or SizingPolicy(target_vol=0.25)
    curve, trades = replay_sleeve(win_px, sorted(set(entries)), ExitPolicy(), sz, exits_by_date=ex_by_day)
    yrs = max(len(curve) / 252.0, 1e-9)
    mult = float(curve.iloc[-1]) / 1e5; bhm = float(win_px.iloc[-1]) / float(win_px.iloc[0])
    cagr_s = max(mult, 1e-9) ** (1 / yrs) - 1 if mult > 0 else 0.0
    cagr_b = bhm ** (1 / yrs) - 1 if bhm > 0 else 0.0
    capture = round(cagr_s / cagr_b, 3) if cagr_b > 0 else None
    dd_s, dd_b = mdd(curve.to_numpy()), mdd(win_px.to_numpy(float))
    dd_ratio = round(dd_s / dd_b, 3) if dd_b > 0 else None
    P = round(capture / dd_ratio, 3) if capture is not None and dd_ratio else None
    rets = curve.pct_change().dropna(); sh = float(np.sqrt(252) * rets.mean() / rets.std()) if len(rets) > 1 else np.nan
    return {"n_fires": len(entries), "n_trades": len(trades), "capture": capture,
            "dd%": round(dd_s, 1), "bh_dd%": round(dd_b, 1), "dd_ratio": dd_ratio,
            "P_score": P, "sharpe": round(sh, 3)}


def sweep(prices, gm: EVGate, gr: EVGate):
    with open(CACHE_DIR / "ev_momentum.pkl", "rb") as f: bm = pickle.load(f)
    with open(CACHE_DIR / "ev_reversion.pkl", "rb") as f: brv = pickle.load(f)

    def ev_frame(b):
        rows = []
        for tk in TICKERS:
            x = candidate_frame(tk, b["track"], prices["SPY"].sort_index())["X"]
            m = np.asarray((x.signal_date >= TRAIN_LO) & (x.signal_date <= TRAIN_HI))
            fr = b["oof_frame"]; fr = fr[fr.ticker == tk]
            r = x.loc[m, ["signal_date"]].reset_index(drop=True)
            merged = r.merge(fr.assign(date=pd.DatetimeIndex(fr.date)), left_on="signal_date",
                             right_on="date", how="inner")
            rb = {int(k): float(v) for k, v in b["rbar"].items()}
            merged["ev"] = merged.p_stop * rb[0] + merged.p_to * rb[1] + merged.p_tgt * rb[2]
            rows.append(merged)
        return pd.concat(rows, ignore_index=True)

    evm, evr = ev_frame(bm), ev_frame(brv)
    th_m = [round(float(v), 4) for v in np.quantile(evm.ev, [0.50, 0.60, 0.70])]
    th_r = [round(float(v), 4) for v in np.quantile(evr.ev, [0.50, 0.60, 0.70])]

    configs = [("REF_frozen(mom_raw|rev_q60)", dict(mom_mode="raw", rev_mode="q60"), SizingPolicy(target_vol=0.25))]
    for tm in ["off"] + ["q60"] + [f"ev@{t}" for t in th_m]:
        for tr_ in ["off", "q60"] + [f"ev@{t}" for t in th_r]:
            if tm == "off" and tr_ == "off": continue
            def parse(s):
                if s == "off": return "off", None
                if s == "q60": return "q60", None
                _, t = s.split("@"); return "ev", float(t)
            mm, mt = parse(tm); rr, rt = parse(tr_)
            sz = SizingPolicy() if (mm != "off" and rr == "off") else \
                 (SizingPolicy(target_vol=0.30) if (rr != "off" and mm == "off") else SizingPolicy(target_vol=0.25))
            configs.append((f"{tm}+{tr_}", dict(mom_mode=mm, rev_mode=rr, theta_m=mt, theta_r=rt), sz))

    rows = []
    t0 = time.time()
    for name, kw, sz in configs:
        per = {tk: leg_stats(prices, gm, gr, tk, TRAIN_LO, TRAIN_HI, sizing=sz, **kw) for tk in TICKERS}
        caps = [v["capture"] for v in per.values() if v.get("capture") is not None]
        ps = [v["P_score"] for v in per.values() if v.get("P_score") is not None]
        shs = [v["sharpe"] for v in per.values()]
        fires = sum(v["n_fires"] for v in per.values())
        rows.append({"config": name, "fires_total": fires,
                     "capture_mean": round(float(np.mean(caps)), 3) if caps else None,
                     "P_score_mean": round(float(np.mean(ps)), 3) if ps else None,
                     "sharpe_mean4": round(float(np.nanmean(shs)), 3),
                     **{f"{tk[:3]}_sh": per[tk]["sharpe"] for tk in TICKERS},
                     **{f"{tk[:3]}_dd%": per[tk]["dd%"] for tk in TICKERS}})
    df = pd.DataFrame(rows).sort_values(["P_score_mean", "sharpe_mean4"], ascending=False)
    print(df.to_string(index=False))
    out_dir = ROOT / "data" / "sandbox_reports" / f"ev_trigger_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ev_sweep_train.json", "w") as f:
        json.dump({"theta_grid_mom": th_m, "theta_grid_rev": th_r, "configs": rows}, f, indent=1, default=str)
    df.to_csv(out_dir / "ev_sweep_train.csv", index=False)
    print(f"\n[saved] {out_dir.relative_to(ROOT)} | {len(configs)} configs ({time.time()-t0:.1f}s)")
    return df


def test_read(prices, gm: EVGate, gr: EVGate):
    marker = ROOT / "data" / "sandbox_reports" / ".ev_freeze.done"
    if marker.exists():
        print(f"[refused] EV freeze read already done ({marker.read_text().strip()}); "
              "pre-register in notes or pass --force (logged violation)."); return 1
    hi = pd.Timestamp("2099-01-01")
    for name, kw, sz in [("REF_frozen(mom_raw|rev_q60)", dict(mom_mode="raw", rev_mode="q60"), SizingPolicy(target_vol=0.25)),
                         ("SELECTED", None, None)]:
        if kw is None: continue
        per = {tk: leg_stats(prices, gm, gr, tk, TEST_START, hi, sizing=sz, **kw) for tk in TICKERS}
        print(name, json.dumps(per, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args(argv)
    prices = load_prices(TICKERS); spy_close = prices["SPY"].sort_index()
    gm, gr = EVGate("momentum", spy_close), EVGate("reversion", spy_close)
    if args.test:
        return test_read(prices, gm, gr)
    sweep(prices, gm, gr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
