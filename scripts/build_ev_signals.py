"""EV-trigger prep: rebuild the loop's frozen models keeping FULL outcome probabilities + y_ret.

Why this exists: ``scored_<track>.pkl`` kept only scalar P(+1). A calibration curve E[y|P(+1)] is
order-equivalent to ANY quantile cut of P(+1) -> structurally identical entry sets. The genuine
"EV trigger" needs the 3-way softmax [p_stop, p_timeout, p_target] combined with class-conditional
expected returns r̄_k estimated from TRAIN-era OOF rows:

    EV(d) = Σ_k p_k(d) · r̄_k        with r̄_k = mean realized net y_ret of barrier class k (TRAIN OOF only)

This script replicates scripts/build_opt_loop_signals.fit_track EXACTLY (same folds, seeds, prep,
frozen feature lists, pooled TRAIN rows) but stores:
  * oof_frame : ticker/date/p_stop/p_to/p_tgt/y_ret/code   (fold-covered rows only)
  * test_frame: ticker/date/p_stop/p_to/p_tgt              (deployed full-train artifact)
  * rbar      : {0,1,2} class-mean net returns from the TRAIN pool (never TEST)
  * q60_cut parity check vs the existing bundle (must match to 1e-9 or we stop loudly).

Output: .agents/cache/opt_loop/ev_<track>.pkl

Usage: python scripts/build_ev_signals.py [--tickers SPY AAPL TSLA NVDA]
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sleeve_signals import (CACHE_DIR, TEST_START, TRACK_SPECS, apply_prep,
                                        candidate_frame, fit_prep, make_model, purged_expanding_folds)
from scripts.build_opt_loop_signals import _spy_close, frozen_feats


def build_track(track: str, tickers: list[str], spy_close: pd.Series) -> dict:
    kind = "logreg" if track == "momentum" else "nn"
    feats = frozen_feats(track)

    xs, ys = [], []
    for tk in tickers:
        payload = candidate_frame(tk, track, spy_close)
        x, y = payload["X"], payload["y"]
        tr = np.asarray(x["signal_date"] < TEST_START)
        xf = x.loc[tr].reset_index(drop=True); yf = y.loc[tr].reset_index(drop=True)
        xf["ticker"] = tk; xs.append(xf); ys.append(yf)
    X = pd.concat(xs, ignore_index=True); Y = pd.concat(ys, ignore_index=True)
    order = np.lexsort((np.arange(len(X)), X["signal_date"].values))
    X, Y = X.iloc[order].reset_index(drop=True), Y.iloc[order].reset_index(drop=True)

    Xraw = X.reindex(columns=feats).to_numpy(dtype=np.float64)
    codes = (Y["y_barrier"].astype(int).to_numpy() + 1)      # {-1,0,1} -> {0,1,2}
    y_ret = Y["y_ret"].astype(float).to_numpy()

    folds = purged_expanding_folds(len(codes))
    oof_P = np.full((len(codes), 3), np.nan)
    t0 = time.time()
    for tr_pos, va_pos in folds:
        mm = make_model(kind)
        st = fit_prep(Xraw[tr_pos])
        mm.fit(apply_prep(Xraw[tr_pos], st), codes[tr_pos])
        oof_P[va_pos] = mm.p_matrix(apply_prep(Xraw[va_pos], st))
    covered = np.isfinite(oof_P[:, 0])

    # class-conditional expected net returns from TRAIN OOF rows ONLY
    rbar = {}
    for k in range(3):
        m = covered & (codes == k)
        rbar[k] = float(np.mean(y_ret[m])) if m.any() else 0.0

    # parity check against the existing bundle's scalar cut
    old_path = CACHE_DIR / f"scored_{track}.pkl"
    q60_new = float(np.quantile(oof_P[covered, 2], 0.60))
    with open(old_path, "rb") as f:
        old = pickle.load(f)
    assert abs(q60_new - old["q60_cut"]) < 1e-9, \
        f"{track}: rebuilt q60 {q60_new} != bundle {old['q60_cut']} — protocol drift; STOP."
    print(f"[{track}/{kind}] folds={len(folds)} covered={int(covered.sum())} "
          f"q60_parity=OK ({time.time()-t0:.1f}s) | rbar(stop,to,tgt)=" +
          ", ".join(f"{rbar[k]*100:+.2f}%" for k in range(3)))

    oof_frame = pd.DataFrame({"ticker": X.loc[covered, "ticker"].values,
                              "date": np.asarray(X.loc[covered, "signal_date"]),
                              "p_stop": oof_P[covered, 0], "p_to": oof_P[covered, 1],
                              "p_tgt": oof_P[covered, 2], "y_ret": y_ret[covered],
                              "code": codes[covered]})

    stats_full = fit_prep(Xraw)
    deployed = make_model(kind).fit(apply_prep(Xraw, stats_full), codes)
    te_frames = []
    for tk in tickers:
        payload = candidate_frame(tk, track, spy_close)
        x = payload["X"]; m = np.asarray(x["signal_date"] >= TEST_START)
        if not m.any(): continue
        xf = x.loc[m]
        P = deployed.p_matrix(apply_prep(xf.reindex(columns=feats).to_numpy(dtype=np.float64), stats_full))
        te_frames.append(pd.DataFrame({"ticker": tk, "date": xf["signal_date"].values,
                                       "p_stop": P[:, 0], "p_to": P[:, 1], "p_tgt": P[:, 2]}))
    test_frame = pd.concat(te_frames, ignore_index=True) if te_frames else pd.DataFrame()

    return {"track": track, "kind": kind, "feats": feats, "q60_cut": q60_new,
            "rbar": rbar, "oof_frame": oof_frame, "test_frame": test_frame}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="*", default=["SPY", "AAPL", "TSLA", "NVDA"])
    args = ap.parse_args(argv)
    spy_close = _spy_close()
    for track in TRACK_SPECS:
        bundle = build_track(track, args.tickers, spy_close)
        with open(CACHE_DIR / f"ev_{track}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"[saved ] ev_{track}.pkl | oof rows {len(bundle['oof_frame'])}, "
              f"test rows {len(bundle['test_frame'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
