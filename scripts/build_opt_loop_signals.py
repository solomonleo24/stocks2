"""One-shot prep for the sleeve optimization loop: candidates + honest gated scores.

Design (locked as iteration-0 protocol note #1 in .agents/notes/strategy_optimization_loop.md):

* Candidates come from fresh ``build_dataset`` runs cached under .agents/cache/opt_loop/
  (SPY/TSLA never existed in stored panels; uniform builder keeps all four tickers identical).
* Per track we POOL the selection-universe tickers' TRAIN-era rows (< TEST_START) into one
  chronological frame and run the promoted protocol there: purged expanding folds -> OOF P(+1)
  per row -> q60 cut from that pooled OOF distribution -> ONE full-train refit artifact.
  Selection iterations may ONLY read ``p_oof`` (walk-forward-honest); TEST-era reads use the
  deployed artifact's ``p_test`` and happen exactly once at freeze time.
* Feature lists are frozen from the promoted artifacts: momentum = full-85 panel contract;
  reversion = pruned-70 kept_cols (feature_pruning_report.json), preserving panel order.
  Fresh-build frames supply every column by name (reindex -> NaN -> train-median impute).

Output cache: .agents/cache/opt_loop/scored_<track>.pkl
  {"feats": [...], "q60_cut": float,
   "train_scores": DataFrame[ticker, date, p_oof]      # covered rows only
   "test_scores":  DataFrame[ticker, date, p_plus1]}   # deployed-artifact scores, TEST era

Usage: python scripts/build_opt_loop_signals.py [--tickers SPY AAPL TSLA NVDA]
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

from experiments.sleeve_signals import (CACHE_DIR, TEST_START, TRACK_SPECS, apply_prep,
                                        build_all, candidate_frame, fit_prep, make_model,
                                        purged_expanding_folds)

DATA_MODELS = ROOT / "data" / "models" / "setup_datasets"


def frozen_feats(track: str) -> list[str]:
    """Feature list exactly as promoted: full-85 contract for momentum, pruned-70 for reversion."""
    with open(DATA_MODELS / f"{track}_buy_v1.pkl", "rb") as f:
        panel = pickle.load(f)
    feats = list(panel["feature_cols"])
    if track == "reversion":
        kept = set(json.loads((DATA_MODELS / "feature_pruning_report.json").read_text())
                   ["tracks"]["reversion_buy"]["kept_cols"])
        feats = [c for c in feats if c in kept]
    assert len(feats) == (85 if track == "momentum" else 70), f"{track}: unexpected feature count {len(feats)}"
    return feats


def _spy_close() -> pd.Series:
    bench = pickle.loads((ROOT / ".agents" / "cache" / "benchmarks.pkl").read_bytes())["series"]
    spy = bench["SPY"].copy()
    idx = pd.DatetimeIndex(pd.to_datetime(spy.index))
    spy.index = idx.tz_localize(None) if idx.tz is not None else idx
    return spy.sort_index()


def fit_track(track: str, tickers: list[str], spy_close: pd.Series) -> dict:
    kind = "logreg" if track == "momentum" else "nn"
    feats = frozen_feats(track)

    xs, ys = [], []
    for tk in tickers:
        payload = candidate_frame(tk, track, spy_close)
        x, y = payload["X"], payload["y"]
        tr = np.asarray(x["signal_date"] < TEST_START)
        xf = x.loc[tr].reset_index(drop=True)
        yf = y.loc[tr].reset_index(drop=True)
        xf["ticker"] = tk
        xs.append(xf); ys.append(yf)
    X = pd.concat(xs, ignore_index=True)
    Y = pd.concat(ys, ignore_index=True)
    order = np.lexsort((np.arange(len(X)), X["signal_date"].values))     # chronological pool
    X, Y = X.iloc[order].reset_index(drop=True), Y.iloc[order].reset_index(drop=True)

    missing_feats = [c for c in feats if c not in X.columns]     # e.g. market-relative cols absent
    if missing_feats:                                            # from fresh builds -> median-impute
        print(f"[{track}] {len(missing_feats)} frozen feats absent from fresh builds "
              f"(median-imputed as neutral): {missing_feats}")
    Xraw = X.reindex(columns=feats).to_numpy(dtype=np.float64)
    codes = (Y["y_barrier"].astype(int).to_numpy() + 1)                  # {-1,0,1} -> {0,1,2}
    assert len(np.unique(codes)) == 3, "train pool lost a barrier class"

    folds = purged_expanding_folds(len(codes))
    oof_p1 = np.full(len(codes), np.nan)
    t0 = time.time()
    for tr_pos, va_pos in folds:
        mm = make_model(kind)                                            # fresh per fold = honest OOF
        st = fit_prep(Xraw[tr_pos])
        mm.fit(apply_prep(Xraw[tr_pos], st), codes[tr_pos])
        oof_p1[va_pos] = mm.p_matrix(apply_prep(Xraw[va_pos], st))[:, 2]  # P(+1) slot
    covered = np.isfinite(oof_p1)
    q60_cut = float(np.quantile(oof_p1[covered], 0.60))
    print(f"[{track}/{kind}] pooled train={len(codes)} oof_covered={int(covered.sum())} "
          f"folds={len(folds)} q60_cut={q60_cut:.4f} ({time.time()-t0:.1f}s)")

    stats_full = fit_prep(Xraw)                                          # deployed full-train artifact
    deployed = make_model(kind).fit(apply_prep(Xraw, stats_full), codes)

    train_scores = pd.DataFrame({"ticker": X["ticker"], "date": X["signal_date"], "p_oof": oof_p1}) \
        .loc[covered].reset_index(drop=True)

    # TEST-era rows scored by the ONE deployed artifact (read material for freeze-time use only).
    te_frames = []
    for tk in tickers:
        payload = candidate_frame(tk, track, spy_close)
        x = payload["X"]
        m = np.asarray(x["signal_date"] >= TEST_START)
        if not m.any():
            continue
        xf = x.loc[m]
        Z = apply_prep(xf.reindex(columns=feats).to_numpy(dtype=np.float64), stats_full)
        p1 = deployed.p_matrix(Z)[:, 2]
        te_frames.append(pd.DataFrame({"ticker": tk, "date": xf["signal_date"].values, "p_plus1": p1}))
    test_scores = pd.concat(te_frames, ignore_index=True) if te_frames else pd.DataFrame()

    return {"track": track, "kind": kind, "feats": feats, "q60_cut": q60_cut,
            "absent_feats_median_imputed": missing_feats,
            "train_scores": train_scores, "test_scores": test_scores}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="*", default=["SPY", "AAPL", "TSLA", "NVDA"])
    args = ap.parse_args(argv)

    spy_close = _spy_close()
    build_all(args.tickers, spy_close)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for track in TRACK_SPECS:
        bundle = fit_track(track, args.tickers, spy_close)
        with open(CACHE_DIR / f"scored_{track}.pkl", "wb") as f:
            pickle.dump(bundle, f)
        print(f"[saved ] scored_{track}.pkl | train rows {len(bundle['train_scores'])}, "
              f"test rows {len(bundle['test_scores'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
