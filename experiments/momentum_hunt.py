"""Phase-9 iteration track — MOMENTUM-continuation ML indicator (H17+).

Mirror-image track to the dip hunt (experiments/gbdt_expansion.py and friends): rows are
selected by DISLOCATION SLIGHTLY ABOVE equilibrium (z_20 > +1.5 within 5 bars) confirmed by a
fresh continuation breakout bar (close above prior day's high), instead of deep dips reclaimed
from below. Labels, feature construction, splits and CV protocol are inherited UNCHANGED so
cross-track reads stay comparable (.agents/notes/ml_phase9_momentum.md pre-registration).

Isolation contract: this module imports shared helpers READ-ONLY (panel assembly plumbing,
purged folds, impute/winsorize recipe, GBDT OOF engine, metrics, feature contract CSV) and
writes ONLY to its own cache/scratch paths — nothing here mutates the frozen dip artifacts.

Stages (run separately so nothing selects after seeing TEST; same discipline as phase 8):
    python -m experiments.momentum_hunt --stage data      # momentum panel + coverage audit only
    python -m experiments.momentum_hunt --stage grid      # TRAIN-only grid search + perms
    python -m experiments.momentum_hunt --stage test      # SINGLE frozen TEST read (log it!)

Multiplicity note: the ledger CARRIES OVER from phases 1-8 (~100+ configs tried on the dip
track); strict bar stays ~p <= 0.002 for any edge claim. The momentum TEST slice is a NEW set
of signal dates (different rows than the dip TEST), but its single-read rule applies within
this track identically: one explicit ``--stage test`` run after winners are frozen in the grid
JSON, never used to choose. HOLDOUT (signal date >= 2026) is asserted out at frame level.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".agents" / "cache"
SCRATCH_DIR = ROOT / ".agents" / "scratch"
PANEL_CACHE_MOM = CACHE_DIR / "panel_phase9_mom.pkl"
REL_CACHE_MOM = CACHE_DIR / "rel_features_phase9_mom.pkl"
GRID_OUT = SCRATCH_DIR / "phase9_mom_grid_results.json"
TEST_OUT = SCRATCH_DIR / "phase9_mom_test_read.json"


# --------------------------------------------------------------------- panel assembly
def load_momentum_panel(force_rebuild: bool = False):
    """Build-or-load the MOMENTUM-row panel (same 27-ticker universe) + protocol splits.

    Per-ticker pipeline mirrors experiments.gbdt_expansion.load_extended_panel EXCEPT row
    selection comes from src.ml_momentum.build_momentum_dataset. PIT fundamentals, signal-close
    P/E legs and the TRAIN/TEST/HOLDOUT split are the identical shared plumbing; cached under a
    momentum-specific path so the frozen phase-8 cache is never touched.

    Returns:
        Tuple ``(enriched_frame, PanelSplit)`` — one row per momentum candidate trade with
        ticker/sector metadata, fund_* columns and signal_close on both frames' index.
    """
    from experiments.multi_panel import (_fetch_spy_close, _make_splits, attach_pit_fundamentals,
                                         attach_signal_close)
    from experiments.gbdt_expansion import _all_sectors
    from src.ml_momentum import build_momentum_dataset

    if PANEL_CACHE_MOM.exists() and not force_rebuild:
        with open(PANEL_CACHE_MOM, "rb") as f:
            blob = pickle.load(f)
        frame, splits, prices = blob["frame"], blob["splits"], blob["prices"]
    else:
        t0 = time.time()
        spy_close = _fetch_spy_close()
        frames, prices = [], {}
        for sector, tickers in _all_sectors().items():
            for tk in tickers:
                fr = _momentum_ticker_frame(tk, spy_close=spy_close, sector=sector)
                if fr is None:
                    continue
                frames.append(fr)
                from src.signals import fetch_daily
                prices[tk] = fetch_daily(tk, period="max")["Close"]
        frame = pd.concat(frames).sort_index()
        print(f"[panel9mom] built {len(frame)} rows across {frame['ticker'].nunique()} tickers "
              f"in {time.time()-t0:.1f}s | span {frame.index[0].date()} -> {frame.index[-1].date()}")
        splits = _make_splits(frame)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(PANEL_CACHE_MOM, "wb") as f:
            pickle.dump({"frame": frame, "splits": splits, "prices": prices}, f)

    enriched = attach_pit_fundamentals(frame.drop(columns=["signal_close"], errors="ignore"))
    enriched = attach_signal_close(prices, enriched)
    return enriched, splits


def _momentum_ticker_frame(ticker: str, spy_close: pd.Series, sector: str):
    """One ticker's momentum Dataset flattened to the panel-frame shape (build_ticker_dataset mirror)."""
    from src.ml_momentum import build_momentum_dataset

    try:
        ds = build_momentum_dataset(ticker=ticker, horizon=40, market_close=spy_close,
                                    lookback_bars=50)
    except ValueError as e:                 # no labelable momentum candidates -> skip loudly but safely
        print(f"[panel9mom] {ticker}: skipped ({e})")
        return None
    frame = ds.X.join(ds.y[["y_barrier", "y_ret", "y_meta", "t_exit"]], how="inner")
    frame["ticker"] = ticker
    frame["sector"] = sector
    return frame


def phase9_frames():
    """(train_frame, test_frame) over the momentum universe with phase-4 norm + rel cols.

    HOLDOUT guard asserted here exactly like phase 8: no row with signal date >= 2026 may
    reach either frame; boundary purging (trades spanning into TEST/HOLDOUT dropped at split
    time) comes from the shared _make_splits plumbing unchanged.
    """
    from experiments.gbdt_expansion import BENCH_EXTRA
    from experiments.phase4 import _compute_norm_cols
    from experiments.industry_rel import build_rel_features

    panel, splits = load_momentum_panel()
    merged_mask = np.asarray(splits.train) | np.asarray(splits.test)
    both = panel[merged_mask].copy()

    idx_naive = pd.DatetimeIndex(pd.to_datetime(both.index)).tz_localize(None)
    assert not (idx_naive >= pd.Timestamp("2026-01-01")).any(), "HOLDOUT leak into phase-9 momentum frames"

    series_cache: dict[str, pd.DataFrame] = {}
    both = _compute_norm_cols(both, series_cache=series_cache)
    # Momentum-specific cache path: never overwrites the frozen phase-5/8 rel-feature artifacts.
    both = build_rel_features(both, sector_bench_extra=BENCH_EXTRA, cache_path=REL_CACHE_MOM)

    tr_pos = np.asarray(splits.train)[merged_mask]
    te_pos = np.asarray(splits.test)[merged_mask]
    return both[tr_pos], both[te_pos]


# ------------------------------------------------------------------ CV / metrics engine
# All model machinery below is imported READ-ONLY from the phase-8 module — same purged
# expanding cross-ticker-date folds, fold-local impute+winsorize recipe, macro-OVR AUC and
# Spearman IC selection metrics, XGB configs and permutation procedure. Nothing is copied or
# modified; if the dip track's helpers change, this track inherits the change deliberately.
from experiments.gbdt_expansion import (  # noqa: E402  (read-only reuse; see module docstring)
    GRID,
    apply_train_stats,
    class_col,
    clf_metrics,
    contract_features,
    gbdt_oof,
    reg_metrics,
    train_stats,
    _era_ic,
)


def stage_data():
    """Build/cache the momentum panel and print a coverage audit. Selects NOTHING."""
    frame, splits = load_momentum_panel()
    tr, te = phase9_frames()
    feats, missing = contract_features(tr)

    def _audit(name: str, f: pd.DataFrame) -> dict:
        by_sector = {s: int((f["sector"] == s).sum()) for s in sorted(f["sector"].unique())}
        return {"rows": len(f), "tickers": int(f["ticker"].nunique()),
                "span": [str(f.index[0].date()), str(f.index[-1].date())],
                "by_sector": by_sector,
                "takeall_ev_pct": round(float(f["y_ret"].mean()) * 100, 2),
                "takeall_win_pct": round(float((f["y_meta"] == 1).mean()) * 100, 1)}

    out = {"panel_rows": len(frame), "contract_d": len(feats), "missing_contract_cols": missing,
           "train": _audit("train", tr), "test_held_aside": _audit("test", te)}
    print(json.dumps(out, indent=2))
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    (SCRATCH_DIR / "phase9_mom_data_audit.json").write_text(json.dumps(out, indent=2, default=str))
    assert not missing, f"contract columns missing from momentum frame: {missing}"
    return out


def stage_grid(n_perm_winner: int = 60):
    """TRAIN-only grid search over both GBDT heads + winner permutation p-value (reduced n)."""
    tr, te = phase9_frames()
    feats, missing = contract_features(tr)
    assert not missing, f"contract columns missing from momentum frame: {missing}"
    print(f"[grid9mom] TRAIN n={len(tr)} | d={len(feats)} | TEST held aside ({len(te)} rows) — NOT read here")

    results: dict[str, list[dict]] = {"clf": [], "reg": []}
    for head in ("clf", "reg"):
        print(f"\n=== GRID [{head}] ===")
        for params in GRID:
            t0 = time.time()
            oof, folds, covered = gbdt_oof(tr, feats, head, params)
            m = clf_metrics(tr, oof, covered) if head == "clf" else reg_metrics(tr, oof, covered)
            score_arr = oof[:, class_col(1)] if head == "clf" else oof[:, 0]
            row = {"params": params, **m, "eras": _era_ic(tr, score_arr, covered),
                   "seconds": round(time.time() - t0, 1)}
            results[head].append(row)
            key = "macro_ovr_auc" if head == "clf" else "ic"
            print(f"  {params} -> {key}={row[key]} q75EV={row.get('q75_ev_pct', '')} "
                  f"[{row['seconds']}s] | {row['eras']}")

    best_clf = max(results["clf"], key=lambda r: (r["macro_ovr_auc"] or 0))
    finite_ics = [r for r in results["reg"] if r["ic"] is not None and np.isfinite(r["ic"])]
    best_reg = max(finite_ics, key=lambda r: r["ic"]) if finite_ics else results["reg"][0]
    print("\nWINNERS:", json.dumps({"clf": best_clf["params"], "reg": best_reg["params"]}))

    # Reduced label-permutation p-values on the two winners (same disclosed n=60 deviation as phase 8).
    rng = np.random.default_rng(11)
    for head, best in (("clf", best_clf), ("reg", best_reg)):
        stat = best["macro_ovr_auc"] if head == "clf" else best["ic"]
        nulls = []
        shuffled_tr = tr.copy()
        y_col = "y_barrier" if head == "clf" else "y_ret"
        orig = tr[y_col].to_numpy().copy()
        for _ in range(n_perm_winner):
            shuffled_tr[y_col] = rng.permutation(orig)
            oof_s, _, cov_s = gbdt_oof(shuffled_tr, feats, head, best["params"])
            m = clf_metrics(shuffled_tr, oof_s, cov_s) if head == "clf" else reg_metrics(shuffled_tr, oof_s, cov_s)
            v = m.get("macro_ovr_auc") if head == "clf" else m.get("ic")
            if v is not None and np.isfinite(v):
                nulls.append(float(v))
        arr = np.asarray(nulls)
        p = float(((arr >= stat).sum() + 1) / (len(arr) + 1))
        best[f"perm_p_n{n_perm_winner}"] = round(p, 4)
        print(f"[grid9mom] winner [{head}] stat={stat:.4f} perm p=({n_perm_winner} draws) {p:.4f}")

    GRID_OUT.parent.mkdir(parents=True, exist_ok=True)
    GRID_OUT.write_text(json.dumps({"grid": results, "winner_clf": best_clf, "winner_reg": best_reg},
                                   indent=2, default=str))
    print(f"\n[grid9mom] saved -> {GRID_OUT.relative_to(ROOT)}")
    return results


def stage_test():
    """SINGLE frozen TEST read of the grid winners — log this touch in the notes file!"""
    from experiments.gbdt_expansion import _make_xgb

    tr, te = phase9_frames()
    feats, missing = contract_features(tr)
    assert not missing, f"contract columns missing: {missing}"
    assert GRID_OUT.exists(), "run --stage grid first; TEST selection is frozen to its winners"
    g = json.loads(GRID_OUT.read_text())
    p_clf, p_reg = g["winner_clf"]["params"], g["winner_reg"]["params"]

    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    # ---- full-train artifacts (phase-6/7/8 pattern: ONE deployed model on all TRAIN rows)
    med_tr, qw_tr = train_stats(tr, feats)
    Z_tr = apply_train_stats(tr[feats].to_numpy(dtype=np.float64), med_tr, qw_tr)
    y_bar_enc = tr["y_barrier"].astype(int).to_numpy() + 1
    m_clf = _make_xgb("clf", p_clf); m_clf.fit(Z_tr, y_bar_enc)
    m_reg = _make_xgb("reg", p_reg); m_reg.fit(Z_tr, tr["y_ret"].to_numpy(dtype=float))

    # ---- TRAIN-OOF scores for threshold derivation + isotonic calibration (never in-sample)
    oof_clf, _, cov_c = gbdt_oof(tr, feats, "clf", p_clf)
    oof_reg, _, cov_r = gbdt_oof(tr, feats, "reg", p_reg)

    Z_te = apply_train_stats(te[feats].to_numpy(dtype=np.float64), med_tr, qw_tr)
    y_ret_te = te["y_ret"].to_numpy(dtype=float)
    y_meta_te = (te["y_meta"] == 1).to_numpy()
    y_bar_te = te["y_barrier"].astype(int).to_numpy()

    out: dict = {"test_n": int(len(te)), "winner_clf_params": p_clf, "winner_reg_params": p_reg}
    out["takeall_ev_pct"] = round(float(y_ret_te.mean()) * 100, 2)
    out["takeall_win_pct"] = round(float(y_meta_te.mean()) * 100, 1)

    # ---- classifier TEST read: macro-OVR AUC across the three barrier classes
    proba_te = m_clf.predict_proba(Z_te)
    enc_list = [int(c) for c in m_clf.classes_]
    cols = {enc: i for i, enc in enumerate(enc_list)} if enc_list == [0, 1, 2] else None
    aucs = []
    for enc, c in enumerate((-1, 0, 1)):
        yc = (y_bar_te == c).astype(int)
        if len(np.unique(yc)) > 1 and cols is not None and enc in cols:
            aucs.append(float(roc_auc_score(yc, proba_te[:, cols[enc]])))
    out["clf_macro_ovr_auc_test"] = round(float(np.mean(aucs)), 4) if aucs else None
    p_tgt_tr_oof = oof_clf[cov_c][:, class_col(1)]
    q60_cut = float(np.quantile(p_tgt_tr_oof, 0.60))
    p_tgt_te = proba_te[:, cols[1]] if cols is not None else np.zeros(len(te))

    # ---- rule (a): locked q=0.6 raw-score gate; cut from THIS fit's TRAIN-OOF distribution
    sel_a = p_tgt_te >= q60_cut
    out["ruleA_q60_gate"] = {"cut_from_train_oof": round(q60_cut, 4), "n_fired": int(sel_a.sum()),
                             "ev_pct": round(float(y_ret_te[sel_a].mean()) * 100, 2) if sel_a.any() else None,
                             "win_pct": round(float(y_meta_te[sel_a].mean()) * 100, 1) if sel_a.any() else None}

    # ---- rule (b): isotonic-calibrated huber predicted-EV floor >= +0.5% (phase-7c recipe)
    calib = IsotonicRegression(out_of_bounds="clip", increasing=True)
    ev_oof = oof_reg[cov_r][:, 0]
    calib.fit(ev_oof, tr["y_ret"].to_numpy(dtype=float)[cov_r] * 100.0)
    ev_pred_te = m_reg.predict(Z_te)
    ev_cal_te = np.asarray(calib.predict(ev_pred_te), dtype=float)
    sel_b = ev_cal_te >= 0.5
    out["reg_ic_test"] = (round(float(spearmanr(ev_pred_te, y_ret_te).statistic), 4)
                          if len(np.unique(ev_pred_te)) > 1 else None)
    out["ruleB_ev_floor_0.5pct"] = {"n_fired": int(sel_b.sum()),
                                    "ev_pct": round(float(y_ret_te[sel_b].mean()) * 100, 2) if sel_b.any() else None,
                                    "win_pct": round(float(y_meta_te[sel_b].mean()) * 100, 1) if sel_b.any() else None}

    # ---- descriptive per-sector split on TEST (context only; zero selection content)
    out["test_by_sector_descriptive"] = {}
    for s in sorted(te["sector"].unique()):
        msk = (te["sector"] == s).to_numpy()
        fired = msk & (p_tgt_te >= q60_cut)
        out["test_by_sector_descriptive"][str(s)] = {
            "rows": int(msk.sum()), "fired_q60": int(fired.sum()),
            "fired_ev_pct": round(float(y_ret_te[fired].mean()) * 100, 2) if fired.any() else None,
            "takeall_ev_pct": round(float(y_ret_te[msk].mean()) * 100, 2) if msk.any() else None}

    print(json.dumps(out, indent=2))
    TEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEST_OUT.write_text(json.dumps(out, indent=2, default=str))
    print(f"[test9mom] logged -> {TEST_OUT.relative_to(ROOT)}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("data", "grid", "test"), required=True)
    ap.add_argument("--n-perm", type=int, default=60)
    args = ap.parse_args(argv)
    if args.stage == "data":
        stage_data()
    elif args.stage == "grid":
        stage_grid(n_perm_winner=args.n_perm)
    else:
        stage_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
