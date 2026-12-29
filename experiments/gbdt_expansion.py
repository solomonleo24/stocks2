"""Phase-8 iteration 24/25 — universe expansion + GradientBoosting swap-in (H16).

User-directed hypothesis H16 (see .agents/notes/ml_phase8_gbdt_expansion.md): every prior
phase was constrained by n (~1k correlated dip rows across 11 mega/large-cap names). Adding
more SEMIS/HARDWARE and TECH/SOFTWARE growth names should hand a more complex nonlinear model
enough observations across tickers AND regimes to find structure linear heads could not —
without overfitting, IF selection stays inside TRAIN and TEST is read exactly once after
the configuration is frozen.

Frozen design decisions BEFORE any outcome was seen (protocol from ml_phase5_dislocations.md):

* **Features** — start from the phase-7f winner's contract: `data/models/feature_contract_v1.csv`
  (iter22 bucket>=80%-mass ladder, d=100, incl. phase-5 rb_*/vix_* columns). Extended-universe
  rows get the same construction via shared helpers (`phase4._compute_norm_cols`,
  `industry_rel.build_rel_features` with extra SOXX/XLK sector legs) — no new feature families.
* **Models** — gradient boosting on BOTH heads, replacing logreg_strong / ridge-huber:
    - clf: XGBClassifier(objective="multi:softprob") over y_barrier {-1,0,+1} == multinomial
      CROSS-ENTROPY; iter-22 macro-OVR AUC selection metric kept verbatim.
    - reg: XGBRegressor(objective="reg:pseudohubererror", alpha=1.0) predicting y_ret == HUBER EV.
    (xgboost is this repo's GB implementation; sklearn GradientBoosting* rejected after timing
    it at extended n x ~200 imputed width — hours per CV pass.)
* **Grid search** — TRAIN-only purged cross-ticker walk-forward folds (fund_features.panel_folds):
    max_depth {2,3} x learning_rate {.03,.05,.10} x n_estimators {150,400} = 12 configs per head.
    Selection frozen up-front: clf -> macro-OVR AUC; reg -> Spearman IC. Winners get a reduced
    label-permutation p-value (n=60 default, disclosed deviation from the 200-draw norm).
* **EV thresholds (starting points from ml_phase5_dislocations.md)** — both evaluated ONCE on TEST
  against full-train artifacts, no tuning afterwards:
    (a) locked q=0.6 raw-score firing rule (phase-7e lock; cut re-derived from each fit's OWN
        TRAIN-OOF score distribution per locked spec #2), and
    (b) isotonic-calibrated predicted-EV floor >= +0.5% (phase-7c recipe) using the huber head's
        OOF->realized-return calibration.
* **Holdout**: signal dates >= 2026 excluded by the panel split before any code here runs; never read.

Stages (run separately so nothing selects after seeing TEST):
    python -m experiments.gbdt_expansion --stage data      # extended panel + coverage audit only
    python -m experiments.gbdt_expansion --stage grid      # TRAIN-only grid search + perms
    python -m experiments.gbdt_expansion --stage test      # SINGLE frozen TEST read (log it!)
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
PANEL_CACHE_EXT = CACHE_DIR / "panel_phase8.pkl"
REL_CACHE_EXT = CACHE_DIR / "rel_features_phase8.pkl"
CONTRACT_CSV = ROOT / "data" / "models" / "feature_contract_v1.csv"
GRID_OUT = ROOT / ".agents" / "scratch" / "phase8_grid_results.json"
TEST_OUT = ROOT / ".agents" / "scratch" / "phase8_test_read.json"

# --------------------------------------------------------------- extended universe (H16)
# New growth names ONLY — existing mega_cap_tech/semis groups are untouched so the phase-5..7
# artifacts stay reproducible. Sector legs: every new semis/hardware name is a SOXX constituent;
# every new tech/software name is an XLK constituent (proxy imperfection disclosed in notes).
NEW_SECTORS: dict[str, list[str]] = {
    "semis_hw_ext": ["AVGO", "MRVL", "LRCX", "AMAT", "KLAC", "ON", "NXPI", "MPWR"],
    "tech_sw_ext": ["CRM", "ORCL", "ADBE", "NOW", "INTU", "SNPS", "CDNS", "PANW"],
}
BENCH_EXTRA = {"semis_hw_ext": "SOXX", "tech_sw_ext": "XLK"}


def _all_sectors() -> dict[str, list[str]]:
    from experiments.multi_panel import SECTORS
    return {**SECTORS, **NEW_SECTORS}


# --------------------------------------------------------------------- panel assembly
def load_extended_panel(force_rebuild: bool = False):
    """Build-or-load the extended-universe panel (27 tickers) + protocol splits.

    Identical per-ticker pipeline to experiments.multi_panel.load_panel (same build_dataset,
    PIT fundamentals attachment, signal-close P/E legs), cached separately so the frozen phase-5
    cache is never touched. Returns (enriched_frame, PanelSplit).
    """
    from experiments.multi_panel import (_fetch_spy_close, _make_splits, attach_pit_fundamentals,
                                         attach_signal_close, build_ticker_dataset)

    if PANEL_CACHE_EXT.exists() and not force_rebuild:
        with open(PANEL_CACHE_EXT, "rb") as f:
            blob = pickle.load(f)
        frame, splits, prices = blob["frame"], blob["splits"], blob["prices"]
    else:
        t0 = time.time()
        spy_close = _fetch_spy_close()
        frames, prices = [], {}
        for sector, tickers in _all_sectors().items():
            for tk in tickers:
                fr = build_ticker_dataset(tk, spy_close=spy_close, sector=sector)
                if fr is None:
                    continue
                frames.append(fr)
                from src.signals import fetch_daily
                prices[tk] = fetch_daily(tk, period="max")["Close"]
        frame = pd.concat(frames).sort_index()
        print(f"[panel8] built {len(frame)} rows across {frame['ticker'].nunique()} tickers "
              f"in {time.time()-t0:.1f}s | span {frame.index[0].date()} -> {frame.index[-1].date()}")
        splits = _make_splits(frame)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(PANEL_CACHE_EXT, "wb") as f:
            pickle.dump({"frame": frame, "splits": splits, "prices": prices}, f)

    enriched = attach_pit_fundamentals(frame.drop(columns=["signal_close"], errors="ignore"))
    enriched = attach_signal_close(prices, enriched)
    return enriched, splits


def phase8_frames():
    """(train_frame, test_frame) over the extended universe with phase-4 norm + phase-5 rel cols.

    HOLDOUT guard asserted here: no row with signal date >= 2026 may reach either frame.
    """
    panel, splits = load_extended_panel()
    merged_mask = np.asarray(splits.train) | np.asarray(splits.test)
    both = panel[merged_mask].copy()

    idx_naive = pd.DatetimeIndex(pd.to_datetime(both.index)).tz_localize(None)
    assert not (idx_naive >= pd.Timestamp("2026-01-01")).any(), "HOLDOUT leak into phase-8 frames"

    from experiments.phase4 import _compute_norm_cols
    series_cache: dict[str, pd.DataFrame] = {}
    both = _compute_norm_cols(both, series_cache=series_cache)

    from experiments.industry_rel import build_rel_features
    both = build_rel_features(both, sector_bench_extra=BENCH_EXTRA, cache_path=REL_CACHE_EXT)

    tr_pos = np.asarray(splits.train)[merged_mask]
    te_pos = np.asarray(splits.test)[merged_mask]
    return both[tr_pos], both[te_pos]


def contract_features(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Phase-7f feature-contract columns present in this frame (+ honest missing list)."""
    cols = [str(c) for c in pd.read_csv(CONTRACT_CSV)["column"]]
    keep = [c for c in cols if c in frame.columns]
    missing = [c for c in cols if c not in frame.columns]
    return keep, missing


# ------------------------------------------------------------------ CV engine (TRAIN only)
def _is_fund_col(c: str) -> bool:
    return c.startswith("fund_") or c == "n__fund_fwd_ey"


_XGB_COMMON = dict(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                   min_child_weight=2, random_state=42, n_jobs=-1)


def _make_xgb(head: str, params: dict):
    import xgboost as xgb
    if head == "clf":
        # multinomial cross-entropy over y_barrier {-1, 0, +1}
        return xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **params, **_XGB_COMMON)
    # huber EV regression on net trade returns
    return xgb.XGBRegressor(objective="reg:pseudohubererror", eval_metric="rmse", alpha=1.0,
                            **params, **_XGB_COMMON)


def panel_train_folds(frame: pd.DataFrame):
    """Purged expanding cross-ticker-date folds over a TRAIN-only frame (hunt standard)."""
    from experiments.fund_features import panel_folds

    def _naive(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))
        return s.dt.tz_convert(None) if getattr(getattr(s, "dt", None), "tz", None) is not None else s

    idx = pd.DatetimeIndex(_naive(frame.index).to_numpy())
    t_exit = pd.Series(_naive(frame["t_exit"]).to_numpy(), index=frame.index)
    mask = np.ones(len(frame), dtype=bool)
    return panel_folds(mask, idx, t_exit)


def gbdt_oof(frame: pd.DataFrame, feats: list[str], head: str, params: dict, seed: int = 42):
    """Purged walk-forward OOF predictions of one GBDT config on TRAIN rows only.

    Preprocessing is the hunt-standard fold-local recipe: train-fitted median imputation +
    missingness-indicator block + fund-block winsorization (phase4._impute_winsorize); no
    standardization (trees are scale-free). Returns (oof, folds, covered_positions) where oof
    has shape (n,) for reg and (n, 3) aligned to classes [-1, 0, +1] for clf (NaN outside cover).
    """
    from experiments.phase4 import _impute_winsorize

    X_all = frame[feats].to_numpy(dtype=np.float64)
    # xgboost's sklearn wrapper requires non-negative int classes: encode {-1,0,+1}->{0,1,2};
    # decoding back to barrier class happens via m.classes_ below.
    target_clf = frame["y_barrier"].astype(int).to_numpy() + 1
    target_reg = frame["y_ret"].to_numpy(dtype=float)
    wcols = [j for j, c in enumerate(feats) if _is_fund_col(c)]
    folds = panel_train_folds(frame)

    n_cls = 3 if head == "clf" else 1
    oof = np.full((len(frame), n_cls), np.nan)
    class_order = (-1, 0, 1)
    for tr_pos, va_pos in folds:
        xtr, xva = _impute_winsorize(X_all[tr_pos].copy(), X_all[va_pos].copy(), wcols)
        m = _make_xgb(head, params)
        if head == "clf":
            m.fit(xtr, target_clf[tr_pos])
            proba = m.predict_proba(xva)
            cols = [int(c) for c in m.classes_]          # encoded 0/1/2 == barrier -1/0/+1
            block = np.full((len(va_pos), 3), np.nan)
            present = [j for j in range(3) if j in cols]
            pos_of_enc = {enc: i for i, enc in enumerate(cols)}
            for j in present:
                block[:, j] = proba[:, pos_of_enc[j]]
            oof[va_pos] = block
        else:
            m.fit(xtr, target_reg[tr_pos])
            oof[va_pos, 0] = m.predict(xva)
    covered = np.where(np.isfinite(oof).all(axis=1))[0]
    return oof, folds, covered


def clf_metrics(frame: pd.DataFrame, oof: np.ndarray, covered: np.ndarray) -> dict:
    """iter-22 recipe: macro-OVR AUC across {-1,0,+1} + q75-gated EV context (TRAIN only)."""
    from sklearn.metrics import roc_auc_score
    y = frame["y_barrier"].astype(int).to_numpy()[covered]
    p_tgt = oof[covered][:, class_col(1)]
    aucs = []
    for i, c in enumerate((-1, 0, 1)):
        yc = (y == c).astype(int)
        if len(np.unique(yc)) > 1 and np.isfinite(oof[covered][:, i]).all():
            aucs.append(float(roc_auc_score(yc, oof[covered][:, i])))
    base = float(max((y == 1).mean(), (y == 0).mean(), (y == -1).mean()))
    ev_q75 = float(frame["y_ret"].to_numpy(dtype=float)[covered][p_tgt >= np.quantile(p_tgt, 0.75)].mean())
    return {"macro_ovr_auc": round(float(np.mean(aucs)), 4), "n_covered": int(len(covered)),
            "q75_ev_pct": round(ev_q75 * 100, 2), "majority_base": round(base, 3)}


def class_col(c: int) -> int:
    return (-1, 0, 1).index(c)


def reg_metrics(frame: pd.DataFrame, oof: np.ndarray, covered: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    y = frame["y_ret"].to_numpy(dtype=float)[covered]
    p = oof[covered][:, 0]
    ic = float(spearmanr(p, y).statistic) if len(np.unique(np.round(p, 12))) > 1 else np.nan
    rmse_const = float(np.sqrt(((y - y.mean()) ** 2).mean()))
    return {"ic": round(ic, 4) if np.isfinite(ic) else None,
            "rmse": round(float(np.sqrt(((p - y) ** 2).mean())), 4),
            "rmse_constant": round(rmse_const, 4), "n_covered": int(len(covered))}


GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n)
        for d in (2, 3) for lr in (0.03, 0.05, 0.10) for n in (150, 400)]


def _era_ic(frame: pd.DataFrame, score: np.ndarray, covered: np.ndarray) -> str:
    """Descriptive chronological tercile split of the OOF-vs-realized-return IC (no fitting).

    ``score`` is FULL-LENGTH (one value per frame row); covered positions select the OOF rows.
    """
    from scipy.stats import spearmanr
    sc = np.asarray(score)[covered]
    dates = pd.DatetimeIndex(pd.to_datetime(frame.index))[covered]
    y = frame["y_ret"].to_numpy(dtype=float)[covered]
    order = np.argsort(dates.values.astype("datetime64[ns]"))
    parts = []
    for i, t in enumerate(np.array_split(order, 3)):
        ic = float(spearmanr(sc[t], y[t]).statistic) if len(t) > 10 and len(np.unique(sc[t])) > 1 else np.nan
        parts.append(f"era{i+1}({dates[t[0]].date()}->{dates[t[-1]].date()}) n={len(t)} ic={ic:+.3f}")
    return " | ".join(parts)


# --------------------------------------------------------------------------- stages
def stage_data():
    """Build/refresh the extended panel; report coverage WITHOUT reading any outcome."""
    tr, te = phase8_frames()
    feats, missing = contract_features(tr)
    print(f"[stage data] TRAIN rows={len(tr)} TEST rows={len(te)} | contract d={len(feats)} "
          f"(missing {len(missing)}: {missing})")
    cov = {c: round(float(pd.to_numeric(tr[c], errors="coerce").notna().mean()), 3)
           for c in ("fund_gross_margin", "rb_ind_rel_63", "vix_level_z", "ema_dist_200", "n_dollar_vol_z")}
    print("[stage data] key-column coverage on TRAIN:", json.dumps(cov))
    print("[stage data] rows per sector:", tr.groupby("sector").size().to_dict())
    # crosstab on positional arrays: the panel index carries duplicate dates across tickers
    yb = pd.crosstab(pd.Series(np.asarray(tr["sector"])),
                     pd.Series(np.asarray(tr["y_barrier"], dtype=int)))
    print("[stage data] label mix per sector:\n", yb)


def stage_grid(n_perm_winner: int = 60):
    """TRAIN-only grid search over both GBDT heads + winner permutation p-value (reduced n)."""
    tr, te = phase8_frames()
    feats, missing = contract_features(tr)
    assert not missing, f"contract columns missing from extended frame: {missing}"
    print(f"[grid] TRAIN n={len(tr)} | d={len(feats)} | TEST held aside ({len(te)} rows) — NOT read here")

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
    best_reg = max((r for r in results["reg"] if r["ic"] is not None and np.isfinite(r["ic"])),
                   key=lambda r: r["ic"])
    print("\nWINNERS:", json.dumps({"clf": best_clf["params"], "reg": best_reg["params"]}))

    # Reduced label-permutation p-values on the two winners (protocol norm is 200-500 draws;
    # cut to n_perm_winner here for compute — disclosed deviation, logged in notes).
    rng = np.random.default_rng(11)
    for head, best in (("clf", best_clf), ("reg", best_reg)):
        stat = best["macro_ovr_auc"] if head == "clf" else best["ic"]
        nulls = []
        shuffled_tr = tr.copy()
        y_col = "y_barrier" if head == "clf" else "y_ret"
        orig = tr[y_col].to_numpy().copy()
        for s in range(n_perm_winner):
            shuffled_tr[y_col] = rng.permutation(orig)
            oof_s, _, cov_s = gbdt_oof(shuffled_tr, feats, head, best["params"])
            m = clf_metrics(shuffled_tr, oof_s, cov_s) if head == "clf" else reg_metrics(shuffled_tr, oof_s, cov_s)
            v = m.get("macro_ovr_auc") if head == "clf" else m.get("ic")
            if v is not None and np.isfinite(v):
                nulls.append(float(v))
        arr = np.asarray(nulls)
        p = float(((arr >= stat).sum() + 1) / (len(arr) + 1))
        best[f"perm_p_n{n_perm_winner}"] = round(p, 4)
        print(f"[grid] winner [{head}] stat={stat:.4f} perm p=({n_perm_winner} draws) {p:.4f}")

    GRID_OUT.parent.mkdir(parents=True, exist_ok=True)
    GRID_OUT.write_text(json.dumps({"grid": results, "winner_clf": best_clf, "winner_reg": best_reg},
                                   indent=2, default=str))
    print(f"\n[grid] saved -> {GRID_OUT.relative_to(ROOT)}")
    return results


def train_stats(frame: pd.DataFrame, feats: list[str]) -> tuple[np.ndarray, dict[int, tuple[float, float]]]:
    """TRAIN-fitted imputation medians + fund-block winsorization quantiles (artifact stats)."""
    X_all = frame[feats].to_numpy(dtype=np.float64)
    med = np.nanmedian(X_all, axis=0)
    med[~np.isfinite(med)] = 0.0
    qw: dict[int, tuple[float, float]] = {}
    for j, c in enumerate(feats):
        if _is_fund_col(c):
            col = np.where(np.isfinite(X_all[:, j]), X_all[:, j], med[j])
            qs = np.percentile(col, [1, 99])
            qw[j] = (float(qs[0]), float(qs[min(1, len(qs) - 1)]))
    return med, qw


def apply_train_stats(X_raw: np.ndarray, med: np.ndarray, qw: dict[int, tuple[float, float]]) -> np.ndarray:
    """Impute+indicators+winsorize with TRAIN-fitted statistics only (no fold refit)."""
    miss = (~np.isfinite(X_raw)).astype(float)
    filled = np.where(np.isfinite(X_raw), X_raw, med)
    Z = np.hstack([filled, miss])
    for j, (lo, hi) in qw.items():
        Z[:, j] = np.clip(Z[:, j], lo, hi)
    return Z


def stage_test():
    """SINGLE frozen TEST read of the grid winners — log this touch in the notes file!"""
    tr, te = phase8_frames()
    feats, missing = contract_features(tr)
    assert not missing, f"contract columns missing: {missing}"
    assert GRID_OUT.exists(), "run --stage grid first; TEST selection is frozen to its winners"
    g = json.loads(GRID_OUT.read_text())
    p_clf, p_reg = g["winner_clf"]["params"], g["winner_reg"]["params"]

    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score

    # ---- full-train artifacts (phase-6/7 pattern: ONE deployed model on all TRAIN rows)
    med_tr, qw_tr = train_stats(tr, feats)
    Z_tr = apply_train_stats(tr[feats].to_numpy(dtype=np.float64), med_tr, qw_tr)
    # encode barrier classes to xgboost-safe {0,1,2}; decode via predict_proba column order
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
    # encoded classes are 0/1/2 (== barrier -1/0/+1); column j holds class j when all present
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
    from scipy.stats import spearmanr
    out["reg_ic_test"] = (round(float(spearmanr(ev_pred_te, y_ret_te).statistic), 4)
                          if len(np.unique(ev_pred_te)) > 1 else None)
    out["ruleB_ev_floor_0.5pct"] = {"n_fired": int(sel_b.sum()),
                                    "ev_pct": round(float(y_ret_te[sel_b].mean()) * 100, 2) if sel_b.any() else None,
                                    "win_pct": round(float(y_meta_te[sel_b].mean()) * 100, 1) if sel_b.any() else None}

    # ---- descriptive: new-vs-old universe split on TEST (context only; zero selection content)
    from experiments.multi_panel import SECTORS as OLD_SECTORS
    old_tk = {t for ts in OLD_SECTORS.values() for t in ts}
    is_old = te["ticker"].isin(old_tk).to_numpy()
    out["test_by_universe_descriptive"] = {}
    for name, msk in (("old_11", is_old), ("new_16", ~is_old)):
        fired = msk & (p_tgt_te >= q60_cut)
        out["test_by_universe_descriptive"][name] = {
            "rows": int(msk.sum()), "fired_q60": int(fired.sum()),
            "fired_ev_pct": round(float(y_ret_te[fired].mean()) * 100, 2) if fired.any() else None,
            "takeall_ev_pct": round(float(y_ret_te[msk].mean()) * 100, 2) if msk.any() else None}

    print(json.dumps(out, indent=2))
    TEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEST_OUT.write_text(json.dumps(out, indent=2, default=str))
    print(f"[test] logged -> {TEST_OUT.relative_to(ROOT)}")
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
