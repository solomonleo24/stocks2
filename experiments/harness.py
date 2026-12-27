"""Harness for the ML-edge hunt (see .agents/notes/ml_edge_iterations.md).

Protocol rules baked in here:
- ALL model selection happens via PURGED walk-forward CV inside TRAIN rows.
  Purging drops train samples whose trade span [signal .. t_exit] overlaps
  the validation fold (overlapping labels leak future outcomes backwards).
- TEST rows are loaded but scored ONLY when --test is passed explicitly;
  every such touch must be logged in the notes file.
- Validation rows (2024-2026) are NEVER read by any function here.
- Permutation nulls (--perm N) re-run a full CV pass on shuffled TRAIN
  labels to quantify how much of an observed metric could be noise.

Dataset caching: builds once, pickles under .agents/cache/ for speed.
"""
from __future__ import annotations

import argparse
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".agents" / "cache" / "ml_edge_ds.pkl"

VAL_START_S = "2024-01-01"   # never touched by anything below
TEST_FRACTION = 0.2


# ----------------------------------------------------------------------------- data
def load_dataset(force_rebuild: bool = False):
    """Build (or cached-load) the SPY candidate-trade dataset + notebook splits."""
    from src.signals.dataset import build_dataset

    ds = None
    if CACHE.exists() and not force_rebuild:
        with open(CACHE, "rb") as f:
            blob = pickle.load(f)
        if blob.get("ticker") == "SPY":
            ds = blob["ds"]
    if ds is None:
        t0 = time.time()
        ds = build_dataset(ticker="SPY", lookback_bars=50, horizon=30)
        print(f"[harness] built dataset in {time.time()-t0:.1f}s")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE, "wb") as f:
            pickle.dump({"ticker": "SPY", "ds": ds}, f)

    idx = ds.X.index
    val_start = pd.Timestamp(VAL_START_S)
    if idx.tz is not None:
        val_start = val_start.tz_localize(idx.tz)
    val_end = pd.Timestamp("2026-12-31")
    if idx.tz is not None:
        val_end = val_end.tz_localize(idx.tz)
    pos = np.arange(len(idx))
    is_val = np.asarray((idx >= val_start) & (idx <= val_end))
    pre = pos[~is_val]
    cut = int(round(len(pre) * (1 - TEST_FRACTION)))
    train_mask = np.zeros(len(idx), dtype=bool); train_mask[pre[:cut]] = True
    test_mask = np.zeros(len(idx), dtype=bool);  test_mask[pre[cut:]] = True
    return ds, train_mask, test_mask


# ----------------------------------------------------------------------------- purged CV folds
def walk_forward_splits(ds, mask: np.ndarray, n_folds: int = 5):
    """Chronological expanding-window splits over the masked rows.

    For each fold's validation block [v0..v1], training rows are all prior
    rows MINUS any whose trade span overlaps a validation row's outcome
    window (t_exit > first validation signal date -> label leak).
    Returns list of (train_positions_in_block, valid_positions_in_block).
    """
    rows = np.where(mask)[0]
    t_exit = ds.y["t_exit"].iloc[rows].to_numpy()          # aligned with rows
    idx_rows = ds.X.index[rows]
    k = min(n_folds, max(2, len(rows) // 12))               # ~12+ val rows per fold if possible
    edges = np.linspace(0, len(rows), k + 1).astype(int)
    folds = []
    for i in range(k):
        v_lo, v_hi = edges[i], edges[i + 1]
        v_start_ts = idx_rows[v_lo]
        tr_candidates = np.arange(0, v_lo)                  # strictly-past positions
        keep = t_exit[:v_lo] <= v_start_ts                  # purge overlapping trades
        tr_pos = tr_candidates[keep]
        va_pos = np.arange(v_lo, v_hi)
        if len(tr_pos) >= 15 and len(va_pos) >= 3:          # usable fold?
            folds.append((tr_pos, va_pos))
    return folds


# ----------------------------------------------------------------------------- models
def make_models(seed: int = 42):
    """Registry of supervised models (no deep learning allowed by the brief)."""
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge

    def _xgb_common():
        return dict(subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                    min_child_weight=2, random_state=seed, n_jobs=-1)

    return {
        "clf": {
            "logreg_l2": lambda: LogisticRegression(C=0.05, max_iter=2000),
            "logreg_strong": lambda: LogisticRegression(C=0.01, max_iter=2000),
            "rf_clf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                     max_features="sqrt", random_state=seed, n_jobs=-1),
            "hgb_clf": lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=150,
                                                              learning_rate=0.05, l2_regularization=1.0,
                                                              random_state=seed),
            "xgb_clf_shallow": lambda: xgb.XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                max_depth=2, learning_rate=0.03, n_estimators=250, **_xgb_common()),
        },
        "reg": {
            "ridge": lambda: Ridge(alpha=10.0),
            "huber_sk": lambda: HuberRegressor(alpha=0.05, epsilon=1.35, max_iter=500),
            "rf_reg": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                                    max_features="sqrt", random_state=seed, n_jobs=-1),
            "hgb_reg_l2": lambda: HistGradientBoostingRegressor(loss="squared_error", max_depth=2,
                                                                max_iter=150, learning_rate=0.05,
                                                                l2_regularization=5.0, random_state=seed),
            "xgb_reg_huber": lambda: __import__("xgboost").XGBRegressor(
                objective="reg:pseudohubererror", eval_metric="rmse",
                alpha=1.0, max_depth=2, learning_rate=0.03, n_estimators=250, **_xgb_common()),
        },
    }


def standardize(tr_x: np.ndarray, va_x: np.ndarray):
    mu, sd = tr_x.mean(axis=0), tr_x.std(axis=0)
    sd[sd == 0] = 1.0
    return (tr_x - mu) / sd, (va_x - mu) / sd


# ----------------------------------------------------------------------------- CV engine
@dataclass
class CVResult:
    name: str
    kind: str                       # 'clf' | 'reg'
    oof_pred: np.ndarray            # out-of-fold predictions (prob or value)
    valid_positions: np.ndarray     # positions in the masked block covered by OOF preds
    metrics: dict = field(default_factory=dict)




def run_cv(ds, mask: np.ndarray, model_name: str, kind: str, target_col: str,
           feature_cols: list[str], n_folds: int = 5, seed: int = 42,
           shuffle_labels: bool = False) -> CVResult:
    """Purged walk-forward CV of one model on TRAIN-block rows only."""
    models = make_models(seed)[kind]
    factory = models[model_name]
    X_all = ds.X[feature_cols].to_numpy(dtype=np.float64)
    y_all = ds.y[target_col].iloc[mask].to_numpy(dtype=float)
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        y_all = rng.permutation(y_all)                       # breaks X-y link; same marginals

    folds = walk_forward_splits(ds, mask, n_folds=n_folds)
    block_pos = np.where(mask)[0]
    oof = np.full(len(block_pos), np.nan)
    for tr_pos, va_pos in folds:
        mu_sd_fit = kind == "clf" and model_name.startswith("logreg") \
            or model_name in ("ridge", "huber_sk")
        if mu_sd_fit:
            xtr, xva = standardize(X_all[block_pos[tr_pos]], X_all[block_pos[va_pos]])
        else:
            xtr, xva = X_all[block_pos[tr_pos]], X_all[block_pos[va_pos]]
        m = factory()
        m.fit(xtr, y_all[tr_pos])
        pred = (m.predict_proba(xva)[:, 1] if kind == "clf" and hasattr(m, "predict_proba")
                else m.predict(xva))
        oof[va_pos] = pred
    covered_rows = block_pos[np.isfinite(oof)]
    res = CVResult(name=model_name, kind=kind, oof_pred=oof, valid_positions=np.where(np.isfinite(oof))[0])
    res.metrics = _compute_metrics(res, ds, mask)           # type: ignore[attr-defined]
    return res


def _compute_metrics(res: CVResult, ds, mask: np.ndarray) -> dict:
    ok = np.isfinite(res.oof_pred)
    block_pos = np.where(mask)[0]
    p = res.oof_pred[ok]
    abs_rows = block_pos[res.valid_positions]               # valid_positions already selects covered-only
    truth_meta = ds.y["y_meta"].iloc[abs_rows].astype(int).to_numpy()
    truth_ret = ds.y["y_ret"].iloc[abs_rows].to_numpy(dtype=float)

    out: dict = {"n": int(ok.sum())}
    if res.kind == "clf":
        from sklearn.metrics import log_loss, roc_auc_score
        uniq = np.unique(truth_meta)
        out["auc"] = float(roc_auc_score(truth_meta, p)) if uniq.size > 1 else np.nan
        base = max(truth_meta.mean(), 1 - truth_meta.mean())
        best_ev = -np.inf
        for thr in np.arange(0.20, 0.90, 0.05):
            sel = p >= thr
            if not sel.any():
                continue
            ev = float(truth_ret[sel].mean())
            best_ev = max(best_ev, ev)
        out["ev_best_threshold_rule"] = best_ev              # mean ret of taken trades at the CV-best threshold (IN-SAMPLE-ish: see notes)
        out["acc_at_base_rate_only"] = float(base)           # always-majority accuracy (bar to beat)
    else:
        yhat = truth_ret
        out["rmse"] = float(np.sqrt(((p - yhat) ** 2).mean()))
        out["mae"] = float(np.abs(p - yhat).mean())
        from scipy.stats import spearmanr
        out["ic"] = float(spearmanr(p, yhat).statistic) if np.unique(np.round(p, 12)).size > 1 else np.nan
    return out


def permutation_null(ds, mask, model_name, kind, target_col, feature_cols,
                     n_perms=30, seed=42, metric_key="auc") -> dict:
    """Shuffle TRAIN labels n times; compare the real CV score against this null."""
    scores = []
    for s in range(n_perms):
        r = run_cv(ds, mask, model_name, kind, target_col, feature_cols, seed=seed + 1000 * (s + 1),
                   shuffle_labels=True)
        v = r.metrics.get(metric_key, np.nan)
        if np.isfinite(v):
            scores.append(v)
    return {"metric": metric_key, "null_mean": float(np.mean(scores)) if scores else np.nan,
            "null_q95": float(np.percentile(scores, 95)) if scores else np.nan,
            "n_perms": len(scores)}


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=None, help="experiment function name to run from experiments.py")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    ds, train_mask, test_mask = load_dataset(force_rebuild=args.rebuild)
    print(f"[harness] rows={len(ds)} features={ds.X.shape[1]} "
          f"train={train_mask.sum()} test={test_mask.sum()} val(untouched)={(~(train_mask|test_mask)).sum()}")
    if args.exp:
        import inspect
        import experiments as ex
        fn = getattr(ex, args.exp)
        params = inspect.signature(fn).parameters
        # panel-track experiments declare (ds=None, train_mask=None, test_mask=None) and ignore them
        if all(p.default is None for p in params.values()):
            fn()
        else:
            fn(ds, train_mask, test_mask)


if __name__ == "__main__":
    main()