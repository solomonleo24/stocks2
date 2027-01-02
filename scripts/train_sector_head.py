"""Train / retrain sector-scoped direct-EV regression heads (y_ret targets).

Extracted verbatim-protocol from notebooks/sigma_cfg_mom1_rev2p5.ipynb (purged expanding folds,
median-impute + standardize prep, ev_gbdt_huber / ev_ridge factories) so any sector's universe can
produce deployable artifacts under src/signals/models/ WITHOUT notebook round-trips. This is the
training step of the `ticker-intake` skill (new ticker -> retrain sector model; new sector -> full
build + train).

What it does, per track (momentum / reversion):

1. Build the pooled candidate-trade dataset across the universe at the sigma threshold
   (src.signals.dataset.build_dataset, horizon 40, lookback 50 bars — same as the record),
   caching to data/models/setup_datasets/sector_builds/.
2. Split TRAIN (< TEST_START, exit-purged) vs TEST (>= TEST_START) exactly like q60 protocol.
3. Purged expanding-fold OOF pass for diagnostics: Spearman/Pearson IC on y_ret, sign accuracy,
   MAE-vs-baseline. NOTE: with a small universe (e.g. one added ticker) folds may be unavailable —
   then only the deployed full-TRAIN fit runs and the report says so loudly.
4. Fit ONE deployed artifact on ALL purged-TRAIN rows; save in the house payload format
   ({_factory_name, feature_cols, _med_, _mu_, _sd_, _backend_obj}) next to registry.json.
5. Update src/signals/models/registry.json under the sector's tracks entry.

Usage (mega-cap-tech refresh after adding a ticker)::

    python scripts/train_sector_head.py --sector mega_cap_tech \
        --universe AAPL MSFT GOOGL AMZN NVDA META NEWTK \
        --benchmark SPY --tracks momentum reversion

Usage (brand-new sector; benchmark = its ETF, e.g. XLF for financials)::

    python scripts/train_sector_head.py --sector financials \
        --universe JPM BAC WFC GS MS --benchmark XLF --theta-mom 1.0 --theta-rev 1.5

Thresholds default to the committed config of record (+1.0 / -1.5 sigma). Feature set follows
the same convention: momentum uses the pooled numeric build as-is (pruning contract is applied
by the caller if desired via --feature-json); both tracks accept --head ev_gbdt_huber|ev_ridge.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "src" / "signals" / "models"
ARTIFACT_DIR: Path = MODELS_DIR          # overridable via --artifact-dir (experiments)
NO_REGISTRY_UPDATE: bool = False         # experiments write experiment_registry.json instead
BUILD_CACHE = ROOT / "data" / "models" / "setup_datasets" / "sector_builds"
TRAIN_END = pd.Timestamp("2024-01-01")          # TEST_START of record; keep frozen unless told otherwise
HORIZON, LOOKBACK_BARS = 40, 50                 # dataset protocol of record
TRACK_SPEC_KEY = {"momentum": "mom_long", "reversion": "rev_buy"}


# --------------------------------------------------------------------- prep + model factories (notebook-frozen)
def fit_prep(X_raw: np.ndarray):
    """TRAIN-fitted median-impute + standardize stats (frames are pre-cleaned upstream)."""
    arr = np.asarray(X_raw, dtype=np.float64)
    med = np.nanmedian(arr, axis=0); med[~np.isfinite(med)] = 0.0
    filled = np.where(np.isfinite(arr), arr, med)
    mu, sd = filled.mean(axis=0), filled.std(axis=0); sd[sd == 0] = 1.0
    return med, mu, sd


def apply_prep(arr: np.ndarray, stats) -> np.ndarray:
    med, mu, sd = stats
    filled = np.where(np.isfinite(arr), np.asarray(arr, dtype=np.float64), med)
    return (filled - mu) / sd


def make_ev_model(kind: str, seed: int = 42):
    """Regression-head factory; all consume preprocessed float64 arrays and fit(Z, y_ret_floats)."""
    if kind == "ev_ridge":
        return Ridge(alpha=10.0, random_state=seed)
    if kind == "ev_gbdt_huber":
        return xgb.XGBRegressor(objective="reg:pseudohubererror", eval_metric="rmse", alpha=1.0,
                                max_depth=2, learning_rate=0.03, n_estimators=150,
                                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                min_child_weight=2, random_state=seed, n_jobs=-1)
    raise KeyError(f"unknown EV head {kind!r} (import-safe artifacts only; ev_mlp stays in-notebook)")


# --------------------------------------------------------------------- dataset assembly
def _naive(s):
    """Stored bars carry exchange tz; boundary math wants naive days."""
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(s)))
    return d.tz_localize(None) if getattr(d, "tz", None) is not None else d


def benchmark_close(etf: str) -> pd.Series:
    """Benchmark close series for market-relative features; prefers the local cache, falls back to yfinance."""
    cache_p = ROOT / ".agents" / "cache" / "benchmarks.pkl"
    if cache_p.exists():
        try:
            bench = pickle.loads(cache_p.read_bytes())["series"]
            if etf in bench:
                s = bench[etf].copy()
                idx = pd.DatetimeIndex(pd.to_datetime(s.index))
                s.index = idx.tz_localize(None) if idx.tz is not None else idx
                return s.sort_index()
        except Exception as e:                                   # cache shape changed — degrade loudly, not silently
            print(f"[warn ] benchmarks.pkl unreadable ({e}); falling back to fetch_daily")
    from src.signals import fetch_daily
    s = fetch_daily(etf, period="max")["Close"]
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    s.index = idx.tz_localize(None) if idx.tz is not None else idx
    return s.sort_index()


def build_sector_dataset(sector: str, track: str, theta: float, universe: list[str], bench_etf: str,
                         force_rebuild: bool = False) -> dict:
    """Pooled (X, y) payload across `universe` at sigma threshold; mirrors the notebook's builder."""
    BUILD_CACHE.mkdir(parents=True, exist_ok=True)
    cache_path = BUILD_CACHE / f"{sector}_{track}_s{theta:g}.pkl"
    if cache_path.exists() and not force_rebuild:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        print(f"[cache ] {sector}/{track} s{theta:g}: X={blob['payload']['X'].shape}")
        return blob

    from src.signals.dataset import build_dataset
    from src.signals.setups import DEFAULT_SETUPS
    base = DEFAULT_SETUPS[TRACK_SPEC_KEY[track]]
    spec = dataclasses.replace(base, threshold=theta, name=f"{base.name}_s{theta:g}")
    spy_close = benchmark_close(bench_etf)
    print(f"[bench ] {bench_etf} thru {spy_close.index[-1].date()}")

    xs, ys, skipped = [], [], {}
    t0 = time.time()
    for tk in universe:
        try:
            ds = build_dataset(ticker=tk, market_close=spy_close, setups=[spec],
                               horizon=HORIZON, lookback_bars=LOOKBACK_BARS)
        except ValueError as e:
            skipped[tk] = str(e); continue
        x = ds.X.reset_index(names="signal_date"); y_ = ds.y.reset_index(names="signal_date")
        assert (x["signal_date"].values == y_["signal_date"].values).all(), f"{tk}: X/y misaligned"
        x["ticker"] = tk; x["sector"] = sector
        y_["ticker"] = tk; y_["sector"] = sector
        xs.append(x); ys.append(y_)

    X = pd.concat(xs, ignore_index=True); y = pd.concat(ys, ignore_index=True)
    perm = np.lexsort((np.arange(len(X)), X["signal_date"].values))       # stable chronological order
    X, y = X.iloc[perm].reset_index(drop=True), y.iloc[perm].reset_index(drop=True)
    num_cols = X.select_dtypes(include="number").columns
    ok = np.isfinite(X[num_cols].to_numpy(dtype=float)).all(axis=0) & (X[num_cols].std(axis=0) > 0)
    keep = ["signal_date"] + list(num_cols[ok]) + ["ticker", "sector"]
    dropped = [c for c in X.columns if c not in keep]
    X = X[keep]
    feature_cols = [c for c in X.columns if c not in ("signal_date", "ticker", "sector")]
    assert len(X) == len(y) and np.isfinite(X[feature_cols].to_numpy(dtype=np.float64)).all()

    blob = {"payload": {"X": X, "y": y, "feature_cols": feature_cols,
                        "spec_fingerprint": dataclasses.asdict(spec)},
            "meta": {"sector": sector, "track": track, "theta": theta, "bench_etf": bench_etf,
                     "n_tickers": int(X["ticker"].nunique()), "tickers": sorted(X["ticker"].unique().tolist()),
                     "skipped_tickers": skipped, "dropped_pool_cols": dropped, "n_rows": int(len(X))}}
    with open(cache_path, "wb") as f:
        pickle.dump(blob, f)
    print(f"[build ] {sector}/{track}: {len(X)} rows / {len(feature_cols)} feats in {time.time()-t0:.1f}s | "
          f"skipped={list(skipped)} | pool-dropped={dropped}")
    return blob


# --------------------------------------------------------------------- protocol splits + folds (q60 verbatim)
def train_test_split_rows(p: dict):
    dates = _naive(p["X"]["signal_date"])
    t_exit = _naive(p["y"]["t_exit"]) if "t_exit" in p["y"] else None
    is_te = np.asarray(dates >= TRAIN_END)
    tr_ok = (~is_te) & (np.asarray(t_exit < TRAIN_END) | pd.isna(t_exit))   # purge exit-crossers
    return np.flatnonzero(tr_ok), np.flatnonzero(is_te)


def purged_expanding_folds(dates, n_splits: int = 5, purge: int = HORIZON):
    """Chronological expanding (train_idx, val_idx) pairs with a `purge`-bar gap."""
    pos_all = np.arange(len(dates)); n = len(dates)
    edges = np.unique((np.linspace(0.35, 1.0, n_splits + 1) * n).astype(int))
    folds, prev_end = [], 0
    for e in edges:
        tr = pos_all[:prev_end]; va = pos_all[prev_end:e]
        if prev_end > purge:
            tr = tr[tr < prev_end - purge]
        if len(tr) >= 200 and len(va) >= 40:                              # same minimums as protocol of record
            folds.append((np.asarray(tr), np.asarray(va)))
        prev_end = max(prev_end, e)
    return folds or None


# --------------------------------------------------------------------- train one track
def train_track(sector: str, track: str, theta: float, head: str, p: dict, feature_json: dict | None) -> dict:
    """OOF diagnostics + deployed full-TRAIN fit + artifact save; returns registry-ready row."""
    feats = list(p["feature_cols"])
    if feature_json:
        kept = feature_json.get("kept_cols")                             # top-level or first track entry of a pruning report
        if not kept and isinstance(feature_json.get("tracks"), dict):
            kept = next(iter(feature_json["tracks"].values()), {}).get("kept_cols")
        keep_feats = [c for c in (kept or []) if c in feats]
        if keep_feats:
            feats = keep_feats
            print(f"[prune] {len(keep_feats)} features kept per --feature-json contract")

    tr_ix, te_ix = train_test_split_rows(p)
    Xtr_raw = p["X"].iloc[tr_ix][feats].to_numpy(dtype=np.float64)
    Xte_raw = p["X"].iloc[te_ix][feats].to_numpy(dtype=np.float64)
    y_full = np.asarray(p["y"]["y_ret"].to_numpy(), dtype=np.float64)
    y_tr, y_te = y_full[tr_ix], y_full[te_ix]
    print(f"[split] train={len(tr_ix)} test={len(te_ix)} | take-all TEST EV "
          f"{float(y_te.mean())*100:+.2f}% win {(y_te > 0).mean()*100:.1f}%" if len(te_ix) else "[split] NO TEST rows")

    stats = fit_prep(Xtr_raw); Ztr = apply_prep(Xtr_raw, stats)
    diag: dict[str, Any] = {"oof_folds": 0}
    folds = purged_expanding_folds(_naive(p["X"]["signal_date"]).to_numpy()[tr_ix])
    if folds:
        oof = np.full(len(y_tr), np.nan)
        for a_pos, b_pos in folds:
            mm = make_ev_model(head)
            fs = fit_prep(Xtr_raw[a_pos])
            mm.fit(apply_prep(Xtr_raw[a_pos], fs), y_tr[a_pos])
            oof[b_pos] = mm.predict(apply_prep(Xtr_raw[b_pos], fs))
        cov = np.isfinite(oof)
        # SignificanceResult unpacks as (statistic, pvalue) — statistic FIRST or we log p-values as ICs
        ic_s, _ = spearmanr(oof[cov], y_tr[cov]); ic_p, _ = pearsonr(oof[cov], y_tr[cov])
        diag.update(oof_folds=len(folds), oof_ic_spearman=round(float(ic_s), 4),
                    oof_ic_pearson=round(float(ic_p), 4),
                    oof_sign_acc_pct=round(float(np.mean(np.sign(oof[cov]) == np.sign(y_tr[cov]))) * 100, 1))
        print("[oof  ]", {k: v for k, v in diag.items() if k.startswith("oof")})
    else:
        print("[WARN ] universe too small / non-chronological for purged OOF folds — "
              "deployed artifact fits ALL train rows; NO independent IC estimate available.")

    model = make_ev_model(head); model.fit(Ztr, y_tr)                     # ONE deployed full-train artifact
    art_name = f"{sector}_{track}_s{theta:g}_{head}.pkl"
    payload = {"_factory_name": head, "feature_cols": feats, "_med_": stats[0], "_mu_": stats[1],
               "_sd_": stats[2], "_backend_obj": model,
               "metadata_": {"sector": sector, "track": track, "theta_sigma": theta,
                             "bench_etf_note": "market-relative features built against the registry benchmark ETF",
                             "n_rows_train": int(len(tr_ix)), "trained_utc": pd.Timestamp.utcnow().isoformat(),
                             "trainer": "scripts/train_sector_head.py"}}
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_DIR / art_name, "wb") as f:
        pickle.dump(payload, f)
    te_stats = {}
    if len(te_ix):
        pred_te = np.asarray(model.predict(apply_prep(Xte_raw, stats)), dtype=np.float64)
        pos = pred_te > 0                                                 # rule of record
        te_stats = {"test_corr": round(float(np.corrcoef(pred_te, y_te)[0, 1]), 3) if pred_te.std() > 0 else None,
                    "n_pred_pos": int(pos.sum()),
                    "win_pct_pred_pos": round(float((y_te[pos] > 0).mean()) * 100, 1) if pos.any() else None,
                    "realized_ev_pct_pred_pos": round(float(y_te[pos].mean()) * 100, 2) if pos.any() else None}
        print("[test ]", te_stats)
    return {"head": head, "artifact": art_name, "n_features": len(feats),
            "spec_fingerprint": p["spec_fingerprint"], **diag, **te_stats}


def update_registry(sector: str, track: str, theta: float, bench_etf: str, universe: list[str],
                    row: dict, n_rows_train: int) -> None:
    """Merge this run's track entry into registry.json (idempotent per sector.track key).

    With NO_REGISTRY_UPDATE set (experiment mode), the committed registry.json is left
    untouched and <artifact-dir>/experiment_registry.json receives the merged rows instead.
    """
    reg_p = ((ARTIFACT_DIR / "experiment_registry.json") if NO_REGISTRY_UPDATE
             else (MODELS_DIR / "registry.json"))
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else {"sectors": {}}
    sec = reg["sectors"].setdefault(sector, {"benchmark_etf": bench_etf, "universe": universe})
    sec.update(benchmark_etf=bench_etf, universe=list(universe))
    tmeta = sec.setdefault("tracks", {}).setdefault(track, {})
    tmeta.clear()
    fp = row.get("spec_fingerprint") or {}
    tmeta.update({
        "train_end": str(TRAIN_END.date()),
        "spec": {"name": fp.get("name"), "threshold_sigma": theta,
                 "side": fp.get("side"), "z_col": fp.get("z_col", "z_20")},
        "feature_set": f"{row['n_features']}-col build",
        "head": row["head"], "artifact": row["artifact"], "fire_rule": "predicted net EV > 0",
        "oof_ic_spearman": row.get("oof_ic_spearman"),
        "trained_utc": pd.Timestamp.utcnow().isoformat(),
        "trainer": "scripts/train_sector_head.py"})
    reg_p.write_text(json.dumps(reg, indent=1) + "\n")
    print(f"[reg  ] registry.json updated: {sector}.{track}")


def main(argv=None) -> int:
    global TRAIN_END, ARTIFACT_DIR, NO_REGISTRY_UPDATE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sector", required=True, help="registry sector key, e.g. mega_cap_tech / financials")
    ap.add_argument("--universe", nargs="+", required=True, help="tickers in this sector's model universe")
    ap.add_argument("--benchmark", default="SPY", help="market-relative benchmark ETF (sector models use their sector ETF)")
    ap.add_argument("--tracks", nargs="+", choices=["momentum", "reversion"], default=["momentum", "reversion"])
    ap.add_argument("--theta-mom", type=float, default=1.0)
    ap.add_argument("--theta-rev", type=float, default=1.5)
    ap.add_argument("--head", default="ev_gbdt_huber", choices=["ev_gbdt_huber", "ev_ridge"])
    ap.add_argument("--feature-json", default=None, help="optional pruning report path (uses kept_cols)")
    ap.add_argument("--force-rebuild", action="store_true", help="ignore cached dataset builds")
    ap.add_argument("--train-end", default=None,
                    help=f"TRAIN/TEST boundary YYYY-MM-DD (default: frozen protocol date {TRAIN_END.date()}); "
                         "experiments may move it, production must not")
    ap.add_argument("--artifact-dir", default=str(MODELS_DIR),
                    help="where artifacts + train report are written (default: committed models dir)")
    ap.add_argument("--no-registry-update", action="store_true",
                    help="experiment mode: leave registry.json alone and write <artifact-dir>/"
                         "experiment_registry.json instead")
    args = ap.parse_args(argv)

    if args.train_end:
        TRAIN_END = pd.Timestamp(args.train_end)
    ARTIFACT_DIR = Path(args.artifact_dir).resolve()
    NO_REGISTRY_UPDATE = bool(args.no_registry_update)
    feature_json = json.loads(Path(args.feature_json).read_text()) if args.feature_json else None
    print(f"[cfg  ] TRAIN_END={TRAIN_END.date()} artifact_dir={ARTIFACT_DIR} no_registry={NO_REGISTRY_UPDATE}")
    summary: dict[str, Any] = {"sector": args.sector, "benchmark_etf": args.benchmark,
                               "train_end": str(TRAIN_END.date()), "tracks": {}}
    for track in args.tracks:
        theta = args.theta_mom if track == "momentum" else args.theta_rev
        blob = build_sector_dataset(args.sector, track, theta, [t.upper() for t in args.universe],
                                    args.benchmark, force_rebuild=args.force_rebuild)
        row = train_track(args.sector, track, theta, args.head, blob["payload"], feature_json)
        update_registry(args.sector, track, theta, args.benchmark,
                        [t.upper() for t in args.universe], row, blob["meta"]["n_rows"])
        summary["tracks"][track] = row

    out_p = ARTIFACT_DIR / f"train_report_{args.sector}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_p.write_text(json.dumps(summary, indent=1, default=str))
    try:
        loc = out_p.relative_to(ROOT)
    except ValueError:
        loc = out_p
    print(f"\n[saved] {loc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
