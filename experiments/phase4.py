"""Phase 4 — dimensionless/ticker-agnostic normalization + fundamentals combo.

User hypothesis track (H14): combining normalized fundamentals with price-derived
features improves over base models, AND normalizing features against current
OHLCV (dimensionless quantities instead of raw levels) makes rows across
tickers/eras poolable so one model learns high-level patterns rather than
burning capacity on per-ticker intercepts.

Protocol unchanged from iters 0-13: all selection happens inside purged
walk-forward folds on TRAIN rows only; TEST read at most once via explicit
final confirmation; HOLDOUT never touched; permutation p-values reported for
every config; multiplicity ledger carried forward (~39 prior configs).

Feature-set ladder (each delta attributable to ONE change):
  S0_raw_price : shipped price features as-is (base — what phases 1-3 had)
  S1_norm_price: S0 - {dollar_vol, amihud} + own-history PIT z-score versions
                 (pure normalization change, no new information added)
  S2_norm_ema  : S1 + ema_dist_{20,50,200} = (close-EMA_k)/EMA_k
                 (user-requested EMA additions, same construction as sma_dist_*)
  S3_full      : S2 + normalized PIT fundamental block (ratios/yields only;
                 raw-dollar EPS/revenue columns and raw P/E excluded by design)

Models pre-specified BEFORE any run (small-config budget vs the ledger bar):
  y_meta -> logreg_strong  [AUC]        (trees excluded per iter1/2 evidence)
  y_ret  -> ridge          [Spearman IC]
  y_ret  -> huber_sk       [IC]         (the lone glimmer from iter 1)
Linear heads get fold-train median imputation + missingness indicators; all
scaling/winsorizing fitted on each fold's OWN training rows only.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".agents" / "cache" / "phase4_norm.pkl"

EMA_WINDOWS = (20, 50, 200)     # mirror sma_dist_* windows exactly
Z_WINDOW_DAYS = 1260            # ~5y trailing own-history window for PIT z-scores
WINSOR_Q = (0.01, 0.99)         # fold-local winsorization quantiles for fund block

# Columns that are ids/labels/levers and never enter any feature set.
EXCLUDE_COLS = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close"}
# Phase-4 additions must NEVER leak into S0_raw_price (the 'as-shipped' baseline).
P4_ADDED_COLS = ({f"ema_dist_{k}" for k in EMA_WINDOWS} | {"n_dollar_vol_z", "n_amihud_z",
                 "dx_dollar_vol_cs", "dx_amihud_cs", "n__fund_fwd_ey"})
FUND_PREFIXES = ("fund_", "ff_", "prz__")

# Bucket-B offenders: shipped columns carrying ticker-SIZE units -> replaced in S1+.
SIZE_UNITS_COLS = ["dollar_vol", "amihud"]

NEW_PRICE_COLS = ([f"ema_dist_{k}" for k in EMA_WINDOWS]
                  + ["n_dollar_vol_z", "n_amihud_z"])
# Cross-sectional rank variants — DIAGNOSTIC ONLY, deliberately excluded from every
# model set so the pooled-panel claim is tested on time-series normalization alone.
CS_DIAG_COLS = ["dx_dollar_vol_cs", "dx_amihud_cs"]

FUND_NORM_COLS = [
    "fund_gross_margin", "fund_operating_margin", "fund_net_margin", "fund_fcf_margin",
    "fund_debt_to_equity", "fund_current_ratio", "fund_eps_growth_pit",
    "fund_earnings_yield",          # eps/close — already price-relative (Bucket A)
    "n__fund_fwd_ey",               # fwd_eps_proxy / signal_close (dimensionless version)
]


def _price_feature_cols(frame: pd.DataFrame) -> list[str]:
    """Shipped panel feature columns minus ids/labels/fundamentals."""
    return [c for c in frame.columns
            if c not in EXCLUDE_COLS and c not in P4_ADDED_COLS
            and not c.startswith(FUND_PREFIXES)]


def build_phase4_features(force_rebuild: bool = False) -> pd.DataFrame:
    """Return TRAIN+TEST panel rows enriched with Phase-4 normalized columns.

    Adds ema_dist_* (user request), own-history PIT z-scored liquidity/vol-of-
    dollar-volume columns, cross-sectional-rank diagnostics, and the
    dimensionless forward earnings-yield column. Cache is keyed to nothing but
    row count + column set; delete .agents/cache/phase4_norm.pkl to recompute.
    """
    from experiments.multi_panel import load_panel, SECTORS

    if CACHE.exists() and not force_rebuild:
        with open(CACHE, "rb") as f:
            blob = pickle.load(f)
        cached_frame = blob["frame"]
        if len(cached_frame) > 0:
            print("[phase4] using cached normalization features")
            return cached_frame

    panel, splits_full = load_panel()
    use = np.asarray(splits_full.train) | np.asarray(splits_full.test)
    frame = panel[use].copy()
    out = _compute_norm_cols(frame)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump({"frame": out}, f)
    print(f"[phase4] built normalization features for {len(out)} rows -> cached")
    return out


def _compute_norm_cols(frame: pd.DataFrame, series_cache: dict | None = None) -> pd.DataFrame:
    """Per-ticker dimensionless normalization columns, computed IN-PLACE on a given frame.

    Extracted verbatim from build_phase4_features (identical construction and caching-free
    pure computation) so phase-8's extended universe can reuse the exact same math without
    re-implementing it. ``frame`` must carry fund_*/signal_close columns already merged;
    returns a COPY with NEW_PRICE_COLS + CS_DIAG_COLS + n__fund_fwd_ey appended.
    """
    frame = frame.copy()
    if series_cache is None:
        series_cache = {}

    from src.signals import fetch_daily

    additions: dict[str, list[float]] = {c: [] for c in NEW_PRICE_COLS + CS_DIAG_COLS}

    # ---- per-ticker daily transforms (computed on full history, sampled at signal rows)
    def _daily(ticker: str) -> pd.DataFrame:
        if ticker not in series_cache:
            series_cache[ticker] = fetch_daily(ticker, period="max")
        return series_cache[ticker]


    for tk, ts in zip(frame["ticker"].tolist(), frame.index):
        df = _daily(tk)
        c = df["Close"]
        v = df["Volume"].replace(0.0, np.nan)
        row: dict[str, float] = {}

        # EMA distances — same construction as sma_dist_* : (close - ref)/ref.
        # Require >= 5*window bars of history so the recursive EMA is converged.
        pos = int(c.index.get_indexer([ts], method=None)[0]) if ts in c.index else -1
        if pos < 0:
            # tz-normalized fallback lookup
            naive = c.index.tz_localize(None) if c.index.tz is not None else c.index
            m = naive == ts.tz_localize(None) if getattr(ts, "tzinfo", None) else naive == ts
            pos = int(np.where(m.to_numpy())[0][0]) if m.any() else -1
        for k in EMA_WINDOWS:
            val = np.nan
            if pos >= 5 * k:
                ema = c.iloc[:pos + 1].ewm(span=k, adjust=False).mean().iloc[-1]
                if np.isfinite(ema) and ema > 0:
                    val = float((c.iloc[pos] - ema) / ema)
            row[f"ema_dist_{k}"] = val

        # Own-history PIT z-scores for dollar-volume level & Amihud illiquidity.
        dv20 = np.log(((c * v).rolling(20).mean()))                     # mirrors dollar_vol defn
        ret = c.pct_change()
        amihud20 = (ret.abs() / (c * v)).rolling(20).mean() * 252       # mirrors amihud defn
        for src_col, dst_col in (("dv", "n_dollar_vol_z"), ("amh", "n_amihud_z")):
            x = dv20 if src_col == "dv" else np.log(amihud20.clip(lower=1e-12))
            mu = x.shift(1).rolling(Z_WINDOW_DAYS, min_periods=252).mean()   # PAST-ONLY window
            sd = x.shift(1).rolling(Z_WINDOW_DAYS, min_periods=252).std()
            val = np.nan
            if pos >= 0 and np.isfinite(x.iloc[pos]) and np.isfinite(mu.iloc[pos]) and sd.iloc[pos] > 0:
                val = float((x.iloc[pos] - mu.iloc[pos]) / sd.iloc[pos])
            row[dst_col] = val
        for ckey in NEW_PRICE_COLS:
            additions[ckey].append(row.get(ckey, np.nan))

    # fill missing keys with NaN where a ticker/date lookup failed
    for c in NEW_PRICE_COLS:
        if len(additions[c]) < len(frame):
            additions[c].extend([np.nan] * (len(frame) - len(additions[c])))
        frame[c] = additions[c]

    # ---- forward earnings yield from the dollar-denominated proxy (dimensionless version)
    fwd = frame["fund_fwd_eps_proxy"].to_numpy(dtype=float) if "fund_fwd_eps_proxy" in frame else np.full(len(frame), np.nan)
    close = frame["signal_close"].to_numpy(dtype=float) if "signal_close" in frame else np.full(len(frame), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["n__fund_fwd_ey"] = np.where((fwd != 0) & np.isfinite(fwd) & np.isfinite(close) & (close > 0),
                                           fwd / close, np.nan)

    # ---- cross-sectional rank diagnostics (per signal date across tickers; NOT model inputs)
    for _, dst_col in (("dollar_vol", "dx_dollar_vol_cs"), ("amihud", "dx_amihud_cs")):
        frame[dst_col] = frame[_].groupby(level=0).rank(pct=True)  # duplicate dates span tickers -> cross-sectional rank

    # NOTE: no cache write here — the caller owns caching. (An earlier refactor draft left the
    # phase-4 cache dump inside this helper and briefly overwrote phase4_norm.pkl with extended-
    # universe rows; caught during bring-up, cache rebuilt via build_phase4_features(force_rebuild).)
    return frame


# ------------------------------------------------------------------ feature-set ladder
def feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """S0..S3 column ladders over the enriched panel (see module docstring)."""
    base = _price_feature_cols(frame)
    s1 = [c for c in base if c not in SIZE_UNITS_COLS] + ["n_dollar_vol_z", "n_amihud_z"]
    s2 = s1 + [f"ema_dist_{k}" for k in EMA_WINDOWS]
    s3 = s2 + FUND_NORM_COLS
    present = set(frame.columns)
    sets = {"S0_raw_price": base, "S1_norm_price": s1, "S2_norm_ema": s2, "S3_full": s3}
    return {name: [c for c in cols if c in present] for name, cols in sets.items()}


# ------------------------------------------------------------------ panel CV runner
def panel_folds_train_only(frame: pd.DataFrame):
    """Purged expanding folds over TRAIN-only rows (cross-ticker date purging via fund_features).

    TEST rows are NOT in this frame at all — phase-4 selection never sees them.
    """
    from experiments.fund_features import panel_folds

    def _naive(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))
        return s.dt.tz_convert(None) if getattr(getattr(s, "dt", None), "tz", None) is not None else s

    idx = pd.DatetimeIndex(_naive(frame.index).to_numpy())
    t_exit = pd.Series(_naive(frame["t_exit"]).to_numpy(), index=frame.index)
    mask = np.ones(len(frame), dtype=bool)
    return panel_folds(mask, idx, t_exit)


def _impute_winsorize(xtr: np.ndarray, xva: np.ndarray, winsor_cols_idx: list[int]):
    """Fold-train-fitted median imputation + missingness indicators + 1/99 winsorization.

    All statistics come from the fold's training block ONLY; validation columns
    reuse train medians / quantiles (no leakage direction possible).
    """
    med = np.nanmedian(xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    miss_tr = (~np.isfinite(xtr)).astype(float)
    miss_va = (~np.isfinite(xva)).astype(float)
    xtr_c = np.where(np.isfinite(xtr), xtr, med)
    xva_c = np.where(np.isfinite(xva), xva, med)
    for j in winsor_cols_idx:
        qs = np.nanpercentile(xtr_c[:, j], [WINSOR_Q[0] * 100, WINSOR_Q[1] * 100])
        qs = np.atleast_1d(qs)
        lo, hi = float(qs[0]), float(qs[min(1, len(qs) - 1)])
        xtr_c[:, j] = np.clip(xtr_c[:, j], lo, hi)
        xva_c[:, j] = np.clip(xva_c[:, j], lo, hi)
    return (np.hstack([xtr_c, miss_tr]), np.hstack([xva_c, miss_va]))


def panel_model_cv(frame: pd.DataFrame, feature_cols: list[str], model_name: str,
                   kind: str, target_col: str, folds: list[tuple[np.ndarray, np.ndarray]],
                   shuffle_labels: bool = False, seed: int = 42) -> dict:
    """One purged-CV run of a linear head on the pooled panel; returns metrics.

    Fund-block columns are winsorized fold-locally; every column gets a
    missingness indicator appended (fundamentals coverage is ~50% on TRAIN).
    """
    from experiments.harness import make_models, standardize

    factory = make_models(seed)[kind][model_name]
    X_all = frame[feature_cols].to_numpy(dtype=np.float64)
    y_all = frame[target_col].to_numpy(dtype=float)
    if target_col == "y_meta":
        y_bin = (frame["y_meta"] == 1).astype(int).to_numpy()
    else:
        y_bin = None
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        if kind == "clf":
            y_bin = rng.permutation(y_bin)
        else:
            y_all = rng.permutation(y_all)

    fund_idx = [j for j, c in enumerate(feature_cols) if c in FUND_NORM_COLS or c.startswith("fund_")]
    oof_pred = np.full(len(frame), np.nan)
    for tr_pos, va_pos in folds:
        xtr_raw, xva_raw = X_all[tr_pos], X_all[va_pos]
        # winsorize only where the column exists in BOTH blocks meaningfully; train-fitted stats
        mu_sd_fit = model_name.startswith("logreg") or model_name in ("ridge", "huber_sk")
        xtr_w, xva_w = _impute_winsorize(xtr_raw.copy(), xva_raw.copy(), fund_idx)
        if mu_sd_fit:
            xtr_s, xva_s = standardize(xtr_w, xva_w)
        else:
            xtr_s, xva_s = xtr_w, xva_w
        m = factory()
        ytr = (y_bin if kind == "clf" else y_all)[tr_pos]
        m.fit(xtr_s, ytr)
        pred = (m.predict_proba(xva_s)[:, 1] if kind == "clf" and hasattr(m, "predict_proba")
                else m.predict(xva_s))
        oof_pred[va_pos] = pred

    covered = np.isfinite(oof_pred)
    out: dict = {"model": model_name, "kind": kind, "n_features": len(feature_cols),
                 "n_covered": int(covered.sum())}
    if kind == "clf":
        from sklearn.metrics import roc_auc_score
        truth = y_bin[covered].astype(int)
        out["auc"] = float(roc_auc_score(truth, oof_pred[covered])) if len(np.unique(truth)) > 1 else np.nan
        out["metric_key"], out["higher_is_better"] = "auc", True
    else:
        from scipy.stats import spearmanr
        p = oof_pred[covered]; t = y_all[covered]
        out["ic"] = float(spearmanr(p, t).statistic) if len(np.unique(np.round(p, 12))) > 1 else np.nan
        out["metric_key"], out["higher_is_better"] = "ic", True
    return {"metrics": out, "oof_pred": oof_pred, "covered": covered}


def permutation_p(frame: pd.DataFrame, feature_cols, model_name, kind, target_col, folds,
                  n_perms=200, seed=7) -> tuple[float, dict]:
    """One-sided label-permutation p-value for the config's primary metric."""
    real = panel_model_cv(frame, feature_cols, model_name, kind, target_col, folds)
    key = real["metrics"]["metric_key"]
    higher = real["metrics"].get("higher_is_better", True)
    stat = real["metrics"][key]
    nulls = []
    for s in range(n_perms):
        r = panel_model_cv(frame, feature_cols, model_name, kind, target_col, folds,
                           shuffle_labels=True, seed=seed + 1000 * (s + 1))
        v = r["metrics"].get(key, np.nan)
        if np.isfinite(v):
            nulls.append(v)
    arr = np.asarray(nulls)
    p = float((arr >= stat).mean()) if higher else float((arr <= stat).mean())
    return p, {"real": stat, "null_mean": float(arr.mean()) if len(arr) else np.nan,
               "null_q95": float(np.percentile(arr, 95)) if len(arr) else np.nan,
               "n_perms": len(arr)}


def era_stability(frame: pd.DataFrame, result: dict) -> str:
    """Descriptive tercile split of covered TRAIN rows by signal date (no fitting)."""
    cov = np.where(result["covered"])[0]
    dates = frame.index[cov]
    pred = result["oof_pred"][cov]
    y = frame["y_ret"].to_numpy(dtype=float)[cov]
    order = np.argsort(dates.values)
    thirds = np.array_split(order, 3)
    from scipy.stats import spearmanr
    parts = []
    for i, t in enumerate(thirds):
        d0, d1 = dates[t[0]].date(), dates[t[-1]].date()
        ic = spearmanr(pred[t], y[t]).statistic if len(t) > 10 and len(np.unique(pred[t])) > 1 else np.nan
        parts.append(f"era{i+1}({d0}->{d1}) n={len(t)} ic={ic:+.3f}")
    return " | ".join(parts)
