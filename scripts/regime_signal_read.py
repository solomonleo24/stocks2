"""Regime-routed SPY signal backtest — dip vs momentum ML scorers vs buy-and-hold,
bucketed by the close-based four-regime classifier over the TEST window only.

Answers "in which regime does each predictor's daily exposure earn its Sharpe?" with
buy-and-hold SPY as the day-matched baseline in every bucket. The first question this
read answers is specifically: **what regime does momentum work best in?**

Protocol (locked before running; see .agents/plans/regime_signal_backtest_plan.md):
  * evaluation set     : SPY signal dates 2024-01-01 .. 2025-12-31 ONLY (purged TEST);
                         any 2026 row is dropped at frame level from every input — panels,
                         candidate rows (including t_exit spans crossing into 2026), replay
                         legs and regime reads alike;
  * mean-reversion leg : operationalized scoring path reused verbatim —
                         .agents/cache/spy_feature_frame.pkl carries every dip-candidate day
                         scored through barrier_logreg_v1 by scripts/build_ticker_features.py;
                         ENTER = stored raw score >= q60 of the TRAIN-OOF universe sidecar cut
                         (the locked rule from scripts/backtest_ml_verdict.py). No rescoring;
  * momentum leg       : frozen data/models/momentum_clf_v1.pkl produced by
                         scripts/freeze_momentum_scorer.py — scored verbatim, never refit here.
                         Candidate rows built via src.ml_momentum.build_momentum_dataset on a
                         freshly fetched-and-cached SPY OHLCV frame, enriched through the exact
                         phase-9 chain (PIT fundamentals -> phase4 norm cols -> rel features) so
                         the artifact sees its trained contract columns; ENTER = P(y_barrier=+1)
                         >= q60 recomputed once via purged-CV OOF over panel TRAIN rows with the
                         FROZEN heads (cut logged to provenance for auditability);
  * prices             : daily closes come from the offline benchmark cache (.agents/cache/
                         benchmarks.pkl) for regime walk / replay sizing / buy-and-hold legs;
                         candidate FEATURE construction uses real yfinance OHLCV cached under
                         .agents/cache/spy_ohlcv_momentum_regime.pkl because the close-only
                         benchmark leg cannot produce volume-dependent contract features or true
                         prior-day highs (documented deviation in provenance output);
  * replay             : fractional-share direct-return replay identical in semantics to
                         scripts/backtest_ml_verdict.replay_equity (entry at signal-day close,
                         inverse-vol sizing RV_WINDOW=63/TARGET_VOL=0.20, hold through end,
                         ENTERs stack while cash remain). Legs are flat outside BUY spans;
  * regime bucketing   : daily-exposure level — each trading day carries that bar's own
                         point-in-time classifier read (src/sandbox/regime default config);
                         per-regime stats groupby those labels. All FOUR regimes always reported
                         (BEAR / PULLBACK / DRIFT_UP / SIDEWAYS); sparse buckets flagged by
                         n_days (<20) rather than suppressed;
  * single read        : runs ONCE after freeze stage logged. Zero edge claims attach (hunt
                         protocol); follow-up tuning opens new ledger entries.

Outputs: data/sandbox_reports/regime_signal_read_<stamp>/{summary.csv, summary.md, equity_curves.png}

Usage: python scripts/regime_signal_read.py [--model-dir data/models] [--no-plot]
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

TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2025-12-31")          # 2026 excluded entirely at frame level
RV_WINDOW = 63                                  # inverse-vol sizing constants — locked conventions
TARGET_VOL = 0.20
CASH0 = 100_000.0
ENTER_QUANTILE = 0.60                           # same locked q rule both tracks apply to their own OOF cuts

SPY_FEATURE_CACHE = ROOT / ".agents" / "cache" / "spy_feature_frame.pkl"
SPY_OHLCV_MOM_CACHE = ROOT / ".agents" / "cache" / "spy_ohlcv_momentum_regime.pkl"
MOM_SECTOR_LABEL = "index_unmapped"             # no sector benchmark exists for an index product;
                                                # rb_ind_* stay NaN -> train-median imputation covers


# ------------------------------------------------------------------ data plumbing
def _naive(s: pd.Series) -> pd.Series:
    """Normalize a tz-aware daily series index to naive datetimes and sort."""
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = s.copy()
    out.index = idx
    return out.sort_index()


def _naive_index(index) -> pd.DatetimeIndex:
    """Naive-normalize any DatetimeIndex-like input."""
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    return idx.tz_localize(None) if idx.tz is not None else idx


def load_spy_closes() -> tuple[pd.Series, pd.DataFrame]:
    """Cached SPY closes + close-mirrored bar frame over FULL history, 2026 rows dropped.

    Used ONLY for regime walk / replay pricing / buy-and-hold baseline where Close alone
    suffices (features needing true volume/highs take the OHLCV path below instead).
    """
    from experiments.multi_panel import CACHE_DIR, PANEL_CACHE

    blob = pickle.loads(PANEL_CACHE.read_bytes())
    prices_blob = dict(blob["prices"])
    bench_path = CACHE_DIR / "benchmarks.pkl"
    if bench_path.exists():
        prices_blob.update(pickle.loads(bench_path.read_bytes()).get("series", {}))
    closes = _naive(prices_blob["SPY"])
    closes = closes[closes.index <= TEST_END]                    # strict frame-level exclusion
    bars_close_mirror = pd.DataFrame({"Open": closes, "High": closes, "Low": closes,
                                      "Close": closes}, index=closes.index)
    return closes, bars_close_mirror


def load_or_fetch_spy_ohlcv(force_refresh: bool = False) -> pd.DataFrame:
    """Real yfinance SPY daily OHLCV, cached after first fetch under .agents/cache/.

    The benchmark leg is close-only; contract features need genuine Volume and prior-day
    High/Low values that only a full OHLCV pull can supply. Cached so repeat runs of this
    single-read script stay deterministic until intentionally refreshed.
    """
    if SPY_OHLCV_MOM_CACHE.exists() and not force_refresh:
        with open(SPY_OHLCV_MOM_CACHE, "rb") as f:
            df = pickle.load(f)
        print(f"[read] momentum OHLCV loaded from cache ({len(df)} bars)")
    else:
        from src.signals import fetch_daily
        t0 = time.time()
        df = fetch_daily("SPY", period="max")
        SPY_OHLCV_MOM_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(SPY_OHLCV_MOM_CACHE, "wb") as f:
            pickle.dump(df, f)
        print(f"[read] fetched+cached SPY OHLCV in {time.time()-t0:.1f}s ({len(df)} bars)")
    idx = _naive_index(df.index)
    df = df.copy(); df.index = idx
    return df.sort_index()[lambda d: d.index <= TEST_END]       # frame-level 2026 exclusion


# ------------------------------------------------------------------ dip candidates (operationalized cache)
def dip_candidate_scores() -> tuple[pd.Series, dict]:
    """Raw scores for windowed dip candidates straight from the operationalized scored cache.

    Reads .agents/cache/spy_feature_frame.pkl — every dip-candidate day already pushed
    through barrier_logreg_v1 by scripts/build_ticker_features.py via the identical
    enrichment chain that built training panels. Purges rows whose outcome span reaches
    into 2026 BEFORE anything looks at them; restricts to [TEST_START, TEST_END].
    """
    if not SPY_FEATURE_CACHE.exists():
        raise FileNotFoundError(
            f"{SPY_FEATURE_CACHE} missing — run `python scripts/build_ticker_features.py --ticker SPY` first"
        )
    blob = pd.read_pickle(SPY_FEATURE_CACHE)
    frame: pd.DataFrame = blob["frame"]
    recorded_model = str(blob.get("model", "?"))
    assert recorded_model == "barrier_logreg_v1.pkl", (
        f"dip feature cache was scored by {recorded_model!r}, expected barrier_logreg_v1.pkl — rebuild it"
    )
    idx = _naive_index(frame.index)
    frame = frame.set_axis(idx).sort_index()

    t_exit = pd.to_datetime(frame["t_exit"], errors="coerce")
    t_exit = pd.DatetimeIndex(t_exit.dt.tz_localize(None)) if getattr(t_exit.dt, "tz", None) is not None else t_exit
    crosses_2026 = t_exit > TEST_END                             # purge spans reaching holdout era
    in_window = (frame.index >= TEST_START) & (frame.index <= TEST_END) & (~crosses_2026)
    sub = frame[in_window]
    scores = _naive(sub["score_raw"].astype(float))
    stats = {"window_rows": int(len(sub)), "purged_crossing_into_2026": int(crosses_2026.sum()),
             "source_cache": str(SPY_FEATURE_CACHE.relative_to(ROOT)), "recorded_model": recorded_model}
    return scores[scores.notna()], stats


def score_dip(model_dir: Path, scores: pd.Series):
    """Locked q60 ENTER gate over cached SPY dip raw scores.

    Cut from the artifact's TRAIN-OOF sidecar universe distribution — identical source and
    value scripts/backtest_ml_verdict.py derives it. Pure gating here; no rescoring/refit.

    Returns: ``({Timestamp: weight=1}, stats)``.
    """
    oof = np.load(model_dir / "oof_sidecar.npz", allow_pickle=False)
    finite = np.isfinite(oof["score"])
    cut = float(np.quantile(oof["score"][finite], ENTER_QUANTILE))
    if len(scores) == 0:
        return {}, {"n_candidates": 0, "cut": round(cut, 6), "n_enter": 0}
    buys = {ts: 1 for ts, s in scores.items() if np.isfinite(float(s)) and float(s) >= cut}
    return buys, {"n_candidates": int(len(scores)), "cut": round(cut, 6), "n_enter": len(buys)}


# ------------------------------------------------------------------ momentum candidates + scorer
def enrich_momentum_frame(X: pd.DataFrame, spy_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Run candidate rows through the exact phase-9 enrichment chain before scoring.

    Mirrors experiments.momentum_hunt.phase9_frames on a single ticker frame so the frozen
    artifact sees precisely its trained contract columns: PIT fundamentals (NaN-safe — an ETF
    has no filings), phase-4 normalized cols computed from OUR cached OHLCV via series_cache,
    relative-benchmark features on a track-local cache path. rb_ind_* stay NaN by construction
    (MOM_SECTOR_LABEL maps to nothing); train-median imputation covers them at scoring time.
    """
    from experiments.industry_rel import build_rel_features
    from experiments.multi_panel import attach_pit_fundamentals, attach_signal_close
    from experiments.phase4 import _compute_norm_cols

    enriched = attach_pit_fundamentals(X.drop(columns=["signal_close"], errors="ignore"))
    # decision-time-close multiples leg (fund_pe_trailing / fund_earnings_yield / fund_fwd_pe_proxy):
    # all-NaN for an ETF with no filings — kept so the artifact contract is column-complete.
    enriched = attach_signal_close({"SPY": spy_ohlcv["Close"]}, enriched)
    enriched = _compute_norm_cols(enriched, series_cache={"SPY": spy_ohlcv})   # never re-fetches SPY
    rel_cache = ROOT / ".agents" / "cache" / f"rel_features_{MOM_SECTOR_LABEL}.pkl"
    return build_rel_features(enriched, force_rebuild=True, sector_bench_extra={},
                              cache_path=rel_cache)


def score_momentum(model_dir: Path, X_raw: pd.DataFrame, spy_ohlcv: pd.DataFrame):
    """Enrich then apply the frozen momentum clf head; ENTER = P(y_barrier=+1) >= q60(OOF).

    The OOF cut mirrors phase-9 stage_test rule (a): purged-CV folds over panel TRAIN rows
    ONLY with the FROZEN hyperparameters (selection never reruns; TEST untouched). Cut logged
    to provenance so this read stays auditable without refitting anything here.

    Returns: ``({Timestamp: weight}, stats)``.
    """
    from experiments.gbdt_expansion import apply_train_stats, contract_features, gbdt_oof
    from experiments.momentum_hunt import phase9_frames

    payload_path = model_dir / "momentum_clf_v1.pkl"
    manifest_path = model_dir / "momentum_clf_v1_manifest.json"
    if not payload_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"{payload_path} missing — run scripts/freeze_momentum_scorer.py first "
            "(single-read discipline: score what was frozen, never refit in the read)."
        )
    with open(payload_path, "rb") as f:
        art = pickle.load(f)
    man = json.loads(manifest_path.read_text())
    feats: list[str] = art["feature_cols"]

    # ---- OOF cut from purged folds over the SAME TRAIN rows the artifact fit on ----
    tr, _ = phase9_frames()                       # TEST slice deliberately unused below
    assert not (_naive_index(tr.index) >= TEST_START).any(), "OOF-cut computation crossed into TEST era"
    oof_clf, _, cov = gbdt_oof(tr, feats, "clf", man["winner_clf_params"])
    p_tgt_oof = oof_clf[cov][:, 1]                # encoded column 1 == P(y_barrier=+1)
    cut = float(np.quantile(p_tgt_oof, ENTER_QUANTILE))
    stats_base = {"cut": round(cut, 6), "artifact_sha256": str(man.get("sha256", "?"))[:12]}
    if len(X_raw) == 0:
        return {}, {**stats_base, "n_candidates": 0, "n_enter": 0}

    X_enriched = enrich_momentum_frame(X_raw, spy_ohlcv)
    absent = [c for c in feats if c not in X_enriched.columns]
    stats_base.update({"n_candidates": int(len(X_raw)),
                       "contract_cols_present": len(feats) - len(absent)})
    assert not absent, f"momentum artifact expects columns absent from enriched SPY frame: {absent}"

    Z = apply_train_stats(X_enriched[feats].to_numpy(dtype=np.float64),
                          art["impute_medians"], art["winsorize_quantiles"])
    clf_model = art["clf_head"]["model"]
    proba = clf_model.predict_proba(Z)            # columns follow model.classes_ order
    pos_p_up = [int(c) for c in clf_model.classes_].index(1)   # label 1 == y_barrier +1
    buys = {ts: 1 for ts, pr in zip(_naive_index(X_enriched.index), proba[:, pos_p_up])
            if np.isfinite(pr) and pr >= cut}
    return buys, {**stats_base, "n_enter": len(buys)}


def momentum_candidate_frame(spy_ohlcv: pd.DataFrame):
    """Momentum-track SPY candidates via the frozen selection recipe, window-purged.

    Uses panel-build parity parameters (horizon=40, lookback_bars=50). Rows whose outcome
    span crosses into 2026 are purged alongside out-of-window dates at frame level.
    Returns ``(X_window, stats)`` or an empty frame with zero counters when nothing survives.
    """
    from src.ml_momentum.dataset import build_momentum_dataset

    try:
        ds = build_momentum_dataset(ohlcv=spy_ohlcv, market_close=spy_ohlcv["Close"],
                                    horizon=40, lookback_bars=50)
    except ValueError as e:                         # no candidates at all -> honest empty read downstream
        print(f"[read] momentum selector found nothing on cached SPY bars: {e}")
        return pd.DataFrame(), {"window_rows": 0}

    X = ds.X.join(ds.y[["y_barrier", "y_ret", "t_exit"]], how="inner")
    idx = _naive_index(X.index)
    X = X.set_axis(idx).sort_index()
    X["ticker"] = "SPY"                      # enrichment chain keys on ticker+date identity
    X["sector"] = MOM_SECTOR_LABEL
    t_exit = pd.to_datetime(X["t_exit"], errors="coerce")
    t_exit = pd.DatetimeIndex(t_exit.dt.tz_localize(None)) if getattr(t_exit.dt, "tz", None) is not None else t_exit
    crosses_2026 = t_exit > TEST_END
    in_window = (X.index >= TEST_START) & (X.index <= TEST_END) & (~crosses_2026)
    stats = {"window_rows": int(in_window.sum()), "purged_crossing_into_2026": int(crosses_2026.sum())}
    return X[in_window], stats


# ------------------------------------------------------------------ replay leg -> daily returns
def replay_daily_leg(px: pd.Series, buy_map: dict[pd.Timestamp, int],
                     initial_cash: float = CASH0) -> pd.Series:
    """Fractional-share direct-return replay producing a DAILY SIMPLE-RETURN series.

    Same mechanics as scripts/backtest_ml_verdict.replay_equity (entry at signal-day close
    with inverse-vol-capped sizing; hold through end) but emits mark-to-market simple returns
    per bar so regime buckets aggregate cleanly. Bars before the first entry carry exactly
    0.0 — flat outside BUY spans by construction. Entry-day price moves are kept (equity is
    marked post-trade on each bar), matching that script's curve semantics.
    """
    px = px.sort_index()
    log_ret = np.log(px / px.shift(1)).to_numpy(float)
    rv = pd.Series(log_ret).rolling(RV_WINDOW, min_periods=RV_WINDOW).std().mul(np.sqrt(252)).to_numpy(float)

    cash = float(initial_cash); shares = 0.0
    sig = {pd.Timestamp(d): int(a) for d, a in buy_map.items()}
    eq = np.empty(len(px))
    for i in range(len(px)):
        p = float(px.iloc[i])
        if sig.get(px.index[i], 0) == 1 and np.isfinite(p) and p > 0:
            scale = 1.0 if not np.isfinite(rv[i]) or rv[i] <= 0 else min(TARGET_VOL / rv[i], 1.0)
            amount = min(cash, scale * (cash + shares * p))
            if amount > 0:
                add = amount / p; shares += add; cash -= amount
        eq[i] = cash + shares * p
    base = np.concatenate([[initial_cash], eq[:-1]])          # day-0 equity anchors at initial cash
    rets = np.where(base > 0, eq / base - 1.0, 0.0)
    s = pd.Series(rets, index=px.index, name="leg")
    s.iloc[0] = 0.0                                            # no prior mark to return against
    return s


# ------------------------------------------------------------------ regime walk
class _Snap:
    """Attribute-shaped feature snapshot the classifier rule table consumes."""
    close: float
    sma_200: float
    trend_3m: float
    off_high_1m: float
    drawdown: float


def regime_series_for_spy(bars_full_history: pd.DataFrame) -> pd.Series:
    """Classify every SPY bar via src.sandbox.regime; return date -> regime STRING Series.

    Walks complete history so each eval-window bar sees true trailing windows (SMA200 etc.).
    Warmup rows (< min_bars or NaN window values) are skipped — they never join buckets.
    """
    from src.sandbox.regime.classifier import RegimeClassifier
    from src.sandbox.regime.features import FeatureCalculator

    feats_df = FeatureCalculator().compute_series(bars_full_history.rename(columns={"Close": "close"}))
    clf = RegimeClassifier()
    labels: dict[pd.Timestamp, str] = {}
    for ts, row in feats_df.iterrows():
        vals = [row.get("close"), row.get("sma_200"), row.get("trend_3m"),
                row.get("off_high_1m"), row.get("drawdown")]
        if any(v is None or not np.isfinite(float(v)) for v in vals):
            continue                                          # warmup / undefined window
        snap = _Snap()
        snap.close, snap.sma_200, snap.trend_3m = float(vals[0]), float(vals[1]), float(vals[2])
        snap.off_high_1m, snap.drawdown = float(vals[3]), float(vals[4])
        labels[ts] = clf.decide(snap).value                   # Regime(str enum) -> underlying value string
    return pd.Series(labels, name="regime")


# ------------------------------------------------------------------ metrics
def _sharpe(r: np.ndarray) -> float | None:
    """Annualized Sharpe of a simple-return array (√252); None when undefined."""
    if len(r) < 2:
        return None
    vol = float(np.std(r, ddof=1))
    if not np.isfinite(vol) or vol <= 0:
        return None
    return round(float(np.mean(r) / vol * np.sqrt(252)), 3)


def bucket_stats(daily_ret: pd.Series, regime_map: pd.Series, bh_daily: pd.Series) -> pd.DataFrame:
    """Per-regime Sharpe/total/maxDD/hit-rate for one leg vs matched buy-and-hold.

    Buckets group days by that day's regime label; flat zero-return days outside BUY spans
    are included so the B&H comparator stays day-matched within each bucket. All four regimes
    always appear — empty ones with n_days=0 and null stats flagged sparse rather than dropped.
    An ALL row summarizes every window day.
    """
    from src.sandbox.regime.read import Regime

    df = pd.concat([daily_ret.rename("ret"), regime_map.rename("regime")], axis=1)
    df["bh"] = bh_daily.reindex(df.index).fillna(0.0)
    rows: list[dict] = []

    def _row(regime: str | None, sub: pd.DataFrame):
        r = sub["ret"].to_numpy(float); b = sub["bh"].to_numpy(float)
        if len(sub) == 0 or not np.isfinite(r).any():
            return {"leg": "", "regime": regime or "ALL", "n_days": int(len(sub)),
                    "sharpe_ann": None, "total_return_pct": None, "max_dd_pct": None,
                    "hit_rate": None, "bh_sharpe_ann": None, "bh_total_return_pct": None}
        mult_r = float(np.prod(1.0 + r)) - 1.0
        cum = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(cum)
        dd = float(np.max(1.0 - cum / peak))
        mult_b = float(np.prod(1.0 + b)) - 1.0
        return {"leg": "", "regime": regime or "ALL", "n_days": int(len(sub)),
                "sharpe_ann": _sharpe(r),
                "total_return_pct": round(mult_r * 100, 2),
                "max_dd_pct": round(dd * 100, 2),
                "hit_rate": round(float((r > 0).mean()), 3),
                "bh_sharpe_ann": _sharpe(b),
                "bh_total_return_pct": round(mult_b * 100, 2)}

    for member in Regime:                                    # all four regimes ALWAYS reported
        rows.append(_row(member.value, df[df["regime"] == member.value]))
    rows.append(_row(None, df))                              # ALL row over every window day
    out = pd.DataFrame(rows)
    out.insert(0, "sparse", np.where(out["n_days"] < 20, True, False))   # flag thin buckets honestly
    return out


# ------------------------------------------------------------------ report
def write_report(out_root: Path, table: pd.DataFrame, provenance: dict, curves: dict | None):
    """Persist summary.csv / summary.md (+ optional equity chart PNG; plot failure never sinks the read)."""
    table.to_csv(out_root / "summary.csv", index=False)
    md_lines = [
        "# Regime-routed SPY signal read — dip vs momentum ML scorers vs buy-and-hold\n",
        f"- window: {TEST_START.date()} .. {TEST_END.date()} only; 2026 excluded at frame level everywhere",
        f"- replay: fractional direct returns; RV{RV_WINDOW} sizing cap target_vol={TARGET_VOL:.0%}; entry signal-day close; hold-through-end",
        f"- ENTER rules: locked q{int(ENTER_QUANTILE*100)} on each track's own OOF score distribution (cuts in provenance below)",
        "- bucket stats include flat zero-return days so buy-and-hold comparators stay day-matched;",
        "- `sparse=True` marks buckets with n_days < 20 — treat their Sharpe as indicative only.",
        "- Descriptive daily-exposure aggregates per hunt protocol; ZERO edge claims attach.\n",
        "## Provenance\n", json.dumps(provenance, indent=2), "",
        "## Per-regime table\n", table.to_markdown(index=False)]
    (out_root / "summary.md").write_text("\n".join(md_lines))

    png = out_root / "equity_curves.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5))
        for key, series in (curves or {}).items():
            s: pd.Series = series
            ax.plot(s.index, np.cumprod(1.0 + s) * CASH0, label=key)
        ax.set_title(f"SPY {TEST_START.year}–{TEST_END.year}: equity by leg vs flat-cash baseline")
        ax.legend(); fig.tight_layout()
        fig.savefig(png, dpi=140); plt.close(fig)
    except Exception as e:
        print(f"[read] plotting skipped ({e})")


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="data/models")
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir)
    out_root = ROOT / "data" / "sandbox_reports" / f"regime_signal_read_{time.strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- data + full-history regime walk -----------------------------------
    spy_closes, bars_close_mirror = load_spy_closes()       # 2026 already dropped frame-level
    regimes_all = regime_series_for_spy(bars_close_mirror)
    in_window = (regimes_all.index >= TEST_START) & (regimes_all.index <= TEST_END)
    regime_map = regimes_all[in_window].astype(str)
    print("[read] regime bucket day counts:")
    print(regime_map.value_counts().to_string())

    # ---- dip leg from the operationalized scored cache ----------------------
    dip_scores, st_dip_frame = dip_candidate_scores()
    buys_dip, st_dip = score_dip(model_dir, dip_scores)
    print(f"[read] dip: {st_dip}")

    # ---- momentum leg via frozen artifact on freshly-cached real OHLCV ------
    spy_ohlcv = load_or_fetch_spy_ohlcv()
    X_mom, st_mom_frame = momentum_candidate_frame(spy_ohlcv)
    print(f"[read] momentum candidates before scoring: {st_mom_frame}")
    buys_mom, st_mom = score_momentum(model_dir, X_mom, spy_ohlcv)
    combined = dict(buys_dip); combined.update(buys_mom)     # union; same-day overlap stacks per replay policy
    print(f"[read] momentum fired: n={len(buys_mom)}")

    # ---- replay legs over padded window (RV warmup included) ----------------
    px_win = spy_closes[(spy_closes.index >= TEST_START) & (spy_closes.index <= TEST_END)]
    pad_start = max(spy_closes.index.min(), TEST_START - pd.Timedelta(days=int((RV_WINDOW + 5) * 1.7)))
    px_padded = spy_closes[(spy_closes.index >= pad_start) & (spy_closes.index <= TEST_END)]

    def _leg(buy_map):
        full_leg = replay_daily_leg(px_padded, buy_map)
        return full_leg[full_leg.index.isin(regime_map.index)]      # stats only on classified window days

    legs = {"dip": _leg(buys_dip), "momentum": _leg(buys_mom), "combined": _leg(combined)}
    bh_daily = px_win.pct_change().fillna(0.0)

    frames = []
    for name, lg in legs.items():
        f = bucket_stats(lg.reindex(regime_map.index).fillna(0.0), regime_map, bh_daily)
        f["leg"] = name
        frames.append(f)
    table = pd.concat(frames, ignore_index=True)[["leg", "regime", "sparse", "n_days", "sharpe_ann",
                                                  "total_return_pct", "max_dd_pct", "hit_rate",
                                                  "bh_sharpe_ann", "bh_total_return_pct"]]

    provenance = {
        "window": [str(TEST_START.date()), str(TEST_END.date())],
        "enter_quantile": ENTER_QUANTILE,
        "dip_model": {"artifact": "barrier_logreg_v1.pkl via operationalized cache", **st_dip_frame, **st_dip},
        "momentum_artifact": st_mom | {"frame_audit": st_mom_frame},
        "replay_conventions": (f"RV{RV_WINDOW}/target_vol={TARGET_VOL:.0%}; entry signal-day close; "
                               "hold-through-end; flat outside BUY spans"),
        "regime_classifier": ("src.sandbox.regime default RegimeConfig "
                              "(sma200/trend63/+5pct/-10pct/dd15pct); all four regimes reported"),
        "price_note": ("replay/regime/buy-hold use offline benchmark CLOSES; momentum candidate FEATURES "
                       "use real yfinance OHLCV cached at .agents/cache/spy_ohlcv_momentum_regime.pkl "
                       "(close-only leg cannot produce volume-dependent contract columns or true prior-high triggers)"),
    }
    write_report(out_root, table, provenance, curves=legs)

    print("\n=== PER-REGIME SHARPE — strategy vs matched buy-and-hold per bucket ===")
    print(table.to_string(index=False))
    print(f"\nwrote -> {out_root.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())