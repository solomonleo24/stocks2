"""Walk-forward >= 2024 sandbox test of the direct-EV winners from notebooks/sigma_cfg_mom1_rev2p5.ipynb.

Pre-registered protocol (recorded in the notebook BEFORE execution):

* Universe : frozen 27-ticker ML panel restricted to symbols whose bars are cached under data/sandbox_cache/.
* Folds    : expanding quarters anchored at TRAIN_END = 2024-01-01; fold k spans [start_k, end_k) with
             calendar-quarter boundaries. ONE strategy instance + signal map per (ticker, head, rule, fold),
             where each fold's map contains ONLY that fold's fired dates (decisions never see future rows).
* Heads/rules: momentum s1 ev_gbdt_huber & ev_ridge (pruned fits) at pred>0 and τ=bias+0.25σ_err (frozen
             constants from the executed notebook sweep); reversion s1.5 ev_gbdt_huber (full-78 fit) at
             pred>0 only — its margin curve was single-digit-n noise. buyhold sampled as control.
* Sizing   : EvSignalStrategy defaults (inverse-vol base sizing, fully collateralized). Stock legs fill at
             REAL cached OHLCV closes minus broker costs; synthetic chain is irrelevant for stock entries.
* Output   : pooled trade P&L by tag, mean per-account total return, max DD, fraction of accounts positive.

Usage: python scripts/run_ev_walkforward_sandbox.py [--out-dir data/sandbox_reports] [--tickers NVDA AMD ...]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import date as dt_date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sandbox.data.market import MarketData
from src.sandbox.engine.broker import BrokerConfig
from src.sandbox.engine.harness import SandboxConfig, run_sandbox
from src.sandbox.strategies.ev_signal import EvSignalStrategy

DATA_DIR = ROOT / "data" / "models"
TRAIN_END = dt_date(2024, 1, 1)
# τ_k constants frozen from the executed notebook sweep (OOF bias + k·σ on pruned fits); DO NOT refit here.
TAU_PCT_K025 = {"momentum": 3.29, "reversion": 2.06}        # % -> decimal at use


def universe_with_cache() -> list[str]:
    """Frozen panel symbols that have sandbox bar cache; skips missing with a loud note."""
    from experiments.gbdt_expansion import _all_sectors
    cached = {p.stem.upper() for p in (ROOT / "data" / "sandbox_cache").glob("*.parquet")}
    out, skipped = [], []
    for tickers in _all_sectors().values():
        for t in tickers:
            (out if t.upper() in cached else skipped).append(t)
    print(f"[universe] {len(out)} tickers with bars | no-cache skips: {skipped}")
    return sorted(set(out))


HEAD_SPECS = {                       # head key -> (artifact filename, dataset build key, track label for τ)
    "mom_gbdt_predpos": ("ev_reg_gbdt_huber_momentum_s1.pkl", "fullset_momentum_s1.pkl", "momentum"),
    "mom_ridge_predpos": ("ev_reg_ridge_momentum_s1.pkl", "fullset_momentum_s1.pkl", "momentum"),
    "rev_gbdt_predpos": ("ev_reg_gbdt_huber_reversion_s1.5.pkl", "fullset_reversion_s1.5.pkl", "reversion"),
}
RULES = {"pred_pos": None, "k025": 0.25}                    # rule -> k multiplier into TAU_PCT_K025 (None = plain zero cut)


def score_all_rows(artifact_name: str, build_key: str) -> list[tuple[str, float]]:
    """Predict every pooled-row signal date using ONLY saved TRAIN-fit components (no refitting)."""
    art = pickle.load(open(DATA_DIR / artifact_name, "rb"))
    feats: list[str] = art["feature_cols"]
    med, mu, sd, model = art["_med_"], art["_mu_"], art["_sd_"], art["_backend_obj"]

    blob = pickle.load(open(ROOT / "data" / "models" / "setup_datasets" / "sigma_sweep" / build_key, "rb"))
    X_all = blob["payload"]["X"]
    missing = [c for c in feats if c not in X_all.columns]
    assert not missing, f"artifact features absent from cached build {build_key}: {missing}"
    arr = np.asarray(X_all[feats].to_numpy(dtype=np.float64))
    filled = np.where(np.isfinite(arr), arr, med)
    pred = np.asarray(model.predict((filled - mu) / sd), dtype=float)

    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(X_all["signal_date"])))
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    return [(d.date().isoformat(), float(v)) for d, v in zip(dates, pred)]


def quarter_folds(data_end: dt_date) -> list[tuple[dt_date, dt_date]]:
    """Expanding calendar-quarter folds anchored at TRAIN_END."""
    bounds, y, m = [], TRAIN_END.year, 1
    while True:
        q_start_y, q_start_m = (y + 1, 1) if m == 10 else (y, {7: 10, 10: 1}.get(m, m + 3))
        b = dt_date(q_start_y, q_start_m, 1)
        if b >= data_end:
            break
        bounds.append(b)
        y, m = q_start_y, q_start_m
    folds: list[tuple[dt_date, dt_date]] = []
    prev = TRAIN_END
    for b in bounds:
        if prev < b:
            folds.append((prev, min(b, data_end)))
        prev = max(prev, b)
    if prev < data_end:
        folds.append((prev, data_end))                          # trailing partial quarter
    return [(TRAIN_END, e) for _, e in [f] ] if False else folds


MARKET_CACHE: dict[str, Any] = {}


def get_full_market(ticker: str, data_end: dt_date):
    """ONE full-range load per ticker for the whole script lifetime — never re-download a shorter window
    (load_or_download OVERWRITES cache on uncovered requests; short fold ends would truncate history)."""
    if ticker not in MARKET_CACHE:
        md = MarketData.load(ticker, TRAIN_END - timedelta(days=800), data_end, warmup_years=3)
        # Drop the in-progress TODAY bar: yfinance rows carry OHLC with Close=NaN mid-session;
        # the engine would otherwise mark/fill/liquidate against that phantom quote (NaN equity).
        ok = md._ohlcv["Close"].notna().to_numpy()
        md._ohlcv = md._ohlcv[ok]
        from src.sandbox.core.calendar import trading_days as _td     # same helper the ctor builds dates with
        md._dates = _td(md._ohlcv.index)
        MARKET_CACHE[ticker] = md
    return MARKET_CACHE[ticker]


def slice_market(full_mkt, fold_start: dt_date, fold_end: dt_date):
    """Point-in-time view truncated AT fold_end so engine force-liquidation lands on a real quote date.

    The harness closes open positions at ``market.trading_days[-1]``; sharing an unbounded MarketData would
    push that to today's bar where quotes may not exist for our (possibly delisted-or-sparse) symbols,
    producing NaN equity rows. Slicing keeps every fold self-contained without re-downloading anything."""
    from src.sandbox.data.market import MarketData as MD
    fe_np64 = np.datetime64(pd.Timestamp(fold_end))                         # same dtype as index internals -> comparison safe
    idx_vals = full_mkt._ohlcv.index.to_numpy(dtype='<M8[ns]')              # force consistent ns resolution regardless of input type
    mask = idx_vals <= fe_np64
    ohlcv = full_mkt._ohlcv[mask]
    def _cut(series):
        if series is None: return None
        si_vals = pd.DatetimeIndex(series.index).to_numpy(dtype='<M8[ns]')     # consistent ns dtype for safe comparison
        m2 = si_vals <= fe_np64
        return series[m2]
    rf = _cut(getattr(full_mkt, '_risk_free', None))
    vix = _cut(getattr(full_mkt, '_vix', None))
    return MD(symbol=full_mkt.symbol, ohlcv=ohlcv, risk_free=rf if rf is not None else pd.Series(dtype=float), vix=vix, start=fold_start, end=fold_end)


def run_fold(ticker: str, fold_start: dt_date, fold_end: dt_date, signals: list[list[Any]], data_end: dt_date) -> Any:
    """One Harness instance over one fold; cached full market sliced to a point-in-time view per fold."""
    market = slice_market(get_full_market(ticker, data_end), fold_start, fold_end)   # NO cache mutation ever
    cfg = SandboxConfig(symbol=ticker, start=fold_start, end=fold_end, initial_cash=100_000.0,
                        broker=BrokerConfig(slippage=0.001, stock_commission_per_order=1.0),
                        market=market, warmup_years=3)   # honest friction: 10 bps adverse fill per side + $1/order
    strat = EvSignalStrategy({"signals": signals, "rv_window": 63})     # plain-value params only (rule #3)
    return run_sandbox(cfg, strat)


def pooled_metrics(runs: list[Any]) -> dict[str, Any]:
    """Aggregate per-account equity curves + trade P&L tags across a universe of fold runs."""
    if not runs:
        return {"n_runs": 0}
    pnl_by_tag: dict[str, float] = {}
    n_fills_total = 0
    for r in runs:
        n_fills_total += len(getattr(r, "fills", []) or [])          # real fill count, not lifecycle tags
        for tag, v in (getattr(r, "trade_pnl", {}) or {}).items():
            pnl_by_tag[tag] = round(pnl_by_tag.get(tag, 0.0) + float(v), 2)
    finals, starts = [], []
    norm_curves = []
    for r in runs:
        curve = [v for _, v in r.equity_curve]
        finals.append(curve[-1]); starts.append(curve[0])
        base = curve[0] or 1.0
        norm_curves.append([c / base for c in curve])                 # normalize each account to 1.0 start
    def _sharpe(curve_vals: list[float]) -> float:
        """Annualised Sharpe on one equity curve; rf=0 convention."""
        p = np.asarray(curve_vals, dtype=float); dr = p[1:] / p[:-1] - 1.0
        sd = float(np.std(dr, ddof=1)) if len(p) > 2 else 0.0
        return float(np.mean(dr) / sd * np.sqrt(252)) if abs(sd) > 1e-12 else 0.0

    L = min(len(c) for c in norm_curves) if norm_curves else 0
    # Dollar-pooled portfolio curve: each account starts at $100k -> plain sum is multi-account value path
    raw_curves = [[v for _, v in r.equity_curve][:L] for r in runs]
    sum_path = np.sum(np.column_stack(raw_curves), axis=1) if L else np.array([len(runs)*1e5])
    mean_path = np.mean(np.column_stack([c[:L] for c in norm_curves]), axis=1) if L else np.array([1.0])
    rets = [(f / s - 1) * 100 for f, s in zip(finals, starts)]
    return {"n_runs": len(runs), "n_fills": int(n_fills_total), "pnl_by_tag_usd": pnl_by_tag,
            "mean_total_return_pp_per_account": round(float(np.mean(rets)), 2),
            "median_total_return_pp": round(float(np.median(rets)), 2),
"sharpe_mean_per_account": round(float(np.mean([_sharpe(c) for c in norm_curves])), 3),
            "sharpe_median_per_account": round(float(np.median([_sharpe(c) for c in norm_curves])), 3),
            "portfolio_sharpe_pooled_dollars": round(_sharpe(list(sum_path)), 3),
            "pooled_equity_max_dd_pct": round(float(((sum_path / np.maximum.accumulate(sum_path)) - 1).min() * 100), 2),
            "accounts_positive_frac": round(float(np.mean([f > s for f, s in zip(finals, starts)])), 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "sandbox_reports"))
    ap.add_argument("--tickers", nargs="*", help="restrict universe (debug)")
    ap.add_argument("--mode", choices=["chained", "folds"], default="chained",
                    help="chained: ONE continuous account per ticker over the whole >=2024 span "
                         "(default; no refits needed — heads are frozen TRAIN-era artifacts). "
                         "folds: legacy independent per-quarter $100k accounts.")
    args = ap.parse_args(argv)

    t0 = time.time()
    tickers = [t.upper() for t in args.tickers] if args.tickers else universe_with_cache()
    data_ends = []
    for tk in tickers:
        df = pd.read_parquet(ROOT / "data" / "sandbox_cache" / f"{tk}.parquet")
        data_ends.append(pd.Timestamp(df.index.max()).date())
    DATA_END = min(data_ends)
    folds = quarter_folds(DATA_END)
    spans = [(TRAIN_END, DATA_END)] if args.mode == "chained" else folds
    label = "one chained account per ticker" if args.mode == "chained" else f"{len(folds)} quarterly fold-accounts"
    print(f"[window] common end {DATA_END} | mode={args.mode}: {label}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # ---- CONTROL: same windows, same costs, pure buy-and-hold per ticker-fold (era-beta benchmark) ----
    from src.sandbox.strategies.buy_hold import BuyHoldStrategy
    bh_runs = []
    for tk in tickers:
        for lo, hi in spans:
            try:
                mkt = slice_market(get_full_market(tk, DATA_END), lo, hi)
                cfg = SandboxConfig(symbol=tk, start=lo, end=hi, initial_cash=100_000.0,
                                    broker=BrokerConfig(slippage=0.001, stock_commission_per_order=1.0),
                                    market=mkt, warmup_years=3)
                r = run_sandbox(cfg, BuyHoldStrategy({}))
                eqf = r.equity_curve[-1][1] if getattr(r, "equity_curve", None) else float("nan")
                if np.isfinite(eqf): bh_runs.append(r)
            except Exception as e:
                print(f"[bh skip] {tk} [{lo}..{hi}): {type(e).__name__}")
    results["CONTROL|buyhold_same_windows"] = pooled_metrics(bh_runs)
    print(f"[done] CONTROL buyhold: mean_ret_pp={results['CONTROL|buyhold_same_windows'].get('mean_total_return_pp_per_account')} sharpe_mean={results['CONTROL|buyhold_same_windows'].get('sharpe_mean_per_account')}")

    for hk, (art_name, build_key, track_label) in HEAD_SPECS.items():
        pairs_all = score_all_rows(art_name, build_key)
        n_total = len(pairs_all)
        rule_names = list(RULES) if not hk.startswith("rev") else ["pred_pos"]   # rev margin curve was single-digit-n noise
        for rk in rule_names:
            k = RULES[rk]
            tau_pct = 0.0 if k is None else TAU_PCT_K025[track_label] * (k / 0.25)
            fired = [(d, v) for d, v in pairs_all if v > tau_pct / 100 and pd.Timestamp(d).date() >= TRAIN_END]
            agg_runs = []
            per_fold_counts: list[int] = []
            head_spans = [(TRAIN_END, DATA_END)] if args.mode == "chained" else folds
            # Chained mode: ONE map (all fired dates) + ONE instance per ticker across the full span.
            # Fold mode: fresh instance + window-scoped map per quarter (legacy comparison path).
            for tk in tickers:
                for lo, hi in head_spans:
                    sig_map = [[d, v] for d, v in fired if lo <= pd.Timestamp(d).date() < hi]
                    if not sig_map:
                        continue
                    per_fold_counts.append(len(sig_map))
                    r = run_fold(tk, lo, hi, sig_map, DATA_END)
                    last_eq = r.equity_curve[-1][1] if getattr(r,'equity_curve',None) else float('inf')
                    if np.isfinite(last_eq): agg_runs.append(r)   # skip windows that fail to price (e.g., end-of-data boundary issues)
                    else: print(f"[skip ] {tk}/{hk}/{rk} [{lo}..{hi}): non-finite equity — window likely spans beyond available data")
            results[f"{hk}|{rk}"] = pooled_metrics(agg_runs) | {"tau_pct": tau_pct,
                                                                "signal_rows_total_fired": len(fired),
                                                                "rows_per_fold_mean": round(float(np.mean(per_fold_counts)), 1) if per_fold_counts else 0.0}
            print(f"[done] {hk}/{rk} (τ={tau_pct:.2f}%): {results[f'{hk}|{rk}']} @ {time.time()-t0:.0f}s")

    out_path = out_dir / f"ev_walkforward_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    payload = {"created_utc": pd.Timestamp.now("UTC").isoformat(), "data_end": str(DATA_END),
               "universe_n": len(tickers), "tickers": tickers,
               "folds": [[str(a), str(b)] for a, b in folds],
               "heads_artifacts": HEAD_SPECS, "tau_constants_pct_k025": TAU_PCT_K025,
               "results": results}
    out_path.write_text(json.dumps(payload, indent=1, default=str))
    print(f"\n[saved] {out_path.relative_to(ROOT)} | total {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
