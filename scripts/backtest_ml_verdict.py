"""Backtest driver: barrier_logreg ML verdict vs buy-and-hold across all panel tickers.

Scoring model (frozen before running): ENTER-band signals come from
``data/models/barrier_logreg_v1.pkl`` (produced by scripts/train_ml_verdict_model.py);
execution is a DIRECT RETURN REPLAY per user directive: fractional shares, entry at the
SIGNAL-DAY close, then the ticker's own daily close-to-close return applied to exposure.
No integer-share lots, no next-close fill gaps, no order rejections — P&L is simply the
compounded product of (position weight x underlying return) over each holding period.
Position sizing keeps the inverse-vol convention: an ENTER invests min(available cash,
min(target_vol / realized_annualized_vol[rv_window], 1) x equity-at-entry); later ENTERs
stack as add-ons while cash remains (policy: take everything the model fires; never exit —
hold-through-end variant, since iter-23 showed downside gating is not trustworthy).

Windows:
  train : TRAIN span scored ONLY via stored purged-CV out-of-fold raw scores -> frozen
          isotonic calibration + band edges (honest walk-forward read; never in-sample).
  test  : TEST span scored by the FULL-TRAIN-fit artifact. Second-tier status per hunt
          protocol; zero edge claims attach to these numbers.

Outputs: data/sandbox_reports/ml_verdict_<stamp>/{summary.csv,summary.md} with final
equity multiples vs same-window buy-and-hold per ticker plus shared SPY legs (the honest
'S&P' stand-in — no index series beyond SPY exists in caches). Prices come from the panel
cache (.agents/cache/sector_panel.pkl 'prices'), so runs are fully offline & deterministic.

Usage: python scripts/backtest_ml_verdict.py [--model-dir data/models] [--windows train,test]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RV_WINDOW = 63            # one quarter of bars for realized-vol sizing
TARGET_VOL = 0.20         # annualized vol target for inverse-vol notional cap
# ------------------------------------------------------------------ firing-rule switch (locked choice)
# ENTER_MODE selects how a row becomes a BUY signal ('q' | 'ev' | 'band'):
#   'q'    : raw model score >= quantile of the TRAIN-OOF score distribution (DEFAULT, locked 2026-12-27).
#            q=0.6 was confirmed by the phase-7d sweep (scripts/sweep_ml_verdict_threshold.py) as sitting in
#            the stable high-Sharpe plateau with sign-consistent split-halves and below-median inter-ticker
#            Sharpe CV; see .agents/notes/ml_phase5_dislocations.md "Phase-7 d" for the full landscape note.
#   'ev'   : calibrated expected trade EV (%) >= ENTER_EV_FLOOR (explored in 7c; fired on ~78-92% of rows —
#            take-all-minus-AVOID behavior, kept only as a documented variant).
#   'band' : original artifact quartile-band ENTER edge (top raw-score decile cut, frozen at fit time).
# Risk control is delegated to inverse-vol sizing + hold-through-end regardless of mode.
ENTER_MODE = "q"
SOFT_ENTER_QUANTILE = 0.60    # used when ENTER_MODE == 'q'
SOFT_ENTER_EV_PCT = 0.5       # used when ENTER_MODE == 'ev'
CASH0 = 100_000.0


def load_prices() -> dict[str, pd.Series]:
    """Cached daily closes: panel tickers + benchmark legs (SPY) — fully offline.

    Prices come from two caches that never overlap in symbols: sector_panel.pkl holds the
    11-ticker universe, benchmarks.pkl holds SPY/^VIX/XLK/SOXX. Both indices may be
    tz-aware; everything is normalized to naive for window comparisons downstream.
    """
    import pickle
    from experiments.multi_panel import CACHE_DIR, PANEL_CACHE

    blob = pickle.loads(PANEL_CACHE.read_bytes())
    bench_path = CACHE_DIR / "benchmarks.pkl"
    prices_blob = dict(blob["prices"])
    if bench_path.exists():
        prices_blob.update(pickle.loads(bench_path.read_bytes()).get("series", {}))

    def _naive(s: pd.Series) -> pd.Series:
        idx = pd.DatetimeIndex(pd.to_datetime(s.index))
        out = s.copy()
        out.index = idx.tz_localize(None) if idx.tz is not None else idx
        return out.sort_index()

    return {str(k): _naive(v) for k, v in prices_blob.items()}


def replay_equity(px: pd.Series, signals: dict[pd.Timestamp, int], initial_cash: float = CASH0) -> list[tuple[pd.Timestamp, float]]:
    """Fractional-share return replay over one ticker's close series and signal map.

    Args:
        px: Daily closes indexed by date (tz-naive), covering the full window.
        signals: ``{signal_date: action}``; BUY=+1 invests at THAT day's close with an
            inverse-vol-capped fraction of equity; SELL_ALL=-2 liquidates (none expected —
            default policy holds through end); anything else is a no-op.
        initial_cash: Starting capital.

    Returns:
        ``(date, post-trade equity)`` curve sampled at every bar of ``px``.
    """
    px = px.sort_index()
    idx = px.index.astype("datetime64[ns]")
    log_ret = np.log(px / px.shift(1)).to_numpy(float)
    rv = pd.Series(log_ret).rolling(RV_WINDOW, min_periods=RV_WINDOW).std().mul(np.sqrt(252)).to_numpy(float)

    cash = float(initial_cash)
    shares = 0.0                                    # fractional by design per user directive
    sig_pos = {pd.Timestamp(d): int(a) for d, a in signals.items()}
    curve: list[tuple[pd.Timestamp, float]] = []

    for i, d in enumerate(idx):
        p = float(px.iloc[i])
        act = sig_pos.get(d)
        if act == 1 and p > 0:                      # ENTER: size off TODAY's close/equity/RV
            scale = 1.0 if not np.isfinite(rv[i]) or rv[i] <= 0 else min(TARGET_VOL / rv[i], 1.0)
            amount = min(cash, scale * (cash + shares * p))
            if amount > 0:
                add_shares = amount / p
                shares += add_shares
                cash -= amount
        elif act == -2:                             # defensive liquidation only; unused by default policy
            cash += shares * p
            shares = 0.0
        curve.append((d.to_pydatetime().date(), cash + shares * p))
    return curve


def buyhold_curve(px: pd.Series, initial_cash: float = CASH0) -> list[tuple[pd.Timestamp, float]]:
    """All-capital buy-and-hold reference over identical bars."""
    px = px.sort_index()
    first = float(px.iloc[0])
    shares = initial_cash / first                    # fractional entry at day-one close
    return [(d.to_pydatetime().date(), shares * float(p)) for d, p in px.items()]


def summarize(curve: list, cash0: float = CASH0) -> dict:
    vals = np.array([v for _, v in curve], dtype=float)
    if not len(vals):
        return {"mult": 1.0, "max_dd_pct": 0.0}
    peak = np.maximum.accumulate(np.where(vals > 0, vals, np.nan))
    dd = float(np.nanmax(1 - vals / peak))
    return {"mult": round(float(vals[-1] / cash0), 4), "max_dd_pct": round(dd * 100, 2)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", default="data/models")
    parser.add_argument("--windows", default="train,test")
    args = parser.parse_args(argv)
    model_dir = Path(args.model_dir)
    windows_wanted = set(w.strip() for w in args.windows.split(","))

    from experiments.__init__ import _phase5_frames
    from experiments.multi_panel import SECTORS
    from src.signals.base import Action
    from src.signals.ev_bands import EVBandSignal

    tickers = [t for group in SECTORS.values() for t in group] + ["SPY"]
    prices = load_prices()

    manifest = json.loads((model_dir / "manifest.json").read_text())
    model = EVBandSignal.load(model_dir / f"{manifest['model']}.pkl")
    cuts = list(getattr(model, "_band_raw_edges") or [])

    tr, te = _phase5_frames()
    sidecar = np.load(model_dir / "oof_sidecar.npz", allow_pickle=False)
    oof = pd.DataFrame({"dates": pd.to_datetime(sidecar["dates"]).tz_localize(None),
                        "ticker": sidecar["ticker"].astype(str),
                        "score": sidecar["score"].astype(float)})
    ev_oof = model.calibrate_ev(oof["score"].to_numpy())        # honest OOF raw -> calibrated EV(%)

    # ---- Soft-entry threshold: frozen from the TRAIN-OOF score distribution BEFORE any outcome read.
    if ENTER_MODE == "q":
        finite_scores = oof.loc[np.isfinite(oof["score"]), "score"]
        soft_raw_cut = float(np.quantile(finite_scores, SOFT_ENTER_QUANTILE))
        ev_floor = None
    elif ENTER_MODE == "ev":
        soft_raw_cut = None
        ev_floor = SOFT_ENTER_EV_PCT
    else:                                   # 'band': frozen artifact-edge actions verbatim
        soft_raw_cut = ev_floor = None

    out_root = Path("data/sandbox_reports") / f"ml_verdict_{time.strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    def add(window_label: str, ticker: str, strategy_name: str, curve, n_signals: int | None = None):
        s = summarize(curve)
        row = {"window": window_label, "ticker": ticker, "strategy": strategy_name,
               "n_enter_dates": n_signals if n_signals is not None else "", **s}
        rows.append(row)
        print(f"  [{window_label:>5}] {ticker:<5} {strategy_name:<18} mult={s['mult']:.4f} dd={s['max_dd_pct']:>6}%")

    def window_for(dates_min, dates_max) -> tuple[pd.Timestamp, pd.Timestamp]:
        return pd.Timestamp(dates_min), pd.Timestamp(dates_max) + pd.Timedelta(days=3)

    # ---------------------------------------------------------------- TRAIN (walk-forward OOF)
    if "train" in windows_wanted and tr is not None and len(tr) > 0:
        w_start, w_end = window_for(oof["dates"].min(), oof["dates"].max())
        print(f"\n== TRAIN window {w_start.date()}..{w_end.date()} — purged-CV OOF signals only ==")
        for tk in [t for t in tickers if t != "SPY"]:
            sel_tk = (oof["ticker"] == tk).to_numpy()
            px_all = prices.get(tk)
            if px_all is None or not len(px_all):
                print(f"  [train] {tk}: no cached prices — skipped"); continue
            win_px = px_all[(px_all.index >= w_start) & (px_all.index <= w_end)]
            if soft_raw_cut is not None:
                enter_mask = oof["score"].to_numpy() >= soft_raw_cut          # quantile cut on raw scores
            elif ev_floor is not None:
                enter_mask = ev_oof >= ev_floor                              # calibrated-EV floor
            else:
                enter_mask = ev_oof >= cuts[-1] if len(cuts) else np.zeros(len(ev_oof))   # artifact band edge
            sigs = {pd.Timestamp(d): int(Action.BUY)
                    for d, is_e, act_ok in zip(oof.loc[sel_tk, "dates"], enter_mask[sel_tk],
                                               np.isfinite(oof.loc[sel_tk, "score"]))
                    if bool(is_e) and bool(act_ok)}
            add("train", tk, "ml_signal", replay_equity(win_px, sigs), len(sigs))
            add("train", tk, "buyhold", buyhold_curve(win_px))

    # ---------------------------------------------------------------- TEST (full-train artifact)
    if "test" in windows_wanted and te is not None and len(te) > 0:
        idx_te = pd.DatetimeIndex(pd.to_datetime(te.index).tz_localize(None))
        w_start, w_end = window_for(idx_te.min(), idx_te.max())
        print(f"\n== TEST window {w_start.date()}..{w_end.date()} — full-train-fit artifact scores ==")
        pred_te = model.predict_frame(te.reindex(columns=model.feature_cols))
        if soft_raw_cut is not None:
            actions_te = np.where(pred_te["score_raw"].to_numpy() >= soft_raw_cut, int(Action.BUY), int(Action.HOLD))
        elif ev_floor is not None:
            actions_te = np.where(pred_te["ev_calibrated_pct"].to_numpy() >= ev_floor, int(Action.BUY), int(Action.HOLD))
        else:
            actions_te = pred_te["action"].to_numpy()                        # frozen artifact-band action
        scored = pd.DataFrame({"dates": idx_te, "ticker": te["ticker"].astype(str).to_numpy(),
                               "action": actions_te})
        for tk in [t for t in tickers if t != "SPY"]:
            px_all = prices.get(tk)
            if px_all is None or not len(px_all):
                continue
            win_px = px_all[(px_all.index >= w_start) & (px_all.index <= w_end)]
            sel_tk = (scored["ticker"] == tk).to_numpy()
            sigs = {pd.Timestamp(d): int(a) for d, a in zip(scored.loc[sel_tk, "dates"], scored.loc[sel_tk, "action"])
                    if int(a) == int(Action.BUY)}
            add("test", tk, "ml_signal", replay_equity(win_px, sigs), len(sigs))
            add("test", tk, "buyhold", buyhold_curve(win_px))

    # ---------------------------------------------------------------- SPY benchmark legs
    spans = {}
    if "train" in windows_wanted and tr is not None:
        spans["train"] = window_for(oof["dates"].min(), oof["dates"].max())
    if "test" in windows_wanted and te is not None:
        idx_te2 = pd.DatetimeIndex(pd.to_datetime(te.index).tz_localize(None))
        spans["test"] = window_for(idx_te2.min(), idx_te2.max())
    spy_px = prices.get("SPY")
    for win, (s, e) in spans.items():
        if spy_px is None or not len(spy_px):
            continue
        add(win, "SPY", "spy_buyhold", buyhold_curve(spy_px[(spy_px.index >= s) & (spy_px.index <= e)]))

    # ---------------------------------------------------------------- artifacts
    df = pd.DataFrame(rows)
    csv_path = out_root / "summary.csv"; md_path = out_root / "summary.md"
    if len(df):
        df.to_csv(csv_path, index=False)
        pivot = df.pivot_table(index=["window", "ticker"], columns="strategy", values="mult").round(4)
        md_lines = ["# ML verdict backtest — fractional-share return replay\n",
                    f"- artifact `{manifest['model']}` backend={manifest['backend']} d={manifest['d_features']}",
                    f"- sizing: inverse-vol cap target_vol={TARGET_VOL:.0%} ann.; entry at signal-day close; hold through end; ENTERs stack while cash remains",
                    "- train signals scored via purged-CV OOF only; test via full-train artifact (second tier — no edge claims)", "",
                    "## Final equity multiples\n", pivot.to_markdown(), "",
                    "## Full rows\n", df.to_markdown(index=False)]
        md_path.write_text("\n".join(md_lines))
        print(f"\nwrote {csv_path}\nwrote {md_path}")
        print(pivot.to_string())
    else:
        print("no runs completed — nothing to summarize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())