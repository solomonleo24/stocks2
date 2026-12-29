"""Pull one ticker's data up to today and build a model-ready feature frame for
barrier_logreg_v1 (data/models/), then score every dip-candidate signal day.

Reproduces the phase-5 enrichment chain that produced the training panel
(experiments.multi_panel -> attach_pit_fundamentals -> attach_signal_close ->
phase4 _compute_norm_cols -> industry_rel.build_rel_features) on FRESH bars, so
a live date can be scored even though it postdates the frozen panel cache:

  1. fetch_daily(ticker, "max") + refreshed benchmarks (SPY/^VIX/XLK/SOXX leg)
  2. feature_frame(df, market_close=SPY close) over ALL bars
  3. select_signal_rows: z_20 <= -1.5 within lookback AND close broke above the
     prior day's high — same candidate rule as build_dataset / the panel
  4. PIT fundamentals from data/stocks.db (filing_date-keyed; nothing future leaks)
  5. signal_close-derived multiples (fund_pe_trailing / fund_earnings_yield /
     fund_fwd_pe_proxy) at each row's own decision-time close
  6. phase-4 normalization columns (ema_dist_*, n_dollar_vol_z, n_amihud_z,
     n__fund_fwd_ey, dx_* cross-sectional ranks)
  7. rb_mkt_*/rb_ind_*/vix_level_z relative-benchmark features
  8. EVBandSignal.load(...).predict_frame -> raw score, calibrated EV, pct rank,
     band (AVOID/WATCH/ENTER), action; y_barrier/y_ret joined where labelable

Outputs (default under .agents/cache and reports dir):
  .agents/cache/{tk}_feature_frame.pkl   full scored frame (pickle for reuse)
  {out_csv}                              human-readable CSV of every candidate row

Usage: python scripts/build_ticker_features.py [--ticker AVGO] [--sector semis_hw_ext]
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_PATH = ROOT / "data" / "models" / "barrier_logreg_v1.pkl"


def build_feature_frame(ticker: str, sector: str, horizon: int = 30,
                        force_bench_refresh: bool = True) -> tuple[pd.DataFrame, dict]:
    """Fresh candidate-day feature frame for ``ticker`` through the latest bar."""
    from src.signals import fetch_daily, feature_frame
    from src.signals.labels import build_labels, select_signal_rows
    from experiments.multi_panel import attach_pit_fundamentals, attach_signal_close
    from experiments.phase4 import _compute_norm_cols
    from experiments.industry_rel import build_rel_features

    # Benchmarks first — SPY close feeds cross-sectional features; the rest feed rb_*.
    from experiments.industry_rel import load_benchmarks, SECTOR_BENCH, MARKET_BENCH
    extra = {"semis_hw_ext": "SOXX", "tech_sw_ext": "XLK"}
    bench = load_benchmarks(force_refresh=force_bench_refresh,
                            extra_symbols=tuple(sorted(set(extra.values()))))
    spy_close = bench[MARKET_BENCH]

    df = fetch_daily(ticker, period="max")
    print(f"[pull] {ticker}: {len(df)} bars {df.index[0].date()} .. {df.index[-1].date()} | "
          f"benchmarks thru {spy_close.index[-1].date()}")

    x_full = feature_frame(df, market_close=spy_close)
    signals = select_signal_rows(df, z_col="z_20", z_threshold=-1.5, z_lookback=5)
    frame = x_full.loc[pd.DatetimeIndex(signals)].copy()
    frame["ticker"] = ticker
    frame["sector"] = sector
    print(f"[signals] {len(frame)} dip-candidate signal days (z_20<=-1.5 + prior-high break)")

    # Labels where the 30-bar outcome window fits inside history (context only — never scored).
    lab = build_labels(df, horizon=horizon)
    for c in ("y_barrier", "y_ret", "y_meta"):
        if c in lab.columns:
            frame[c] = lab[c].reindex(frame.index)
    if "t_exit" in lab.columns:
        frame["t_exit"] = lab["t_exit"].reindex(frame.index)

    # PIT fundamentals + decision-time-close multiples (identical code path as the panel).
    prices = {ticker: df["Close"]}
    frame = attach_pit_fundamentals(frame.drop(columns=["signal_close"], errors="ignore"))
    frame = attach_signal_close(prices, frame)

    # Phase-4 normalization columns; series_cache reuses the already-fetched bars.
    frame = _compute_norm_cols(frame, series_cache={ticker: df})

    # rb_*/vix relative features on an AVGO-local cache (never touches frozen phase-5 caches).
    rel_cache = ROOT / ".agents" / "cache" / f"{ticker.lower()}_rel_features.pkl"
    frame = build_rel_features(frame, force_rebuild=True, sector_bench_extra=extra,
                               cache_path=rel_cache)
    return frame, {"bars": len(df), "n_signals": len(frame)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", default="AVGO")
    ap.add_argument("--sector", default="semis_hw_ext")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--no-bench-refresh", action="store_true")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args(argv)

    from src.signals.ev_bands import EVBandSignal

    tk = args.ticker.upper()
    frame, info = build_feature_frame(tk, args.sector, horizon=args.horizon,
                                      force_bench_refresh=not args.no_bench_refresh)

    model = EVBandSignal.load(MODEL_PATH)
    missing = [c for c in model.feature_cols if c not in frame.columns]
    if missing:
        raise SystemExit(f"feature contract violated — columns absent from fresh frame: {missing}")

    pred = model.predict_frame(frame[model.feature_cols])
    out = frame.join(pred)

    pkl_path = ROOT / ".agents" / "cache" / f"{tk.lower()}_feature_frame.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump({"frame": out, "ticker": tk, "model": MODEL_PATH.name}, f)

    csv_path = Path(args.out_csv) if args.out_csv else ROOT / "data" / "models" / f"{tk.lower()}_scored_signals.csv"
    show_cols = ["Close"] if "Close" in out.columns else []
    keep = ([c for c in ("z_20", "rsi_14", "vol_20", "signal_close", "y_barrier", "y_ret", "t_exit")
             if c in out.columns] + list(show_cols)
            + ["score_raw", "ev_calibrated_pct", "pct_rank", "band", "action", "in_train_score_range"])
    csv_out = out[[c for c in keep if c in out.columns]]
    csv_out.index.name = "signal_date"
    csv_out.to_csv(csv_path)

    labeled = out["y_barrier"].notna().sum() if "y_barrier" in out else 0
    print(f"[done] {tk}: scored {len(out)} candidate rows ({labeled} with resolved labels) -> {pkl_path}")
    print(f"[csv ] {csv_path}")
    tail = out.sort_index().tail(8)
    cols = [c for c in ("score_raw", "ev_calibrated_pct", "pct_rank", "band", "action") if c in tail.columns]
    print("\nMost recent candidates:")
    print(tail[cols].to_string(float_format=lambda v: f"{v:+.3f}" if abs(v) < 10 else f"{v:.1f}"))
    n_enter = int((out["band"] == "ENTER").sum()) if "band" in out else 0
    print(f"\nBand counts: {out['band'].value_counts().to_dict()} | ENTER rows: {n_enter}/{len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())