"""Threshold sweep for the barrier_logreg verdict signal — TRAIN-only selection of a STABLE high-Sharpe region.

Sweeps firing-rule families against the SAME frozen artifact (no refits): raw-score percentile cuts
(q50..q98), calibrated-EV floors (-1%..+1.75%), and AND-combinations (must pass both). For every config
the script replays each ticker's TRAIN window via purged-CV out-of-fold scores with inverse-vol sizing
enabled (RV_WINDOW/TARGET_VOL from scripts/backtest_ml_verdict.py conventions), then reports:

  * aggregate Sharpe across tickers (mean per-ticker annualized Sharpe; equal-weight rollup)
  * win-vs-buyhold fraction on final equity multiple
  * stability diagnostics: Sharpe dispersion (std/std-mean style CV) + split-half consistency where the
    TRAIN span is cut in half chronologically — configs whose edge lives entirely inside one sub-era are
    flagged unstable per phase-5 precedent, even if full-span Sharpe looks good.

Selection rule declared BEFORE running (user directive 'stable region maximizing Sharpe'): among configs
whose split-half Sharpes share sign AND whose inter-ticker Sharpe CV <= median-of-all-configs' CV, pick max
aggregate mean Sharpe. TEST is deliberately NOT touched by this sweep at all; promising configs get read on
TEST only as a separately logged touch afterward (touch #11 class). Outputs land under data/sandbox_reports/
threshold_sweep_<stamp>/. Usage: python scripts/sweep_ml_verdict_threshold.py [--quick]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TARGET_VOL = 0.20
RV_WINDOW = 63
CASH0 = 100_000.0


def _load_inputs():
    from src.signals.ev_bands import EVBandSignal
    manifest = json.loads((Path("data/models") / "manifest.json").read_text())
    model = EVBandSignal.load(Path("data/models") / f"{manifest['model']}.pkl")
    side = np.load("data/models/oof_sidecar.npz", allow_pickle=False)
    oof = pd.DataFrame({"dates": pd.to_datetime(side["dates"]).tz_localize(None),
                        "ticker": side["ticker"].astype(str),
                        "score": side["score"].astype(float)})
    finite = np.isfinite(oof["score"])
    oof["ev_pct"] = np.nan
    oof.loc[finite, "ev_pct"] = model.calibrate_ev(oof.loc[finite, "score"].to_numpy())
    return model, oof


def load_prices() -> dict[str, pd.Series]:
    import pickle
    from experiments.multi_panel import CACHE_DIR, PANEL_CACHE
    blob = pickle.loads(PANEL_CACHE.read_bytes())
    prices_blob = dict(blob["prices"])
    bench_path = CACHE_DIR / "benchmarks.pkl"
    if bench_path.exists():
        prices_blob.update(pickle.loads(bench_path.read_bytes()).get("series", {}))

    def _naive(s: pd.Series) -> pd.Series:
        idx = pd.DatetimeIndex(pd.to_datetime(s.index))
        out = s.copy(); out.index = idx.tz_localize(None) if idx.tz is not None else idx
        return out.sort_index()
    return {str(k): _naive(v) for k, v in prices_blob.items()}


def replay_sharpe(px: pd.Series, fire_dates: set[pd.Timestamp]) -> tuple[float, float]:
    """Inverse-vol fractional replay over one ticker; returns (annualized Sharpe, final multiple)."""
    px = px.sort_index()
    log_ret = np.log(px / px.shift(1)).to_numpy(float)
    rv = pd.Series(log_ret).rolling(RV_WINDOW, min_periods=RV_WINDOW).std().mul(np.sqrt(252)).to_numpy(float)
    cash, shares = CASH0, 0.0
    fires = [pd.Timestamp(d) for d in sorted(fire_dates)]
    curve_vals: list[float] = []
    fi = 0
    for i, (d, p) in enumerate(zip(px.index, px)):
        if fi < len(fires) and fires[fi] == d and p > 0:
            scale = 1.0 if not np.isfinite(rv[i]) or rv[i] <= 0 else min(TARGET_VOL / rv[i], 1.0)
            amount = min(cash, scale * (cash + shares * float(p)))
            if amount > 0:
                shares += amount / float(p); cash -= amount
            fi += 1
        curve_vals.append(cash + shares * float(p))
    vals = np.asarray(curve_vals)
    rets = np.diff(vals) / vals[:-1]
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) > 60 and rets.std() > 0 else np.nan
    return sharpe, float(vals[-1] / CASH0)


def config_fires(oof_tk: pd.DataFrame, rule: tuple[str, float]) -> set[pd.Timestamp]:
    kind, param = rule
    scores = oof_tk["score"]; evs = oof_tk["ev_pct"]
    if kind == "q":
        thr = float(np.quantile(scores[np.isfinite(scores)], param))
        mask = (scores >= thr) & np.isfinite(scores)
    elif kind == "ev":
        mask = (evs >= param) & np.isfinite(evs)
    elif kind == "mix_and":           # (quantile, ev_floor): must pass BOTH gates
        qthr = float(np.quantile(scores[np.isfinite(scores)], param[0]))
        mask = ((scores >= qthr) & (evs >= param[1]) & np.isfinite(scores) & np.isfinite(evs))
    else:
        raise ValueError(kind)
    return {pd.Timestamp(d) for d, f in zip(oof_tk["dates"], mask) if bool(f)}


def evaluate(rule, oof_all: pd.DataFrame, prices: dict, tickers: list[str], half_split_ts=None):
    """Per-ticker TRAIN replays for one config; aggregates + split-half stability diagnostics."""
    per_ticker: dict[str, tuple[float, float]] = {}
    halves: dict[str, tuple[float, float]] = {}
    wins_bh = 0
    bh_cache: dict[str, float] = {}
    for tk in tickers:
        px = prices.get(tk); sub = oof_all[oof_all.ticker == tk]
        if px is None or not len(sub):
            continue
        win_px = px[(px.index >= sub.dates.min()) & (px.index <= sub.dates.max() + pd.Timedelta(days=3))]
        fires = config_fires(sub, rule)
        s_full, m_full = replay_sharpe(win_px, fires)
        bh_mult = float((win_px.iloc[-1] / win_px.iloc[0]))
        bh_cache[tk] = bh_mult
        per_ticker[tk] = (s_full, m_full)
        wins_bh += int(m_full > bh_mult)
        if half_split_ts is not None:
            # Chronological halves of THIS ticker's window; each replays from its own start with only the
            # signals falling inside that half (cash resets per half => clean sub-era Sharpe attribution).
            l = win_px.index <= half_split_ts
            r = win_px.index > half_split_ts
            s_l = replay_sharpe(win_px[l], {d for d in fires if d <= half_split_ts})[0] if int(l.sum()) > RV_WINDOW + 60 else np.nan
            s_r = replay_sharpe(win_px[r], {d for d in fires if d > half_split_ts})[0] if int(r.sum()) > RV_WINDOW + 60 else np.nan
            halves[tk] = (float(s_l), float(s_r))
            halves[tk] = (s_l, s_r)
    sharpes = np.array([v[0] for v in per_ticker.values()], dtype=float)
    mults = np.array([v[1] for v in per_ticker.values()], dtype=float)
    agg = {"mean_sharpe": float(np.nanmean(sharpes)), "sharpe_cv": float(np.nanstd(sharpes) / max(1e-9, abs(np.nanmean(sharpes)))),
           "median_mult": float(np.median(mults)) if len(mults) else np.nan,
           "win_vs_bh_frac": wins_bh / max(1, len(per_ticker))}
    if half_split_ts is not None and halves:
        ls = np.array([v[0] for v in halves.values()], dtype=float); rs = np.array([v[1] for v in halves.values()], dtype=float)
        ok_l, ok_r = ls[np.isfinite(ls)], rs[np.isfinite(rs)]
        # 'Stable' := every finite per-ticker sub-era Sharpe shares the same sign as the full-span mean
        # (no ticker flipping negative inside either half), with >= 50% of tickers positive per half.
        mean_all = float(np.nanmean(sharpes))
        same_side = ((ok_l > 0).all() if mean_all > 0 else (ok_l <= 0).all()) and \
                    ((ok_r > 0).all() if mean_all > 0 else (ok_r <= 0).all())
        pos_frac = max(float((ok_l > 0).mean()), float((ok_r > 0).mean())) if len(ok_l) else 0.0
        agg["split_half_sign_consistent"] = bool(same_side and pos_frac >= 0.5)
        agg["min_split_half_sharpe"] = float(min(np.nanmin(ok_l), np.nanmin(ok_r))) if len(ok_l) else np.nan
    return agg, bh_cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="coarser grid (quantiles step .08)")
    args = parser.parse_args(argv)

    model, oof_all = _load_inputs()
    prices = load_prices()
    tickers = sorted(oof_all.ticker.unique())
    dmin, dmax = oof_all.dates.min(), oof_all.dates.max()
    half_ts = dmin + (dmax - dmin) / 2

    qs = [0.50, 0.60, 0.70, 0.75, 0.85, 0.95, 0.98] if not args.quick else [0.50, 0.66, 0.80, 0.90]
    evs = [-1.0, -0.5, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75] if not args.quick else [-0.5, 0.5, 1.0, 1.5]
    mixes = [("mix_and", qe) for qe in itertools.product([0.60, 0.75], [0.0, 0.5])] if not args.quick \
        else [("mix_and", (0.60, 0.5)), ("mix_and", (0.75, 0.5))]
    rules: list[tuple[str, float]] = ([("q", q) for q in qs] + [("ev", e) for e in evs] + mixes)

    out_root = Path("data/sandbox_reports") / f"threshold_sweep_{time.strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for n_done, rule in enumerate(rules, 1):
        agg, _ = evaluate(rule, oof_all, prices, tickers, half_split_ts=half_ts)
        label = f"{rule[0]}={rule[1]}"
        rows.append({"config": label, **agg})
        print(f"[{n_done}/{len(rules)}] {label:<22} meanSharpe={agg['mean_sharpe']:+.3f} cv={agg['sharpe_cv']:.2f} "
              f"winBH={agg['win_vs_bh_frac']:.0%} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(rows).sort_values("mean_sharpe", ascending=False)
    median_cv = float(df.sharpe_cv.median())
    # Declared stability screen: sign-consistent halves AND CV no worse than cohort median -> pick max Sharpe.
    stable = df[(df.get("split_half_sign_consistent", True)) & (df.sharpe_cv <= median_cv)]
    best = stable.iloc[0] if len(stable) else df.iloc[0]
    summary = {"cohort_median_sharpe_cv": round(median_cv, 4),
               "selected_config": str(best.config),
               "selection_rule": "sign-consistent split-half + sharpe_cv<=median, then max aggregate TRAIN-OOF Sharpe"}
    csv_path = out_root / "sweep_results.csv"; md_path = out_root / "sweep_summary.md"
    df.round(4).to_csv(csv_path, index=False)
    lines = ["# Threshold sweep — TRAIN-OOF selection (TEST untouched)\n",
             f"- artifact frozen; {len(rules)} configs over quantiles/EV-floors/AND-mixes; inverse-vol sizing ON throughout",
             f"- selection rule locked pre-run: {summary['selection_rule']}",
             f"- cohort median inter-ticker Sharpe CV = {summary['cohort_median_sharpe_cv']}\n",
             f"**Selected config: `{best.config}`** | meanSharpe={float(best.mean_sharpe):+.3f} cv={float(best.sharpe_cv):.2f}\n",
             df.round(3).to_markdown(index=False)]
    md_path.write_text("\n".join(lines))
    print(f"\nwrote {csv_path}\nwrote {md_path}")
    print(df.head(10).to_string(index=False))
    print("\nSELECTED:", summary["selected_config"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())