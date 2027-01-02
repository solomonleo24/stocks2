"""Out-of-sample backtest for committed sector direct-EV heads.

Protocol alignment (ticker-intake skill / train_sector_head.py):
  * TRAIN = signal_date < 2024-01-01 (exit-purged) — the committed artifact is
    loaded AS-IS from src/signals/models/, so we audit exactly what is deployed.
  * TEST  = signal_date >= 2024-01-01, scored only. Fire rule of record:
    predicted net EV > 0. An ALL-CANDIDATES take-every-signal variant is also
    reported for context.

Overlap-honest portfolio accounting:
  Each fired trade carries entry (signal_date) and exit (t_exit) with a NET
  y_ret already inclusive of costs. Its return is spread evenly (compounded)
  across its actual holding days; on each grid day every open position gets a
  fixed capital slot of 1/S where S = peak concurrent fired positions in the
  window (idle slots earn 0% -> honest cash drag). The book compounds daily;
  Sharpe/CAGR/MDD come off that equity curve (rf = 0). Trade-level stats are
  reported separately and carry no capacity assumption at all.

Usage::

    python scripts/backtest_sector_oos.py --sector financials \
        [--tracks momentum reversion] [--out-json path.json]
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "src" / "signals" / "models"
BUILD_CACHE = ROOT / "data" / "models" / "setup_datasets" / "sector_builds"
TEST_START = pd.Timestamp("2024-01-01")
MODELS_DIR_RUNTIME: Path = MODELS_DIR       # overridable via --models-dir (experiment artifacts)
REGISTRY_PATH_RUNTIME: Path = MODELS_DIR / "registry.json"
TRADING_DAYS = 252


def _naive(s):
    """Stored bars carry exchange tz; boundary math wants naive days."""
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(s)))
    return d.tz_localize(None) if getattr(d, "tz", None) is not None else d


def load_payload(sector: str, track: str, theta: float) -> dict:
    blob = pickle.load(open(BUILD_CACHE / f"{sector}_{track}_s{theta:g}.pkl", "rb"))
    return blob["payload"]


def load_artifact(registry_row: dict) -> tuple:
    p = MODELS_DIR_RUNTIME / registry_row["artifact"]
    with open(p, "rb") as f:
        art = pickle.load(f)
    return art["_backend_obj"], (art["_med_"], art["_mu_"], art["_sd_"]), art["feature_cols"]


def prep_apply(arr: np.ndarray, stats) -> np.ndarray:
    med, mu, sd = stats
    filled = np.where(np.isfinite(arr), arr.astype(float), med)
    return (filled - mu) / sd


def trade_level_stats(rets: np.ndarray) -> dict:
    r = rets * 100.0
    n = len(r)
    wins = r[r > 0]
    losses = r[r <= 0]
    t_stat = float(r.mean() / (r.std(ddof=1) / math.sqrt(n))) if n > 1 and r.std() > 0 else None
    return {
        "n_trades": int(n),
        "win_rate_pct": round(float((r > 0).mean()) * 100, 1) if n else None,
        "avg_net_ret_pct": round(float(r.mean()), 3) if n else None,
        "median_net_ret_pct": round(float(np.median(r)), 3) if n else None,
        "std_net_ret_pct": round(float(r.std(ddof=1)), 2) if n > 1 else None,
        "avg_win_pct": round(float(wins.mean()), 2) if len(wins) else None,
        "avg_loss_pct": round(float(losses.mean()), 2) if len(losses) else None,
        "worst_trade_pct": round(float(r.min()), 2) if n else None,
        "best_trade_pct": round(float(r.max()), 2) if n else None,
        "t_stat_per_trade": round(t_stat, 2) if t_stat is not None else None,
    }


def book_curve(dates_in: np.ndarray, dates_out: np.ndarray, rets: np.ndarray,
               grid: pd.DatetimeIndex, slots: int | None = None):
    """Overlap-honest daily book returns; idle slots are cash (0%).

    Entry/exit map onto the nearest-or-later grid day via searchsorted (exit
    bars may fall between signal-grid rows or past its last date).
    Returns ``(daily_returns ndarray, equity ndarray, S_used)``.
    """
    if len(rets) == 0:
        return np.zeros(0), np.array([1.0]), 1
    gvals = grid.values
    def _map(ts):
        j = int(np.searchsorted(gvals, np.datetime64(pd.Timestamp(ts))))
        return min(j, len(grid) - 1)
    # holding days per trade on the trading-day grid (entry-exclusive .. exit-inclusive)
    open_at = [_map(d) for d in _naive(dates_in)]
    close_at = [_map(d) for d in _naive(dates_out)]
    close_at = [max(c, o + 1) for c, o in zip(close_at, open_at)]
    # peak concurrency -> slot count (cash-drag honest sizing at full deployment)
    events = np.zeros(len(grid) + 2)
    for o, c in zip(open_at, close_at):
        events[o] += 1
        events[c] -= 1
    conc = np.cumsum(events[1 : len(grid) + 1])
    S = int(slots or max(conc.max(), 1))
    daily = np.zeros(len(grid))
    for r, o, c in zip(rets, open_at, close_at):
        hold = c - o                      # trading days the position is held
        rd = (1.0 + float(r)) ** (1.0 / hold) - 1.0   # even-compound spread
        daily[o:c] += rd                  # slots fixed: contribution independent of occupancy
    daily /= S                            # per-slot capitalization; idle capacity earns nothing
    equity = np.concatenate([[1.0], np.cumprod(1.0 + daily)])
    return daily, equity, S


def curve_stats(daily: np.ndarray, equity: np.ndarray, grid: pd.DatetimeIndex) -> dict:
    # keeps ALL calendar days incl. idle cash days (honest cash drag)
    if len(daily) < 3:
        return {}
    mean, std = float(daily.mean()), float(daily.std(ddof=1))
    sharpe = mean / std * math.sqrt(TRADING_DAYS) if std > 0 else None
    peak = np.maximum.accumulate(equity)
    mdd = float(((peak - equity) / peak).max())
    span_days = (grid[-1] - grid[0]).days or 1
    total_ret = float(equity[-1] - 1.0)
    cagr = float(equity[-1] ** (365.0 / span_days) - 1.0)
    downside = daily[daily < 0]
    sortino = (mean / float(downside.std(ddof=1)) * math.sqrt(TRADING_DAYS)
               if len(downside) > 2 and downside.std() > 0 else None)
    return {
        "sharpe_annualized": round(sharpe, 3) if sharpe is not None else None,
        "sortino_annualized": round(sortino, 3) if sortino is not None else None,
        "cagr_pct": round(cagr * 100, 2),
        "total_return_pct": round(total_ret * 100, 2),
        "max_drawdown_pct": round(mdd * 100, 2),
        "best_day_pct": round(float(daily.max()) * 100, 2),
        "worst_day_pct": round(float(daily.min()) * 100, 2),
        "n_grid_days": int(len(grid)),
        "window": f"{str(grid[0])[:10]} -> {str(grid[-1])[:10]}",
    }


def bh_stats(etf_close: pd.Series, grid: pd.DatetimeIndex) -> dict:
    s = etf_close.reindex(grid).ffill().dropna()
    if len(s) < 3:
        return {}
    rets = np.asarray(s.pct_change().dropna(), float)
    eq = np.concatenate([[float(s.iloc[0])], np.asarray(s)[1:]])
    daily = np.asarray(eq / np.concatenate([[eq[0]], eq[:-1]]) - 1.0)[1:]
    mean, std = float(rets.mean()), float(rets.std(ddof=1))
    sharpe = mean / std * math.sqrt(TRADING_DAYS) if std > 0 else None
    equity = eq / eq[0]
    peak = np.maximum.accumulate(equity)
    mdd = float(((peak - equity) / peak).max())
    span = (grid[-1] - grid[0]).days or 1
    return {"sharpe_annualized": round(sharpe, 3), "cagr_pct": round((equity[-1] ** (365 / span) - 1) * 100, 2),
            "total_return_pct": round(float(equity[-1] - 1) * 100, 2), "max_drawdown_pct": round(mdd * 100, 2)}


def backtest_track(sector: str, track: str, theta: float, registry_row: dict,
                   xlf_close: pd.Series) -> dict:
    p = load_payload(sector, track, theta)
    model, stats, feats = load_artifact(registry_row)

    X, y = p["X"], p["y"]
    sig_dates = _naive(X["signal_date"].to_numpy())
    exit_dates = _naive(y["t_exit"].to_numpy()) if "t_exit" in y else None
    is_te = sig_dates >= np.datetime64(TEST_START)
    pred = np.asarray(model.predict(prep_apply(X.iloc[np.flatnonzero(is_te)][feats].to_numpy(np.float64), stats)), float)

    out: dict = {"track": track, "theta_sigma": theta, "head": registry_row.get("head")}
    # trading-day calendar from benchmark closes across the whole test window
    lo, hi = np.datetime64(TEST_START), max(np.nanmax(exit_dates) if exit_dates is not None else sig_dates.max(),
                                            sig_dates[is_te].max())
    bench_naive = _naive(xlf_close.index.to_numpy())
    cal = pd.DatetimeIndex(bench_naive[(bench_naive >= lo) & (bench_naive <= hi)])
    for variant, mask_fire in (("fire_rule", pred > 0), ("all_candidates", np.ones(len(pred), bool))):
        ix = np.flatnonzero(is_te)[mask_fire]
        rets = np.asarray(y["y_ret"].to_numpy(float))[ix]
        tin, tout = sig_dates[ix], (exit_dates[ix] if exit_dates is not None else sig_dates[ix])
        # calendar spans the whole test window so idle days count as cash drag
        grid = cal
        daily, equity, S = book_curve(tin, tout, rets, grid)
        hold_days = [int(round((pd.Timestamp(b) - pd.Timestamp(a)).days / 1.39)) for a, b in zip(tin, tout)]
        res = {
            "fired_pct_of_candidates": round(float(mask_fire.mean()) * 100, 1),
            "slots_used": S,
            **trade_level_stats(rets),
            **curve_stats(daily, equity, grid),
            "avg_hold_calendar_days": int(np.median(hold_days)) if hold_days else None,
            "by_year": {},
        }
        df_yr = pd.DataFrame({"yr": pd.to_datetime(pd.Series(tin)).dt.year, "ret": rets})
        for yr, g in df_yr.groupby("yr"):
            res["by_year"][str(int(yr))] = {"n": int(len(g)), "win_rate_pct": round(float((g.ret > 0).mean() * 100), 1),
                                            "avg_ret_pct": round(float(g.ret.mean()) * 100, 2)}
        out[variant] = res

    # XLF buy & hold over the same window (same trading-day calendar)
    out["xlf_buyhold"] = bh_stats(xlf_close, cal)
    return out


def main(argv=None):
    global TEST_START, MODELS_DIR_RUNTIME, REGISTRY_PATH_RUNTIME
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sector", default="financials")
    ap.add_argument("--tracks", nargs="+", choices=["momentum", "reversion"], default=["momentum", "reversion"])
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--test-start", default=str(TEST_START.date()),
                    help="first TEST signal_date YYYY-MM-DD (default: protocol of record 2024-01-01); "
                         "experiments scoring train<=2020 models pass 2020-01-01")
    ap.add_argument("--models-dir", default=str(MODELS_DIR),
                    help="directory holding the artifacts named in --registry-json rows")
    ap.add_argument("--registry-json", default=str(REGISTRY_PATH_RUNTIME),
                    help="registry file to read sector/universe/tracks from (defaults to committed registry)")
    args = ap.parse_args(argv)

    TEST_START = pd.Timestamp(args.test_start)
    MODELS_DIR_RUNTIME = Path(args.models_dir)
    REGISTRY_PATH_RUNTIME = Path(args.registry_json)
    print(f"[cfg  ] test_start={TEST_START.date()} models_dir={MODELS_DIR_RUNTIME} registry={REGISTRY_PATH_RUNTIME}")

    registry = json.loads(REGISTRY_PATH_RUNTIME.read_text())["sectors"][args.sector]
    from scripts.train_sector_head import benchmark_close
    bench = benchmark_close(registry["benchmark_etf"])
    train_cut = str(TEST_START.date())

    summary = {"sector": args.sector, "benchmark_etf": registry["benchmark_etf"],
               "train_cut": train_cut, "universe_n": len(registry["universe"]),
               "note": f"artifact loaded as-is; trained with cut {train_cut}; TEST scored only. "
                       "Sharpe = daily book returns incl. cash drag on idle slots, rf=0, x√252.",
               "tracks": {}}
    for track in args.tracks:
        theta = 1.0 if track == "momentum" else 1.5
        row = registry["tracks"][track]
        print(f"\n=== {args.sector}.{track} (s{theta:g}, {row['head']}) ===")
        res = backtest_track(args.sector, track, theta, row, bench)
        summary["tracks"][track] = res
        for variant in ("fire_rule", "all_candidates"):
            r = res[variant]
            tl = {k: v for k, v in r.items() if k.endswith("_pct") or k in
                  ("n_trades", "win_rate_pct", "t_stat_per_trade", "sharpe_annualized", "slots_used")}
            print(f"[{variant}] n={r['n_trades']} win={r['win_rate_pct']}% avgEV={r['avg_net_ret_pct']}% "
                  f"| book Sharpe={r.get('sharpe_annualized')} CAGR={r.get('cagr_pct')}% MDD={r.get('max_drawdown_pct')}% "
                  f"| S={r['slots_used']} fired={r['fired_pct_of_candidates']}%")
    bh = next(iter(summary["tracks"].values()))["xlf_buyhold"]
    print(f"\n[XLF B&H same window] sharpe={bh.get('sharpe_annualized')} cagr={bh.get('cagr_pct')}% mdd={bh.get('max_drawdown_pct')}%")

    out_p = Path(args.out_json) if args.out_json else (
        MODELS_DIR_RUNTIME / f"oos_backtest_{args.sector}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json")
    out_p.write_text(json.dumps(summary, indent=1, default=str))
    print(f"[saved] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())