"""TEST-era capacity-floor table for tech sector heads (ad-hoc, mirrors check_oos_math pattern).

Rebuilds each track's fire-rule trade list exactly like scripts/backtest_sector_oos.backtest_track,
then re-scores the SAME trades on the XLK trading calendar with capped concurrent slots C.
Trade-level stats are capacity-independent; book curves get honest idle-cash drag per slot cap.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from scripts.backtest_sector_oos import (MODELS_DIR, TEST_START, _naive, load_payload,
                                         load_artifact, prep_apply, book_curve, curve_stats,
                                         trade_level_stats)
from scripts.train_sector_head import benchmark_close

registry = json.loads((MODELS_DIR / "registry.json").read_text())["sectors"]["tech"]
bench = benchmark_close(registry["benchmark_etf"])  # XLK closes

out = {"sector": "tech", "note": "fire-rule TEST>=2024 trades; same trades re-scored at slot caps C"}
for track in ("momentum", "reversion"):
    theta = 1.0 if track == "momentum" else 1.5
    row = registry["tracks"][track]
    p = load_payload("tech", track, theta)
    model, stats, feats = load_artifact(row)
    X, y = p["X"], p["y"]
    sig_dates = _naive(X["signal_date"].to_numpy())
    exit_dates = _naive(y["t_exit"].to_numpy())
    is_te = sig_dates >= np.datetime64(TEST_START)
    pred = np.asarray(model.predict(prep_apply(X.iloc[np.flatnonzero(is_te)][feats].to_numpy(np.float64), stats)), float)
    ix = np.flatnonzero(is_te)[pred > 0]
    rets = np.asarray(y["y_ret"].to_numpy(float))[ix]
    tin, tout = sig_dates[ix], exit_dates[ix]
    lo, hi = TEST_START, max(np.nanmax(exit_dates), sig_dates[is_te].max())
    bench_naive = _naive(bench.index.to_numpy())
    cal = pd.DatetimeIndex(bench_naive[(bench_naive >= lo) & (bench_naive <= hi)])

    # full-capacity slots for reference
    _, _, S_full = book_curve(tin, tout, rets, cal)
    tl = trade_level_stats(rets)
    print(f"\n=== tech.{track} (s{theta:g}, {row['head']}) ===")
    print(f"TEST trades n={tl['n_trades']} win={tl['win_rate_pct']}% avgEV={tl['avg_net_ret_pct']}% "
          f"t={tl['t_stat_per_trade']} worst={tl['worst_trade_pct']}%")
    rows = {}
    for C in sorted({S_full, 20, 15, 10, 5}):
        daily, equity, S = book_curve(tin, tout, rets, cal, slots=C)
        cs = curve_stats(daily, equity, cal)
        rows[C] = {"slots": S, **cs}
        print(f"C={C:>3}: Sharpe={cs.get('sharpe_annualized')} Sortino={cs.get('sortino_annualized')} "
              f"CAGR={cs.get('cagr_pct')}% MDD={cs.get('max_drawdown_pct')}% total={cs.get('total_return_pct')}%")
    out[track] = {"head": row["head"], "trade_level": tl, "books_by_capacity": rows}

# XLK buy & hold same window (reference from harness bh path re-implemented inline via its function)
from scripts.backtest_sector_oos import bh_stats
lo, hi = TEST_START, bench.index.max()
bench_naive = _naive(bench.index.to_numpy())
cal = pd.DatetimeIndex(bench_naive[(bench_naive >= lo)])
out["xlk_buyhold"] = bh_stats(bench, cal)
print("\n[XLK B&H same window]", out["xlk_buyhold"])

Path(".agents/scratch/oos_backtest_tech_capacity.json").write_text(json.dumps(out, indent=2))
print("\nsaved -> .agents/scratch/oos_backtest_tech_capacity.json")
