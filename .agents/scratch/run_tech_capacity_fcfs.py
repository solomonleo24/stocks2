"""Honest FCFS capacity-floor table for tech heads — TEST>=2024 fire-rule trades.

Real slot-farm semantics: entries arriving while all C slots are occupied are SKIPPED
(first-come-first-served by signal date); open slots earn 0% (cash drag). Book compounds daily.
Trade stats reported both for fired candidates (signal quality) and filled trades (what you'd earn).
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from scripts.backtest_sector_oos import (MODELS_DIR, TEST_START, TRADING_DAYS, _naive, load_payload,
                                         load_artifact, prep_apply, trade_level_stats)
from scripts.train_sector_head import benchmark_close

registry = json.loads((MODELS_DIR / "registry.json").read_text())["sectors"]["tech"]
bench = benchmark_close(registry["benchmark_etf"])  # XLK


def fcfs_book(tin, tout, rets, cal, slots):
    """Return (daily_returns, equity, n_filled, util_mean, peak_used)."""
    gvals = cal.values
    def mp(ts):
        j = int(np.searchsorted(gvals, np.datetime64(pd.Timestamp(ts))))
        return min(j, len(cal) - 1)
    opens = [mp(d) for d in tin]
    closes = [max(mp(d), o + 1) for o, d in zip(opens, tout)]
    order = sorted(range(len(rets)), key=lambda i: (opens[i], -rets[i]))  # ties: bigger EV first
    events_add = [[] for _ in range(len(cal))]   # per day: list of daily-r contributions
    free_at = []                                 # slot release schedule
    filled = np.zeros(len(rets), bool)
    slot_free = [0] * slots                      # day each slot becomes free
    chosen = []
    for i in order:
        cand_slot = next((k for k in range(slots) if slot_free[k] <= opens[i]), None)
        if cand_slot is None:
            continue
        filled[i] = True
        slot_free[cand_slot] = closes[i]
        rd = (1.0 + float(rets[i])) ** (1.0 / (closes[i] - opens[i])) - 1.0
        chosen.append((opens[i], closes[i], rd))
    n_filled = int(filled.sum())
    daily = np.zeros(len(cal))
    active = np.zeros(len(cal))
    for o, c, rd in chosen:
        daily[o:c] += rd / slots
        active[o:c] += 1.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + daily)])
    util = float(active.mean() / max(slots, 1))
    return daily, equity, n_filled, util


out = {"sector": "tech", "method": "FCFS slot farm; overflow entries skipped; idle slots = cash 0%"}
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
    bn = _naive(bench.index.to_numpy())
    cal = pd.DatetimeIndex(bn[(bn >= lo) & (bn <= hi)])

    tl_all = trade_level_stats(rets)
    print(f"\n=== tech.{track} (s{theta:g}, {row['head']}) === fired n={tl_all['n_trades']} "
          f"win={tl_all['win_rate_pct']}% avgEV={tl_all['avg_net_ret_pct']}% t={tl_all['t_stat_per_trade']}")
    rows = {}
    for C in (20, 15, 10, 5):
        daily, equity, nf, util = fcfs_book(tin, tout, rets, cal, C)
        # recompute trade stats on FILLED trades only
        mean_, std_ = float(daily.mean()), float(daily.std(ddof=1))
        sharpe = mean_ / std_ * math.sqrt(TRADING_DAYS) if std_ > 0 else None
        eq_end = float(equity[-1])
        span_days = (cal[-1] - cal[0]).days or 1
        cagr = eq_end ** (365.0 / span_days) - 1.0
        peak = np.maximum.accumulate(equity)
        mdd = float(((peak - equity) / peak).max())
        downside = daily[daily < 0]
        sortino = mean_ / float(downside.std(ddof=1)) * math.sqrt(TRADING_DAYS) if len(downside) > 2 and downside.std() > 0 else None
        rows[C] = {"n_filled": nf, "util_pct": round(util * 100, 1),
                   "sharpe": round(sharpe, 2) if sharpe else None,
                   "sortino": round(sortino, 2) if sortino else None,
                   "cagr_pct": round(cagr * 100, 2), "mdd_pct": round(mdd * 100, 2),
                   "total_ret_pct": round((eq_end - 1) * 100, 2)}
        print(f"C={C:>2}: filled={nf:>3}/{len(rets)} util={util*100:4.1f}% Sharpe={rows[C]['sharpe']} "
              f"Sortino={rows[C]['sortino']} CAGR={rows[C]['cagr_pct']}% MDD={rows[C]['mdd_pct']}% total={rows[C]['total_ret_pct']}%")
    out[track] = {"head": row["head"], "fired_trade_stats": tl_all, "books_by_capacity": rows}

Path(".agents/scratch/oos_backtest_tech_fcfs.json").write_text(json.dumps(out, indent=2))
print("\nsaved -> .agents/scratch/oos_backtest_tech_fcfs.json")
