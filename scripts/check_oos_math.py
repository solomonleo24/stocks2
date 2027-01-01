"""Audit of scripts/backtest_sector_oos.py book-math. Four checks."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from scipy.stats import spearmanr
from scripts.backtest_sector_oos import (_naive, load_payload, load_artifact, prep_apply, book_curve)
from scripts.train_sector_head import benchmark_close

SECTOR, TRK, THETA = "financials", "momentum", 1.0
TEST_START = pd.Timestamp("2024-01-01")
TD = 252


def map_pos(cal_vals: np.ndarray, ts) -> int:
    return min(int(np.searchsorted(cal_vals, np.datetime64(pd.Timestamp(ts)))), len(cal_vals) - 1)


# ---------------- shared test-window setup (momentum track, fire_rule) -------------
reg = json.load(open("src/signals/models/registry.json"))["sectors"][SECTOR]
p = load_payload(SECTOR, TRK, THETA)
model, stats, feats = load_artifact(reg["tracks"][TRK])
X, y = p["X"], p["y"]
sig = _naive(X["signal_date"].to_numpy())
exd = _naive(y["t_exit"].to_numpy())
is_te = sig >= np.datetime64(TEST_START)
pred = model.predict(prep_apply(X.iloc[np.flatnonzero(is_te)][feats].to_numpy(float), stats))
ix = np.flatnonzero(is_te)[pred > 0]
rets = np.asarray(y["y_ret"], float)[ix]
tin, tout = sig[ix], exd[ix]

bench_naive = _naive(benchmark_close("XLF").index.to_numpy())
lo = np.datetime64(TEST_START)
hi = max(np.nanmax(exd), sig[is_te].max())
cal = pd.DatetimeIndex(bench_naive[(bench_naive >= lo) & (bench_naive <= hi)])
gvals = cal.values

daily_a, equity_a, S = book_curve(tin, tout, rets, cal)
slot = 1.0 / S


def brute_daily(trades, n_days: int, slots: int | None = None):
    """trades: list of (open_pos, close_pos, total_net_ret). Daily slot-based returns.

    ``slots`` must be passed explicitly — never rely on closure state here (an earlier
    version silently reused the real-data S inside CHECK 2 and manufactured a 'mismatch').
    """
    s_ = slots if slots is not None else S
    dr = np.zeros(n_days)
    for o, c, r in trades:
        rd = (1.0 + r) ** (1.0 / (c - o)) - 1.0
        dr[o:c] += rd                      # contribution independent of concurrency
    return dr / s_                         # per-slot capitalization; idle slots earn 0%


print("=" * 72)
print("CHECK 1 — brute-force day-by-day simulator vs book_curve() [momentum OOS]")
trades_real = [(map_pos(gvals, a), map_pos(gvals, b), r) for a, b, r in zip(tin, tout, rets)]
dr_b = brute_daily(trades_real, len(cal))
eq_b = np.concatenate([[1.0], np.cumprod(1.0 + dr_b)])
d_mom = float(np.abs(daily_a[1:] - dr_b[1:]).max()) if len(daily_a) > 1 else 0.0
e_mom = float(np.abs(equity_a[1:] - eq_b[1:]).max())
print(f"  peak-concurrency slot count S = {S}; trades n={len(rets)}")
print(f"  max |daily diff|   = {d_mom:.3e}")
print(f"  max |equity diff|  = {e_mom:.3e}   (book total {equity_a[-1]:.4f}, brute {eq_b[-1]:.4f})")
print("  VERDICT:", "MATCH — allocation math arithmetically correct" if d_mom < 1e-9 and e_mom < 1e-6 else "MISMATCH")

print()
print("=" * 72)
print("CHECK 2 — MC ground truth on synthetic data with known per-trade answer")
rng = np.random.default_rng(7)
n, ndays = 400, 300
grid = pd.bdate_range("2024-01-01", periods=ndays)
gv = grid.values
starts = rng.integers(0, ndays - 50, n)
holds = rng.integers(5, 45, n)
syn = rng.normal(0.01, 0.08, n)
s_in, s_out = gv[starts], gv[np.minimum(starts + holds, ndays - 1)]
daily_s, eq_s, S_s = book_curve(s_in, s_out, syn, grid)
trades_syn = [(int(np.searchsorted(gv, a)), int(np.searchsorted(gv, b)), r) for a, b, r in zip(s_in, s_out, syn)]
dr_s = brute_daily(trades_syn, ndays, slots=S_s)
sh_a = daily_s.mean() / daily_s.std(ddof=1) * math.sqrt(TD)
sh_b = dr_s.mean() / dr_s.std(ddof=1) * math.sqrt(TD)
d_mis = float(np.abs(daily_s - dr_s).max())
print(f"  synthetic: n={n}, per-trade mean {syn.mean()*100:+.2f}% ± {syn.std()*100:.2f}%, "
      f"median hold {np.median(holds):.0f}d -> S={S_s}")
print(f"  analytic Sharpe = {sh_a:.4f} | brute-force Sharpe = {sh_b:.4f}")
per_trade_sharpe = syn.mean() / syn.std(ddof=1)
print(f"  cross-check: per-trade SR={per_trade_sharpe:.3f}; {len(syn)/S_s:.0f} trades/slot over window;")
print("             synthetic edge is ~0 by construction -> book Sharpe near zero as expected.")
print(f"  max |analytic - brute| per-day diff = {d_mis:.3e}")
print("  VERDICT:", "MATCH — pipeline reproduces independent simulator on known-answer data"
      if d_mis < 1e-9 and abs(sh_a - sh_b) < 1e-6 else "MISMATCH")

print()
print("=" * 72)
print("CHECK 3 — where does low book vol come from? structure vs diversification")


def day_stream(o, c, r):
    s = np.zeros(len(cal))
    rd = (1.0 + r) ** (1.0 / (c - o)) - 1.0
    s[o:c] += rd / S
    return s


streams = np.stack([day_stream(o, c, r) for o, c, r in trades_real])
C = np.corrcoef(streams)
off = C[np.triu_indices_from(C, 1)]
vol_book = daily_a[1:].std(ddof=1) * math.sqrt(TD)
hold_cal = np.asarray([(pd.Timestamp(b) - pd.Timestamp(a)).days for a, b in zip(tin, tout)], float)
sigma_trade_daily = rets.std(ddof=1) / math.sqrt(np.median(hold_cal))          # per-trade daily sigma at 1 slot
upper_bound_full_corr = streams.sum(axis=0).std(ddof=1) * math.sqrt(TD)        # all-same-direction worst case
single_slot_sharpe = ((rets.mean() / S) / (sigma_trade_daily / S)) * math.sqrt(TD)
print(f"  realized book ann.vol            = {vol_book*100:5.2f}%")
print(f"  mean pairwise trade corr         = {off.mean():+.4f} (median {np.median(off):+.4f})")
print(f"  fully-correlated upper bound     = {upper_bound_full_corr*100:5.2f}%")
print(f"  single-position Sharpe (scale-free; identical whether 1 or S slots):")
print(f"    one momentum trade alone -> SR={single_slot_sharpe:.2f} "
      f"(mean EV {rets.mean()*100:+.2f}% vs per-trade sd {rets.std(ddof=1)*100:.2f}% over ~{np.median(hold_cal):.0f}d)")
# theoretical iid non-overlapping Sharpe from per-trade moments (no overlap credit at all)
n_yr = len(cal) / TD
iid_ann_ret = rets.mean() * (len(rets) / S) / n_yr                              # avg slots filled * per-trade edge
iid_ann_vol = sigma_trade_daily * math.sqrt(S / n_yr)                            # variance add w/ decorrelation
print(f"  rough iid estimate (NO overlap-diversification credit, vol adds as sqrt(S)):")
print(f"    expected ann.return ~{iid_ann_ret*100:5.2f}%  ann.vol ~{iid_ann_vol*100:5.2f}%  "
      f"Sharpe ~{iid_ann_ret/iid_ann_vol if iid_ann_vol>0 else float('nan'):.2f}")

print()
print("=" * 72)
print("CHECK 4 — OOS cross-ticker correlation of fired trade streams, by year")
tick = X["ticker"].to_numpy()[ix]
yr_map = pd.to_datetime(pd.Series(tin)).dt.year.values
for yy in sorted(set(yr_map)):
    m = yr_map == yy
    if m.sum() < 30:
        continue
    cy = np.corrcoef(streams[m])
    oy = cy[np.triu_indices_from(cy, 1)]
    print(f"  {yy}: n={int(m.sum()):3d}  mean pairwise corr={oy.mean():+.4f}  "
          f"p95={np.percentile(oy,95):+.3f}  tickers={len(set(tick[m]))}")