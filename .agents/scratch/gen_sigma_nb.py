"""Generate notebooks/sigma_threshold_sweep.ipynb — threshold noise/class-balance sweep.

Grid: theta in {0.5,1.0,1.5,2.0,2.5} x {momentum(mom_long), reversion(rev_buy)} = 10 panels,
plus the full 5x5 cross-grid of (theta_mom, theta_rev) pairs for dual-track union diagnostics
(overlap/contention + joint balance) to fill out the 25-cell view requested.

Production fidelity: frozen 27-ticker universe via experiments.gbdt_expansion._all_sectors,
horizon=40 / lookback_bars=50 identical to data/models/setup_datasets/*_buy_v1.pkl, DEFAULT
thresholds reuse those exact artifacts; new thresholds go through the same build_dataset path
with per-panel disk caches under data/models/setup_datasets/sigma_sweep/.

Run: .venv/bin/python .agents/scratch/gen_sigma_nb.py   (writes notebook only)
Execute from repo root afterwards with nbclient (see run snippet at bottom of this file's docstring).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "notebooks" / "sigma_threshold_sweep.ipynb"

MD_TITLE = """# Sigma-threshold sweep — momentum & reversion setup labels

**Goal:** pick the stretch threshold (in z_20 sigmas) that feeds models the *cleanest* labeled data —
minimum label noise (ambiguous near-zero outcomes, low per-row signal-to-noise) while keeping the
3-class barrier balance usable. Grid: θ ∈ {0.5, 1.0, 1.5, 2.0, 2.5} × both tracks.

**Protocol fidelity** (identical to `scripts/build_setup_datasets.py`): frozen 27-ticker universe
(`experiments.gbdt_expansion._all_sectors`), `build_dataset(horizon=40, lookback_bars=50)` per ticker,
default thresholds (mom ±0.5, rev ∓1.0) reuse the fingerprinted `*_buy_v1.pkl` artifacts verbatim;
new thresholds rebuild through the same path with disk caches under
`data/models/setup_datasets/sigma_sweep/`. TRAIN/TEST era split at 2024-01-01 matches every prior read.

The final cells extend to the **full 5×5 cross-grid**: for each (θ_mom, θ_rev) pair we measure what a
dual-track take-all program would see — same-day contention, union ambiguity, joint class balance."""

C_SETUP = '''import dataclasses, json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd()
assert (ROOT / "src" / "signals").exists(), "run this notebook from the repo root"
sys.path.insert(0, str(ROOT))

THETAS = [0.5, 1.0, 1.5, 2.0, 2.5]
TRACK_SPEC_KEY = {"momentum": "mom_long", "reversion": "rev_buy"}   # production track -> spec family
TRAIN_END = pd.Timestamp("2024-01-01")
SWEEP_DIR = ROOT / "data" / "models" / "setup_datasets" / "sigma_sweep"
SWEEP_DIR.mkdir(parents=True, exist_ok=True)

from src.signals.setups import DEFAULT_SETUPS
from experiments.gbdt_expansion import _all_sectors

UNIVERSE = _all_sectors()
N_TICKERS = sum(len(v) for v in UNIVERSE.values())
print(f"universe: {N_TICKERS} tickers across {len(UNIVERSE)} sectors")

bench = pickle.loads((ROOT / ".agents" / "cache" / "benchmarks.pkl").read_bytes())["series"]
spy_close = bench["SPY"].copy()
_idx = pd.DatetimeIndex(pd.to_datetime(spy_close.index))
spy_close.index = _idx.tz_localize(None) if _idx.tz is not None else _idx
spy_close = spy_close.sort_index()
print(f"SPY context thru {spy_close.index[-1].date()}")


def spec_for(track: str, theta: float):
    """Production spec with ONLY the threshold swapped (side/trigger/direction/z_col untouched)."""
    base = DEFAULT_SETUPS[TRACK_SPEC_KEY[track]]
    return dataclasses.replace(base, threshold=theta, name=f"{base.name}_s{theta:g}")'''

C_BUILD = '''def build_panel(track: str, theta: float) -> tuple[pd.DataFrame, dict]:
    """Pooled minimal label frame for one track x theta; cached on disk.

    Returns (frame[signal_date,ticker,y_barrier,y_ret,y_meta], meta dict). Default thresholds are
    served from the fingerprinted production artifacts instead of rebuilding.
    """
    cache_path = SWEEP_DIR / f"panel_{track}_s{theta:g}.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
        print(f"[cache ] {track} s{theta:g}: {len(blob['frame'])} rows ({blob['meta']['n_tickers']} tickers)")
        return blob["frame"], blob["meta"]

    is_default = abs(theta - DEFAULT_SETUPS[TRACK_SPEC_KEY[track]].threshold) < 1e-12
    if is_default:
        prod = pd.read_pickle(ROOT / "data" / "models" / "setup_datasets"
                              / f"{'momentum' if track == 'momentum' else 'reversion'}_buy_v1.pkl")
        y = prod["y"]
        frame = y[["signal_date", "ticker", "y_barrier", "y_ret", "y_meta"]].copy()
        skipped = {}
        src = "production artifact (fingerprint match)"
    else:
        from src.signals.dataset import build_dataset
        spec = spec_for(track, theta)
        xs = []
        skipped = {}
        t0 = time.time()
        for sector, tk_list in UNIVERSE.items():
            for tk in tk_list:
                try:
                    ds = build_dataset(ticker=tk, market_close=spy_close, setups=[spec],
                                       horizon=40, lookback_bars=50)
                except ValueError as e:
                    skipped[tk] = str(e); continue
                y_ = ds.y.reset_index(names="signal_date")
                y_["ticker"] = tk
                xs.append(y_[["signal_date", "ticker", "y_barrier", "y_ret", "y_meta"]])
        frame = pd.concat(xs, ignore_index=True)
        perm = np.lexsort((np.arange(len(frame)), frame["signal_date"].values.astype("datetime64[ns]")))
        frame = frame.iloc[perm].reset_index(drop=True)
        print(f"[build ] {track} s{theta:g}: {len(frame)} rows in {time.time()-t0:.1f}s | skipped={list(skipped)}")
        src = f"fresh build_dataset ({' '.join(sorted(skipped)) or 'no skips'})"

    # normalize signal_date to tz-naive (dataset y index carries America/New_York; era splits and
    # cross-track key joins below must compare against naive boundaries consistently)
    _sd = pd.to_datetime(frame["signal_date"])
    frame["signal_date"] = _sd.dt.tz_localize(None) if getattr(_sd.dt, "tz", None) is not None else _sd

    meta = {"track": track, "theta": theta, "source": src, "n_rows": int(len(frame)),
            "n_tickers": int(frame['ticker'].nunique()), "skipped_tickers": skipped}
    with open(cache_path, "wb") as f:
        pickle.dump({"frame": frame, "meta": meta}, f)
    return frame, meta'''

C_METRICS = '''def label_metrics(frame: pd.DataFrame, meta: dict) -> dict:
    """Noise + balance diagnostics for one pooled panel (labels only — no features touched)."""
    yb = frame["y_barrier"].astype(int)
    yr = frame["y_ret"].astype(float)
    n = len(frame)
    span_years = max((frame["signal_date"].max() - frame["signal_date"].min()).days / 365.25, 1e-9)
    mix = {k: float(v) for k, v in yb.value_counts(normalize=True).sort_index().items()}
    p_stop, p_to, p_tgt = mix.get(-1, 0.0), mix.get(0, 0.0), mix.get(1, 0.0)
    probs = np.array([p_stop, p_to, p_tgt])
    entropy_norm = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum() / np.log(3)) if n else 0.0
    mean_r, std_r = float(yr.mean()), float(yr.std())
    train_m = frame["signal_date"] < TRAIN_END
    return {"track": meta["track"], "theta": meta["theta"], "rows": n,
            "tickers": meta["n_tickers"], "src": meta["source"].split(" ")[0],
            "rows_per_yr": round(n / span_years, 1),
            "p_stop": round(p_stop, 3), "p_timeout": round(p_to, 3), "p_target": round(p_tgt, 3),
            "balance_entropy/ln3": round(entropy_norm, 3),
            "ambiguous_|ret|<=0.5%_frac": round(float((yr.abs() <= 0.005).mean()), 3),
            "win_rate(y_meta)": round(float(frame["y_meta"].astype(float).mean()), 3),
            "mean_net_ret%": round(mean_r * 100, 2), "std_net_ret%": round(std_r * 100, 2),
            "snr=mu/sigma": round(mean_r / std_r, 4) if std_r > 0 else np.nan,
            "train_rows(<2024)": int(train_m.sum()), "test_rows(>=2024)": int((~train_m).sum())}


panels: dict[tuple[str, float], pd.DataFrame] = {}
metas: dict[tuple[str, float], dict] = {}
for track in ("momentum", "reversion"):
    for theta in THETAS:
        fr, mt = build_panel(track, theta)
        panels[(track, theta)] = fr
        metas[(track, theta)] = mt

rows = [label_metrics(panels[(t, s)], metas[(t, s)])
        for t in ("momentum", "reversion") for s in THETAS]
metrics_df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\\n=== per-track threshold grid ===")
print(metrics_df.to_string(index=False))'''

C_CROSS = '''# ---- full 5x5 cross-grid: what a dual take-all program sees at each (theta_mom, theta_rev) pair ----
cross_rows = []
for tm in THETAS:
    fm = panels[("momentum", tm)]
    keys_m = set(zip(fm["signal_date"], fm["ticker"]))
    for tr_ in THETAS:
        fr = panels[("reversion", tr_)]
        keys_r = set(zip(fr["signal_date"], fr["ticker"]))
        both = keys_m & keys_r
        union_n = len(keys_m) + len(keys_r) - len(both)
        joint_yr = pd.concat([fm["y_ret"], fr["y_ret"]], ignore_index=True).astype(float)
        joint_mix = pd.concat([fm["y_barrier"].astype(int), fr["y_barrier"].astype(int)]).value_counts(normalize=True)
        probs_j = np.array([joint_mix.get(-1, 0.0), joint_mix.get(0, 0.0), joint_mix.get(1, 0.0)])
        ent_j = float(-(probs_j[probs_j > 0] * np.log(probs_j[probs_j > 0])).sum() / np.log(3))
        cross_rows.append({"theta_mom": tm, "theta_rev": tr_,
                           "mom_rows": len(fm), "rev_rows": len(fr),
                           "same_day_both_fire": len(both),
                           "contention_%": round(100 * len(both) / max(union_n, 1), 2),
                           "union_ambiguous_frac": round(float((joint_yr.abs() <= 0.005).mean()), 3),
                           "joint_balance/ln3": round(ent_j, 3)})
cross_df = pd.DataFrame(cross_rows)
print("\\n=== 5x5 cross-grid (dual-track union diagnostics) ===")
print(cross_df.to_string(index=False))

piv_contention = cross_df.pivot(index="theta_mom", columns="theta_rev", values="contention_%").round(2)
piv_ambig = cross_df.pivot(index="theta_mom", columns="theta_rev", values="union_ambiguous_frac").round(3)
print("\\ncontention % heatmap:\\n" + piv_contention.to_string())
print("\\nunion ambiguous-fraction heatmap:\\n" + piv_ambig.to_string())'''

C_RECO = '''# ---- recommendation cells: noise floor vs class balance, with a fold-viability row floor ----
MIN_ROWS_FOLDABLE = 800      # opt-loop pooled folds needed >=~600 covered rows; stay above this

for track in ("momentum", "reversion"):
    sub = metrics_df[(metrics_df.track == track)].copy()
    ok = sub[sub.rows >= MIN_ROWS_FOLDABLE]
    best_snr = ok.sort_values("snr=mu/sigma", ascending=False).iloc[0]
    best_bal = ok.sort_values(["balance_entropy/ln3", "rows"], ascending=[False, False]).iloc[0]
    print(f"[{track}] foldable thetas={list(ok.theta.astype(int))}")
    print(f"  best SNR   : theta={best_snr.theta:g} snr={best_snr['snr=mu/sigma']} "
          f"balance={best_snr['balance_entropy/ln3']} ambig={best_snr['ambiguous_|ret|<=0.5%_frac']} rows={int(best_snr.rows)}")
    print(f"  best balance: theta={best_bal.theta:g} balance={best_bal['balance_entropy/ln3']} "
          f"snr={best_bal['snr=mu/sigma']} rows={int(best_bal.rows)}")

stamp = time.strftime("%Y%m%d_%H%M%S")
out_dir = ROOT / "data" / "sandbox_reports" / f"sigma_sweep_{stamp}"
out_dir.mkdir(parents=True, exist_ok=True)
metrics_df.to_csv(out_dir / "per_track_grid.csv", index=False)
cross_df.to_csv(out_dir / "cross_grid.csv", index=False)
with open(out_dir / "README.md", "w") as f:
    f.write("# sigma threshold sweep\\n\\nper-track + cross-grid diagnostics; panels cached under "
            "data/models/setup_datasets/sigma_sweep/. Executed copy: notebooks/sigma_threshold_sweep.ipynb\\n")
print(f"\\n[saved] {out_dir.relative_to(ROOT)}")'''

cells = [
    {"cell_type": "markdown", "metadata": {}, "source": MD_TITLE},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C_SETUP},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C_BUILD},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C_METRICS},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C_CROSS},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": C_RECO},
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
NB_PATH.write_text(json.dumps(nb, indent=1))
print(f"wrote {NB_PATH}")
