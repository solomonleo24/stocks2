"""Generate notebooks/signal_backtest_sharpe.ipynb — reuses q60 notebook machinery verbatim."""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path("/Users/sully/Documents/projects/stocks")
Q60 = json.loads((ROOT / "notebooks" / "q60_method_comparison.ipynb").read_text())
q_src = ["".join(c["source"]) for c in Q60["cells"] if c["cell_type"] == "code"]

# Extract shared machinery VERBATIM from the frozen comparison notebook so protocols can't drift:
#   q_src[1] load helpers (load_track etc.)  -- take only up to TEST_START def block we need
#   q_src[2] split + purged folds            -> keep whole minus its driver-less top? it's pure defs+HORIZON+_naive+splits+folds: fine
#   q_src[3] fit_prep/_Wrapped/make_model    -> pure defs, needs YBarrierMLP defined AFTER; reorder: MLP first
#   q_src[4] YBarrierMLP                     -> pure class


def between(src: str, start_marker: str, end_marker: str | None) -> str:
    i = src.index(start_marker)
    j = src.index(end_marker) if end_marker else len(src)
    return src[i:j].rstrip() + "\n"


# cell2: constants + _naive + splits + folds (skip nothing; it is all defs/constants)
# NOTE: q_src indexes CODE cells only (markdown cells excluded), so these are one below
# their positions in the full-cell listing.
split_helpers = between(q_src[1], "# Purge + split helper", None)
prep_wrapped = between(q_src[2], "import xgboost as xgb", None)
mlp_class = "import torch\nimport torch.nn as nn\nfrom sklearn.linear_model import LogisticRegression\n\n\n" + between(q_src[3], "class YBarrierMLP", None)

ordered = []
def md(s): ordered.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): ordered.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""\
# Signal backtest Sharpe — momentum / reversion / take-all × SPY, AAPL, TSLA, NVDA

Frozen per-track choices (from the q60 comparison + independent feature pruning runs):

| Track      | Features            | Model family        | Entry rule                                        |
|------------|---------------------|---------------------|---------------------------------------------------|
| momentum   | full 85             | multinomial logreg  | P(+1 barrier) ≥ q60 TRAIN-OOF cut                 |
| reversion  | pruned 70           | MLP-NN softmax      | P(+1 barrier) ≥ q60 TRAIN-OOF cut                 |
| take_all   | —                   | none (baseline)     | every candidate signal row fires                  |

Protocol notes:

* Models are fit on **TRAIN rows only** (signals exiting before 2024-01-01, purged exactly as `q60_method_comparison.ipynb`); q60 cuts come from each model's own purged expanding-fold OOF P(+1) distribution. All shared machinery below is copied VERBATIM from that notebook so numbers stay comparable.
* **Candidate signals for all four tickers go through one identical path**: fresh `build_dataset(setups=[spec])` over each ticker's daily bars with SPY close as market context. Rationale: the stored panels never contained SPY or TSLA rows (SPY was context-only; TSLA isn't in the frozen universe), and running AAPL/NVDA/SPY/TSLA through the same builder keeps feature construction uniform. Labels still use H=40 geometry; unlabelable tail rows drop exactly as in dataset builds.
* Backtest execution mirrors `scripts/backtest_ml_verdict.py` conventions: fractional shares, entry at SIGNAL-DAY close, inverse-vol sizing `min(available cash, min(0.20 / rv_63_annualized, 1) × equity-at-entry)`, stacked add-ons while cash remains, hold-through (no exits). Window = TEST era (signal dates ≥ 2024-01-01) through the last cached bar. Sharpe = √252 × mean/std of daily simple returns on the equity curve.
* These are logged reads under the hunt ledger — directional only until promotion rules say otherwise.""")

code("""from __future__ import annotations
import json, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "models" / "setup_datasets"
TEST_START = pd.Timestamp("2024-01-01")
TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]
CASH0 = 100_000.0
RV_WINDOW, TARGET_VOL = 63, 0.20        # same conventions as scripts/backtest_ml_verdict.py

def load_track(name):
    with open(DATA / f"{name}_v1.pkl", "rb") as f:
        return pickle.load(f)

mom_p = load_track("momentum_buy")      # used ONLY to fit the frozen models on TRAIN rows
rev_p = load_track("reversion_buy")
pruned70 = json.loads((DATA / "feature_pruning_report.json").read_text())["tracks"]["reversion_buy"]["kept_cols"]
assert len(pruned70) == 70
print(f"[inputs] momentum feats={len(mom_p['feature_cols'])} | reversion pruned feats={len(pruned70)}")""")

md("""## Shared machinery — copied verbatim from `q60_method_comparison.ipynb`

(MLP class first so `make_model("nn_mlp")` resolves; everything else byte-identical to the comparison notebook.)""")
code(mlp_class)
code(prep_wrapped)
code(split_helpers.replace("HORIZON = 40  # label geometry H used at dataset build time",
                           "HORIZON = 40                     # label geometry H used at dataset build time"))

md("""## Fit the two frozen deployed models (TRAIN rows only) + q60 cuts

Identical recipe to `run_track`: prep stats and folds fitted inside TRAIN, OOF P(+1) per fold → q60 cut, then ONE full-train refit becomes the deployed artifact.""")

code("""def fit_deployed(payload: dict, feats: list[str], kind: str, label: str):
    \"\"\"Mirror run_track's protocol for a single (track, family); returns deploy bundle.\"\"\"
    tr_ix, _te_ix = train_test_split_rows(payload)                 # reuse the frozen purge/split rule
    Xtr_raw = payload["X"].iloc[tr_ix][feats].to_numpy(dtype=np.float64)
    codes_tr = (payload["y"]["y_barrier"].astype(int).to_numpy()[tr_ix] + 1)   # {-1,0,1} -> {0,1,2}
    dates_tr = pd.Series(_naive(payload["X"]["signal_date"]))[np.asarray(tr_ix)].sort_values()
    order = np.argsort(dates_tr.values); Xtr_raw, codes_tr = Xtr_raw[order], codes_tr[order]
    dates_sorted = dates_tr.iloc[order].to_numpy()

    folds = purged_expanding_folds(dates_sorted)                   # positions into TRAIN subset
    oof = np.full(len(codes_tr), np.nan)
    for tr_pos, va_pos in (folds or []):
        mm = make_model(kind)                                      # fresh per fold (honest OOF)
        stats_f = fit_prep(Xtr_raw[tr_pos])
        mm.fit(apply_prep(Xtr_raw[tr_pos], stats_f), codes_tr[tr_pos])
        oof[va_pos] = mm.p_matrix(apply_prep(Xtr_raw[va_pos], stats_f))[:, 2]   # P(+1) = code slot 2
    covered = np.isfinite(oof)
    assert covered.sum() >= 30, f"{label}: too little OOF coverage"
    q60_cut = float(np.quantile(oof[covered], 0.60))

    stats_full = fit_prep(Xtr_raw)                                 # deployed: one full-TRAIN artifact
    model = make_model(kind).fit(apply_prep(Xtr_raw, stats_full), codes_tr)
    print(f"[{label}] train={len(codes_tr)} oof_covered={int(covered.sum())} folds={len(folds or [])} "
          f"q60_cut(P+1)={q60_cut:.4f}")
    return {"kind": kind, "feats": feats, "stats": stats_full, "model": model, "q60_cut": q60_cut}


deploy_mom = fit_deployed(mom_p, mom_p["feature_cols"], "logreg_multinomial", "momentum/logreg/full85")
deploy_rev = fit_deployed(rev_p, pruned70, "nn_mlp", "reversion/nn/pruned70")""")

md("""## Prices — local caches + one TSLA fetch (cached to `.agents/cache/tsla_daily.pkl`)

AAPL/NVDA closes come from `sector_panel.pkl`, SPY from `benchmarks.pkl` (both tz-normalized naive); TSLA has no local series anywhere in the repo → single yfinance daily download, then cached for offline re-runs.""")

code("""from experiments.multi_panel import CACHE_DIR, PANEL_CACHE

def _naive_series(s: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(s.index))
    out = s.copy()
    out.index = idx.tz_localize(None) if idx.tz is not None else idx
    return out.sort_index()

prices: dict[str, pd.Series] = {}
blob = pickle.loads(PANEL_CACHE.read_bytes())["prices"]
prices.update({str(k).upper(): _naive_series(v) for k, v in blob.items()})
bench = pickle.loads((CACHE_DIR / "benchmarks.pkl").read_bytes()).get("series", {})
for k, v in bench.items():
    prices.setdefault(str(k).upper(), _naive_series(v))

tsla_cache = CACHE_DIR / "tsla_daily.pkl"
if tsla_cache.exists():
    prices["TSLA"] = _naive_series(pickle.loads(tsla_cache.read_bytes()))
else:
    import yfinance as yf
    df = yf.download("TSLA", period="max", auto_adjust=True, progress=False)
    close = _naive_series(df["Close"].squeeze().rename("TSLA"))
    tsla_cache.parent.mkdir(parents=True, exist_ok=True)
    with open(tsla_cache, "wb") as f:
        pickle.dump(close, f)
    prices["TSLA"] = close
print({t: (str(prices[t].index.min().date()), str(prices[t].index.max().date()), len(prices[t]))
       for t in TICKERS if t in prices})""")

md("""## Signal generation — one identical path per ticker × spec

Fresh `build_dataset` over each ticker's own daily bars (SPY close passed as `market_close` context, exactly like the panel builds), then TEST-era rows are scored by the frozen deployed models. Gated legs fire when P(+1) ≥ that track's q60 cut; take-all fires on every candidate row.""")

code("""from src.signals.dataset import build_dataset
from src.signals.setups import DEFAULT_SETUPS

spy_close = prices["SPY"]
SPECS = {"momentum": DEFAULT_SETUPS["mom_long"], "reversion": DEFAULT_SETUPS["rev_buy"]}

def build_candidates(tk: str, spec_name: str) -> pd.DataFrame:
    ds = build_dataset(ticker=tk, market_close=spy_close, setups=[SPECS[spec_name]], horizon=40)
    x = ds.X.reset_index(names="signal_date").rename(columns={"index": "signal_date"})
    d = pd.DatetimeIndex(pd.to_datetime(x["signal_date"]))
    x["signal_date"] = d.tz_localize(None) if d.tz is not None else d
    return x[x["signal_date"] >= TEST_START].copy()          # TEST era only for this backtest

cand = {}                                                     # (track, ticker) -> candidate frame
for tk in TICKERS:
    for spec_name in SPECS:
        try:
            fr = build_candidates(tk, spec_name)
        except ValueError as e:                               # no labelable candidates -> leg simply empty
            print(f"[candidates] {tk}/{spec_name}: none ({e})")
            cand[(spec_name, tk)] = pd.DataFrame(columns=["signal_date"])
            continue
        cand[(spec_name, tk)] = fr
        print(f"[candidates] {tk:<5} {spec_name:<10} {len(fr):3d} rows "
              f"({fr['signal_date'].min().date()}..{fr['signal_date'].max().date()})")""")

code("""# Score gated legs with the frozen deployed artifacts; assemble per-ticker signal lists.
OUT_DIR = ROOT / "data" / "sandbox_reports" / f"signal_bt_sharpe_{time.strftime('%Y%m%d_%H%M%S')}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def gated_dates(track: str, tk: str) -> list[pd.Timestamp]:
    deploy, spec = (deploy_mom, "momentum") if track == "momentum" else (deploy_rev, "reversion")
    fr = cand.get((spec, tk))
    if fr is None or not len(fr):
        return []
    Xf = fr.reindex(columns=deploy["feats"]).to_numpy(dtype=np.float64)   # missing cols -> NaN -> median-imputed
    p_plus1 = deploy["model"].p_matrix(apply_prep(Xf, deploy["stats"]))[:, 2]
    fire = p_plus1 >= deploy["q60_cut"]
    out = sorted(pd.DatetimeIndex(fr.loc[fire, "signal_date"]).unique())
    print(f"[gated ] {tk:<5} {track:<10} fired {len(out):3d}/{len(fr)} rows | cut={deploy['q60_cut']:.4f}")
    return out

signals = {(trk, tk): gated_dates(trk, tk) for trk in ("momentum", "reversion") for tk in TICKERS}
take_all = {}
for tk in TICKERS:
    ds_set = set()
    for spec in ("momentum", "reversion"):
        fr = cand.get((spec, tk))
        if fr is not None and len(fr):
            ds_set.update(pd.DatetimeIndex(fr["signal_date"]).unique())
    take_all[tk] = sorted(ds_set)
    print(f"[takeall] {tk:<5} union candidates {len(take_all[tk]):3d} dates")

# Persist the three signal lists per ticker (audit trail requested alongside the Sharpe matrix).
rows_audit = []
for tk in TICKERS:
    rows_audit.append({"ticker": tk, **{f"{t}_n_signals": len(signals[(t, tk)]) for t in ('momentum','reversion')},
                       "takeall_n_signals": len(take_all[tk])})
pd.DataFrame(rows_audit).to_csv(OUT_DIR / "signal_counts.csv", index=False)
with open(OUT_DIR / "signals.json", "w") as f:
    json.dump({f"{trk}|{tk}": [str(d.date()) for d in signals[(trk, tk)]]
               for trk in ('momentum','reversion') for tk in TICKERS} |
              {f"takeall|{tk}": [str(d.date()) for d in take_all[tk]] for tk in TICKERS}, f, indent=1)
print(f"[saved ] {OUT_DIR.relative_to(ROOT)}")""")

md("""## Backtest replay + annualized Sharpe

Same engine conventions as `scripts/backtest_ml_verdict.py` (documented there): entry at signal-day close, inverse-vol-capped add-ons while cash remains, hold-through to window end; buy-and-hold reference over the identical bars.""")

code("""def rv_annualized(px: pd.Series) -> np.ndarray:
    r = np.log(px / px.shift(1)).to_numpy(float)
    return pd.Series(r).rolling(RV_WINDOW, min_periods=RV_WINDOW).std().mul(np.sqrt(252)).to_numpy(float)


def replay_curve(win_px: pd.Series, buys, initial_cash: float = CASH0) -> pd.Series:
    \"\"\"Fractional-share close-entry replay; buys = iterable of dates (normalized day match).\"\"\"
    idx = win_px.index.astype("datetime64[ns]")
    rv = rv_annualized(win_px)
    sig = {pd.Timestamp(b).normalize(): True for b in buys}
    cash, shares = float(initial_cash), 0.0
    vals = []
    for i, d in enumerate(idx):
        p_ = float(win_px.iloc[i])
        if bool(sig.get(d.normalize())) and p_ > 0:
            scale = 1.0 if not np.isfinite(rv[i]) or rv[i] <= 0 else min(TARGET_VOL / rv[i], 1.0)
            amount = min(cash, scale * (cash + shares * p_))
            if amount > 0:
                shares += amount / p_; cash -= amount
        vals.append(cash + shares * p_)
    return pd.Series(vals, index=idx)


def sharpe_annual(curve: pd.Series) -> float | None:
    r = curve.pct_change().dropna()
    if len(r) < 20 or float(r.std()) == 0:
        return None
    return round(float(r.mean() / r.std() * np.sqrt(252)), 2)


SCEN = ["momentum", "reversion", "take_all"]
results = []
for tk in TICKERS:
    px = prices[tk]; win_px = px[px.index >= TEST_START].sort_index()
    row = {"ticker": tk, "window": f"{win_px.index.min().date()}..{win_px.index.max().date()}"}
    leg_buys = {s: signals[(s, tk)] for s in ("momentum", "reversion")} | {"take_all": take_all[tk]}
    for scen in SCEN:
        c = replay_curve(win_px, leg_buys[scen])
        row[f"sharpe_{scen}"] = sharpe_annual(c)
        row[f"mult_{scen}"] = round(float(c.iloc[-1] / CASH0), 3)
        row[f"n_{scen}"] = len(set(pd.DatetimeIndex([pd.Timestamp(d).normalize() for d in leg_buys[scen]])))
    bh = win_px / float(win_px.iloc[0]) * CASH0                  # all-capital reference over identical bars
    row["sharpe_buyhold"] = sharpe_annual(bh)
    results.append(row)

df = pd.DataFrame(results).set_index("ticker")
print(df.to_string())""")

md("""## Reading the matrix + save audit trail

* `n_*` columns show how many distinct signal days each leg actually traded; a gated leg with n=0 means that model never cleared its q60 cut on this ticker's TEST-era candidates (read as no-signal, not zero performance).
* `buyhold` is the same-window all-capital reference under identical bars.
* Sharpe conventions: √252-annualized daily simple returns of the equity curve; entry at signal-day close (repo-standard optimistic convention — documented in `scripts/backtest_ml_verdict.py`).""")

code("""cols = [c for c in df.columns if c.startswith(("n_", "mult_", "sharpe_"))]
summary = df[[f"n_{s}" for s in SCEN] + [f"sharpe_{s}" for s in SCEN] + ["sharpe_buyhold"]]
display(summary.round(3)) if "display" in dir() else print(summary.round(3).to_string())

df.round(4).to_csv(OUT_DIR / "sharpe_matrix.csv")
summary_md = ("# Signal backtest Sharpe matrix\\n\\n" + summary.round(3).to_markdown()
              + "\\n\\nWindow per ticker from `window` column; engines/conventions per scripts/backtest_ml_verdict.py.\\n")
(OUT_DIR / "README.md").write_text(summary_md)
print(f"\\n[audit] {OUT_DIR.relative_to(ROOT)} -> sharpe_matrix.csv, signals.json, signal_counts.csv, README.md")""")

nb = nbf.v4.new_notebook(cells=ordered, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                     "language": "python"},
                                  "language_info": {"name": "python", "version": "3.12"}})

out = ROOT / "notebooks" / "signal_backtest_sharpe.ipynb"
nbf.write(nb, str(out))
print("wrote", out, "| cells:", len(ordered))
