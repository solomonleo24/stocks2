"""Candidate-signal + gated-score prep for the sleeve optimization loop.

One cached pipeline shared by every iteration of ``experiments.sleeve_opt`` runs:

1. Fresh ``build_dataset(ticker, market_close=SPY, setups=[spec])`` per ticker x spec
   (identical path as notebooks/signal_backtest_sharpe.ipynb — needed because stored
   panels never contained SPY/TSLA rows), cached under .agents/cache/opt_loop/.
2. Frozen deployed models per track EXACTLY as promoted in the q60 comparison:
   momentum = multinomial logreg on full-85 features; reversion = MLP-NN on pruned-70.
   Prep/fold/MLP semantics copied verbatim from notebooks/q60_method_comparison.ipynb.
3. Purged expanding-fold OOF P(+1) for TRAIN-era rows (< TEST_START, fold coverage only)
   -> honest walk-forward gate scores for selection iterations; q60 cut from those OOF rows.
4. Full-train refit scores P(+1) for TEST-era rows (deployed artifact; single-read readout).

Everything is pickled so iteration scripts never refit or refetch.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / ".agents" / "cache" / "opt_loop"
TEST_START = pd.Timestamp("2024-01-01")
HORIZON = 40                                  # label geometry H at build time
TRACK_SPECS = {"momentum": "mom_long", "reversion": "rev_buy"}
TRACK_FEATS = {"momentum": None,              # resolved at fit time from the stored panel
               "reversion": None}


def _naive_index(vals) -> pd.DatetimeIndex:
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(vals)))
    return d.tz_localize(None) if d.tz is not None else d


# ------------------------------------------------------------------ feature prep (q60 verbatim)

def fit_prep(X_raw: np.ndarray):
    arr = np.asarray(X_raw, dtype=np.float64)
    med = np.nanmedian(arr, axis=0); med[~np.isfinite(med)] = 0.0
    filled = np.where(np.isfinite(arr), arr, med)
    mu, sd = filled.mean(axis=0), filled.std(axis=0); sd[sd == 0] = 1.0
    return med, mu, sd


def apply_prep(arr, stats) -> np.ndarray:
    med, mu, sd = stats
    filled = np.where(np.isfinite(arr), np.asarray(arr, dtype=np.float64), med)
    return (filled - mu) / sd


class YBarrierMLP:
    """Verbatim trunk from q60_method_comparison.ipynb (CE + early stopping, seed-fixed)."""

    def __init__(self, hidden=(64, 32), dropout=0.3, lr=1e-3, weight_decay=1e-4,
                 epochs=150, batch_size=256, patience=15, val_frac=0.15, seed=42):
        self.__dict__.update(hidden=tuple(hidden), dropout=dropout, lr=lr,
                             weight_decay=weight_decay, epochs=epochs, batch_size=batch_size,
                             patience=patience, val_frac=val_frac, seed=seed)

    def fit(self, X: np.ndarray, y_codes: np.ndarray):
        import torch
        import torch.nn as nn
        g = torch.Generator().manual_seed(42); torch.manual_seed(self.seed)
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        Xt = torch.tensor(np.asarray(X, dtype=np.float32), device=dev)
        yt = torch.tensor(np.asarray(y_codes).astype(np.int64), device=dev)
        n = len(Xt); nval = max(30, int(n * self.val_frac))
        perm = torch.randperm(n, generator=g).numpy(); tr_ix, va_ix = perm[nval:], perm[:nval]
        layers, d = [], Xt.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(self.dropout)]; d = h
        layers += [nn.Linear(d, 3)]
        net = nn.Sequential(*layers).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        lossf = nn.CrossEntropyLoss()
        best_state, best_acc, wait = None, -1.0, 0
        Xtr, ytr, Xva, yva = Xt[tr_ix], yt[tr_ix], Xt[va_ix], yt[va_ix]
        for _ep in range(self.epochs):
            ix = torch.randint(0, len(Xtr), (min(self.batch_size, len(Xtr)),), generator=g)
            opt.zero_grad(); l = lossf(net(Xtr[ix]), ytr[ix]); l.backward(); opt.step()
            with torch.no_grad():
                acc = float((net(Xva).argmax(-1) == yva).float().mean())
            if acc > best_acc:
                import copy as _copy
                best_state, best_acc, wait = _copy.deepcopy(net.state_dict()), acc, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self._net, self._dev = net.to("cpu"), "cpu"
        return self

    def p_matrix(self, Z: np.ndarray) -> np.ndarray:
        import torch
        x = torch.tensor(np.asarray(Z, dtype=np.float32), device=self._dev)
        with torch.no_grad():
            return torch.softmax(self._net(x), dim=1).cpu().numpy()


def make_model(kind: str, seed: int = 42):
    from sklearn.linear_model import LogisticRegression
    if kind == "logreg":
        est = LogisticRegression(C=0.05, max_iter=3000, random_state=seed)
        class _LW:
            def __init__(s, e): s.e = e
            def fit(s, Z, codes): s.e.fit(Z, np.asarray(codes).astype(int)); return s
            def p_matrix(s, Z):
                pr = s.e.predict_proba(Z)
                out = np.zeros((len(Z), 3))
                for j, c in enumerate(map(int, s.e.classes_)):
                    out[:, min(max(c, 0), 2)] = pr[:, j]
                return out
        return _LW(est)
    if kind == "nn":
        return YBarrierMLP(seed=seed)
    raise KeyError(kind)


def purged_expanding_folds(n_train: int, n_splits: int = 5, purge: int = HORIZON):
    """Chronological expanding (train_idx, val_idx) position pairs with a `purge`-bar gap."""
    pos = np.arange(n_train); edges = np.unique((np.linspace(0.35, 1.0, n_splits + 1) * n_train).astype(int))
    folds, prev_end = [], 0
    for e in edges:
        tr = pos[:prev_end]; va = pos[prev_end:e]
        if prev_end > purge:
            tr = tr[tr < prev_end - purge]
        if len(tr) >= 200 and len(va) >= 40:
            folds.append((np.asarray(tr), np.asarray(va)))
        prev_end = max(prev_end, e)
    return folds


# ------------------------------------------------------------------ build cache

def candidate_frame(tk: str, spec_name: str, spy_close: pd.Series | None = None) -> pd.DataFrame:
    """Fresh build_dataset rows for one ticker x track (cached); TEST-era filter applied by caller."""
    from src.signals.dataset import build_dataset
    from src.signals.setups import DEFAULT_SETUPS

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"build_{spec_name}_{tk}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    if spy_close is None:
        raise ValueError("first build needs SPY close as market context")
    ds = build_dataset(ticker=tk, market_close=spy_close, setups=[_spec(spec_name)], horizon=HORIZON)
    # ds.X and ds.y share one index; carry it explicitly so rows stay joinable after caching.
    x = ds.X.reset_index(names="signal_date")
    y = ds.y.reset_index(names="signal_date")
    assert (x["signal_date"].values == y["signal_date"].values).all(), "dataset row misalignment"
    dates = _naive_index(x["signal_date"])
    x["signal_date"], y["signal_date"] = dates, dates
    payload = {"X": x, "y": y}
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return payload


def _spec(name: str):
    from src.signals.setups import DEFAULT_SETUPS
    return DEFAULT_SETUPS[TRACK_SPECS[name]]


def build_all(tickers: list[str], spy_close: pd.Series) -> None:
    for tk in tickers:
        for track in TRACK_SPECS:
            fr = candidate_frame(tk, track, spy_close)
            print(f"[build] {track:<10} {tk:<5} {len(fr['X'])} rows")


def load_scores(track: str) -> dict:
    """Cached scored bundle: candidate frames + OOF (train-era) and deployed (test-era) P(+1)."""
    path = CACHE_DIR / f"scored_{track}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    raise FileNotFoundError(f"run scripts/build_opt_loop_signals.py first ({path.name} missing)")
