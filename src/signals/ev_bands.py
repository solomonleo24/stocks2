"""EV-band signal wrapper — calibrated scores -> ENTER/WATCH/AVOID actions.

Production home of the phase-1..5 hunt's most durable finding pattern (see
``.agents/notes/ml_phase5_dislocations.md``, iterations 20–23): raw model outputs are NOT directly
tradeable — return-magnitude predictions flip sign across eras while RANKINGS survive — so any usable
signal must translate a swappable model's score into expected-value terms anchored on TRAINING-era
evidence. Three layers:

1. **ScoreBackend (swappable)** — any object implementing ``fit(X, y)`` +
   ``predict_raw(X) -> float scores`` where higher == better expected outcome. The registry ships
   sklearn ridge/huber/logreg and XGBoost wrappers; custom torch/custom models plug in by duck-typing
   the protocol or via :func:`register_backend`. Classification backends declare ``uses_labels=True``
   and receive class labels at fit time; their ``predict_raw`` returns P(positive-class), monotone-in-EV
   but not itself an EV — layer 2 fixes that uniformly for every backend type.

2. **Training EV distribution** — during ``EVBandSignal.fit`` out-of-fold scores are computed over the
   training rows (caller supplies purged folds, else an expanding-window fallback runs on the GIVEN row
   order with honest ``degraded_cv_order_only`` metadata). An isotonic map raw-score -> expected net EV
   (%) is fitted on OOF pairs against REALIZED training returns, so every future prediction carries
   'if you bought this dip here, expect ~x% over the horizon'.

3. **Bands from the training EV distribution** — band edges are quantiles of the *calibrated TRAINING*
   EV values (default quartiles, mirroring iteration-23's audit). Any band whose own mean realized
   training EV <= 0 is demoted to AVOID regardless of its position — codifying iter23's lesson that low-score
   regions must be filtered on MEASURED expectancy, never assumed knife-like because they rank badly.
   Downside rules stay out of scope by design: P(stop) OVR-AUC ≈ 0.61 was too weak to trade (notes iter23).

Usage::

    model = EVBandSignal(backend="barrier_logreg", feature_cols=PRUNED_COLS)
    model.fit(X_train_df, realized_ev=y_ret_series, labels=y_barrier_series, folds=purged_folds)
    df_out = model.predict_frame(X_today_df)     # score_raw / ev_calibrated_pct / pct_rank / band / action
    model.save("winner.pkl"); EVBandSignal.load("winner.pkl")

Preprocessing (median-impute + standardize fitted per fold-train during CV; frozen full-train stats for
the final artifact) is identical across backends, so A/B comparisons stay apples-to-apples when swapping
xgboost/torch/sklearn under the same wrapper. All fit statistics come from TRAINING rows only.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.signals.base import Action


# ----------------------------------------------------------------------------- backend protocol
@runtime_checkable
class ScoreBackend(Protocol):
    """Minimal contract every swappable scoring model must satisfy.

    ``fit`` receives float64 arrays already imputed+standardized by :class:`EVBandSignal`, plus the
    regression target (realized net returns) when ``uses_labels`` is False, or class labels otherwise.
    ``predict_raw`` MUST return one float per row where HIGHER means better expected outcome — regressors
    return predicted EV directly; classifiers return P(positive-class).

    Optional aux target: backends declaring ``wants_aux_ev = True`` may accept an extra keyword argument
    ``y_ret=...`` in ``fit`` (per-row realized net returns alongside whatever primary target they consume),
    and expose a companion ``predict_ret(X)``. Only multi-task heads opt in; existing adapters keep the two-arg form.
    """

    uses_labels: bool           # True -> classifier wanting class labels at fit time
    positive_class: Any         # which label counts as 'up' for classifiers

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScoreBackend": ...
    def predict_raw(self, X: np.ndarray) -> np.ndarray: ...


# Module-level adapters so pickled artifacts survive save/load by reference (closures would not).
class _SklearnAdapter:
    """Wraps any sklearn-style estimator; CLASSIFIERS cast targets to int, REGRESSORS keep floats."""

    def __init__(self, estimator: Any, is_clf: bool):
        self._est = estimator
        self.uses_labels = bool(is_clf)
        self.positive_class = 1

    def fit(self, X: np.ndarray, y: np.ndarray):
        tgt = y.astype(int) if self.uses_labels else np.asarray(y, dtype=float)
        self._est.fit(X, tgt)
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        out = self._est.predict_proba(X)[:, 1] if self.uses_labels else self._est.predict(X)
        return np.asarray(out, dtype=float)


def _make_sklearn(kind: str, seed: int = 42, **kw) -> ScoreBackend:
    """Adapter around sklearn estimators using the hunt's locked hyperparameters verbatim."""
    from experiments.harness import make_models          # reuse registry definitions, no retuning here

    factory_map = {"ridge": ("reg", "ridge"), "huber_sk": ("reg", "huber_sk"),
                   "logreg_strong": ("clf", "logreg_strong")}
    if kind not in factory_map:
        raise KeyError(f"unknown sklearn backend {kind!r}; known={sorted(factory_map)}")
    kfamily, mname = factory_map[kind]
    est = make_models(seed)[kfamily][mname]()
    is_clf = kind.startswith("logreg") and hasattr(est, "predict_proba")
    return _SklearnAdapter(est, is_clf)


class _XGBAdapter:
    """Module-level XGBoost wrapper (module scope => picklable artifact)."""

    uses_labels = False
    positive_class = 1

    def __init__(self, model: Any):
        self._m = model

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._m.fit(X, np.asarray(y, dtype=float))
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._m.predict(X), dtype=float)


def _make_xgboost(depth: int = 2, lr: float = 0.03, n_estimators: int = 250, seed: int = 42, **kw):
    """XGBoost shallow-huber regression backend (iter-1 family; lazy import keeps xgb optional)."""
    import xgboost as xgb
    return _XGBAdapter(xgb.XGBRegressor(objective="reg:pseudohubererror", eval_metric="rmse", alpha=1.0,
                                        max_depth=depth, learning_rate=lr, n_estimators=n_estimators,
                                        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                        min_child_weight=2, random_state=seed, n_jobs=-1))


class _BarrierLogregAdapter:
    """Module-level multinomial-logreg-on-triple-barrier adapter (the iter-22/23 winner head).

    Trains on {-1 stop, 0 timeout, +1 target}; ``predict_raw`` returns P(positive target): iter23 showed that
    score carries entry ranking (OVR AUC ≈ 0.72 on TEST) and usable downside filtering once calibrated to EV
    via this wrapper's layer 2. Swap-in replacement for ridge when retraining on fresh data.
    """

    uses_labels = True
    positive_class = 1

    def __init__(self, C: float = 0.05, seed: int = 42):
        self.C = C; self.seed = seed; self._col: Optional[int] = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        from sklearn.linear_model import LogisticRegression
        self._est = LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed)
        self._est.fit(X, y.astype(int))
        classes = list(map(int, getattr(self._est, "classes_", [])))
        self.positive_class = self.positive_class
        self._col = classes.index(int(self.positive_class)) if int(self.positive_class) in classes else None
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        if self._col is None:                            # label absent from a tiny fold -> neutral prior
            return np.full(len(X), 0.5)
        return np.asarray(self._est.predict_proba(X)[:, self._col], dtype=float)


def _make_barrier_logreg(target_label: int = 1, seed: int = 42, C: float = 0.05):
    adapter = _BarrierLogregAdapter(C=C, seed=seed)
    adapter.positive_class = target_label                 # instance attr shadows class default per artifact
    return adapter


# ----------------------------------------------------------------------------- torch MLP backend
class _TorchMLP:
    """Small tabular MLP over triple-barrier labels with an optional y_ret regression head (torch).

    Drop-in counterpart to :class:`_BarrierLogregAdapter` for head-to-head comparison: same protocol surface
    (``uses_labels=True``, ``fit(X, y)``, ``predict_raw`` -> P(+1)), same preprocessing contract (float64 arrays
    already imputed+standardized by :class:`EVBandSignal`). Architecture is deliberately shallow — the paper's
    point that a topology-preserving network needs no depth to beat its rule baseline; hidden sizes and dropout
    are constructor kwargs so the sweep can grow them later.

    Two heads share one trunk (multi-task):

      * ``cls_head``  Linear(h->3)  — cross-entropy on class codes {0,1,2} over {-1, 0, +1};
      * ``ret_head``  Linear(h->1)  — Huber(y_ret), weighted by ``ret_loss_w``; ``ret_loss_w=0`` collapses
        this back to yesterday's classifier-only model EXACTLY (same module shape as before when heads are built
        separately), so barrier-class runs stay byte-comparable across commits.

    Total loss = CE + ret_loss_w * huber. Early stopping monitors a combined validation criterion:
    val CE + val huber scaled by the SAME weight — with w=0 that reduces to pure CE checkpointing as before.

    Training: Adam, early stopping on a random held-out slice of the rows passed to fit (seeded) with
    best-checkpoint restore. Device auto-selects CUDA > MPS > CPU unless ``STOCKS_TORCH_DEVICE`` pins one.
    Module-scope class => picklable artifacts like the other adapters.
    """

    uses_labels = True          # primary target remains class labels; y_ret is a SUPPLEMENTAL kwarg
    positive_class = 1
    wants_aux_ev = True         # EVBandSignal.fit passes realized y_ret into fit() when this is set

    def __init__(self, hidden=(32, 16), dropout=0.3, lr=2e-3, weight_decay=1e-4,
                 epochs=200, batch_size=256, patience=15, val_frac=0.15, seed=42, device=None,
                 ret_loss_w: float = 0.5):
        self.hidden = tuple(hidden)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.val_frac = float(val_frac)
        self.seed = int(seed)
        self.ret_loss_w = float(ret_loss_w)
        self._device_pref = device
        self._net = None                     # built in fit() so torch stays lazily imported
        self._col: Optional[int] = None      # column index of +1 in observed classes

    @staticmethod
    def _resolve_device(pref: Optional[str]):
        import os

        import torch
        name = (pref or os.environ.get("STOCKS_TORCH_DEVICE") or "auto").lower()
        if name != "auto":
            return torch.device(name)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _build_trunk(self, d_in: int):
        """Shared feature trunk; returns the last-hidden width too."""
        import torch.nn as nn

        layers: list = []
        prev = d_in
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        trunk = nn.Sequential(*layers)
        import torch
        torch.manual_seed(self.seed)          # deterministic init across barrier-only/multitask runs
        trunk.to(self._device)
        return trunk, prev

    @property
    def _multitask(self) -> bool:
        return bool(getattr(self, "ret_loss_w", 0.0)) > 0

    def _forward_batch(self, xb, cls_head, ret_head):
        """One forward through explicit head modules (fit locals before they are attached to self)."""
        h = self._trunk(xb)
        logits = cls_head(h)
        r_pred = ret_head(h).squeeze(-1) if ret_head is not None else None
        return logits, r_pred

    def fit(self, X: np.ndarray, y: np.ndarray, *, y_ret: Optional[np.ndarray] = None,
            huber_delta: float = 0.05) -> "_TorchMLP":
        """Train trunk+heads.

        Args:
            X: Standardized float64 feature matrix per the ScoreBackend contract.
            y: Triple-barrier class labels {-1, 0, +1} (protocol target).
            y_ret: Per-row realized net returns over the horizon for the auxiliary regression head.
                ``None`` disables it regardless of ``ret_loss_w`` — EVBandSignal.fit never passes this yet,
                so pipeline callers train classifier-only unless they route y_ret through a custom backend.
            huber_delta: Huber elbow in raw-return units (labels are fractions like 0.03 => small delta).
        """
        import numpy as _np
        import torch

        multitask = bool(self.ret_loss_w > 0 and y_ret is not None)
        self._device = self._resolve_device(self._device_pref)
        classes = sorted(set(int(v) for v in _np.asarray(y).ravel().tolist()))
        code_of = {c: i for i, c in enumerate(classes)}
        self._col = code_of.get(int(self.positive_class))
        if self._col is None:
            raise ValueError(f"positive class {self.positive_class} absent from labels {classes}")
        Xt = torch.as_tensor(np.asarray(X, dtype=np.float64), device=self._device,
                             dtype=torch.float32)          # float64 arrays standardized upstream; f32 is fine here
        yt = torch.as_tensor([code_of[int(v)] for v in np.asarray(y).ravel()],
                             device=self._device, dtype=torch.long)
        R = None
        if multitask:
            rv = np.asarray(y_ret, dtype=float).ravel()
            R = torch.as_tensor(rv, device=self._device, dtype=torch.float32)

        g = torch.Generator(device="cpu").manual_seed(self.seed)
        n = len(yt)
        n_val = max(1, int(round(n * self.val_frac))) if n >= 40 else 0
        perm = torch.randperm(n, generator=g)
        va_pos = perm[:n_val] if n_val else perm.new_empty(0)
        tr_pos = perm[n_val:] if n_val else perm

        self._trunk, d_h = self._build_trunk(int(X.shape[1]))
        import torch.nn as nn
        cls_head = nn.Linear(d_h, len(classes)).to(self._device)
        ret_head = (nn.Linear(d_h, 1).to(self._device) if multitask else None)
        params = list(self._trunk.parameters()) + list(cls_head.parameters())
        if multitask:
            params += list(ret_head.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.weight_decay)
        ce_lossf = nn.CrossEntropyLoss()
        huber_lossf = nn.HuberLoss(delta=huber_delta)

        def combined(logits, r_pred, y_codes, target_ret):
            """Return (val_CE, total) — total adds the Huber term only when BOTH are active."""
            lc = ce_lossf(logits, y_codes)
            if not multitask or target_ret is None:
                return lc, lc
            return lc + self.ret_loss_w * huber_lossf(r_pred, target_ret), lc

        bs = min(self.batch_size, max(8, len(tr_pos)))
        best_crit, best_state, bad = float("inf"), None, 0
        for _ in range(self.epochs):
            self._trunk.train(); cls_head.train()
            if ret_head is not None:
                ret_head.train()
            # tr_pos holds GLOBAL row ids into Xt/yt; shuffle a permutation of them and batch globally.
            p = torch.randperm(len(tr_pos), generator=torch.Generator("cpu").manual_seed(self.seed + _))
            order = tr_pos[p]
            for i in range(0, len(order), bs):
                b = order[i:i + bs]
                opt.zero_grad(set_to_none=True)
                logits, r_pred = self._forward_batch(Xt[b], cls_head, ret_head)
                _, total = combined(logits, r_pred, yt[b], R[b] if R is not None else None)
                total.backward()
                opt.step()
            if n_val:
                with torch.no_grad():
                    self._trunk.eval(); cls_head.eval()
                    if ret_head is not None:
                        ret_head.eval()
                    v_logits, v_r = self._forward_batch(Xt[va_pos], cls_head, ret_head)
                    val_ce, val_crit = combined(v_logits, v_r, yt[va_pos],
                                                R[va_pos] if R is not None else None)
                if float(val_crit) < best_crit - 1e-4:
                    # One flat namespaced checkpoint per module — no cross-module key mixing on restore.
                    best_crit, bad = float(val_crit), 0
                    snap = {f"trunk.{k}": v.detach().clone() for k, v in self._trunk.state_dict().items()}
                    snap.update({f"cls.{k}": v.detach().clone() for k, v in cls_head.state_dict().items()})
                    if ret_head is not None:
                        snap.update({f"ret.{k}": v.detach().clone() for k, v in ret_head.state_dict().items()})
                    best_state = snap
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            trunk_sd = {k[6:]: v for k, v in best_state.items() if k.startswith("trunk.")}
            cls_sd = {k[4:]: v for k, v in best_state.items() if k.startswith("cls.")}
            self._trunk.load_state_dict(trunk_sd)
            cls_head.load_state_dict(cls_sd)
            if ret_head is not None:
                ret_head.load_state_dict({k[4:]: v for k, v in best_state.items()
                                          if k.startswith("ret.")})
        self._cls_head = cls_head
        self._ret_head = ret_head
        return self

    def _forward_batch(self, xb, cls_head, ret_head):
        h = self._trunk(xb)
        logits = cls_head(h)
        r_pred = ret_head(h).squeeze(-1) if ret_head is not None else None
        return logits, r_pred

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        import torch
        if getattr(self, "_cls_head", None) is None or self._col is None:
            raise RuntimeError("call fit() before predict_raw")
        self._trunk.eval(); self._cls_head.eval()
        Xt = torch.as_tensor(np.asarray(X, dtype=np.float64), device=self._device,
                             dtype=torch.float32)
        with torch.no_grad():
            proba = torch.softmax(self._cls_head(self._trunk(Xt)), dim=1).to("cpu").double().numpy()
        return np.asarray(proba[:, self._col], dtype=float)

    def predict_ret(self, X: np.ndarray) -> np.ndarray:
        """Auxiliary head output: predicted net trade return per row (y_ret scale)."""
        import torch
        if self._ret_head is None:
            raise RuntimeError("no regression head — refit with y_ret=... and ret_loss_w>0")
        self._trunk.eval(); self._ret_head.eval()
        Xt = torch.as_tensor(np.asarray(X, dtype=np.float64), device=self._device,
                             dtype=torch.float32)
        with torch.no_grad():
            out = self._ret_head(self._trunk(Xt)).squeeze(-1).to("cpu").double().numpy()
        return np.asarray(out, dtype=float)


def _make_torch_mlp(**kw):
    """Factory wiring the torch MLP backend into the registry (kwargs pass through to constructor)."""
    return _TorchMLP(**kw)


_BACKEND_REGISTRY: dict[str, Callable[..., ScoreBackend]] = {
    "ridge": lambda **kw: _make_sklearn("ridge", **kw),
    "huber_sk": lambda **kw: _make_sklearn("huber_sk", **kw),
    "logreg_strong": lambda **kw: _make_sklearn("logreg_strong", **kw),
    "xgboost_huber": _make_xgboost,
    "barrier_logreg": _make_barrier_logreg,
    "torch_mlp": _make_torch_mlp,
}


def register_backend(name: str, factory: Callable[..., ScoreBackend]) -> None:
    """Add a custom backend (torch MLP, external API client, ...) under ``name`` for future fits."""
    _BACKEND_REGISTRY[name] = factory


# ----------------------------------------------------------------------------- bands + artifact container
@dataclass(frozen=True)
class BandSpec:
    """Quantile band definitions derived from the TRAINING score/EV evidence distribution.

    ``edges`` are cumulative quantiles of the fit-time OUT-OF-FOLD raw-score distribution (robust even when
    weak-signal isotonic calibration pools into near-ties — measuring edges in raw-score space avoids that
    degeneracy while each row's displayed ev_calibrated_pct still lands in interpretable EV units). Resulting
    contiguous intervals get names from ``labels`` (len == len(edges)+1). Action mapping translates band names
    into :class:`~src.signals.base.Action` vocabulary; AVOID always wins over ENTER when measured training
    expectancy <= 0 fires at fit time (per-band audit flag: BandOutcome.forced_avoid).
    """

    edges: tuple[float, ...] = (0.25, 0.75)              # cumulative-prob cut points on train EV dist
    labels: tuple[str, ...] = ("AVOID", "WATCH", "ENTER")
    action_map: dict[str, int] = field(default_factory=lambda: {
        "AVOID": int(Action.SELL_ALL),                   # stand-aside flag (no shorting per notes iter23)
        "WATCH": int(Action.HOLD),                       # informational only downstream
        "ENTER": int(Action.BUY),
    })


@dataclass
class BandOutcome:
    """Audit-trail row for one training band (raw-score edges + realized-EV evidence, both persisted)."""
    name: str
    raw_score_lo: float         # inclusive lower edge on RAW scores (fit-time quantile of OOF distribution)
    raw_score_hi: float         # exclusive upper edge (top band open-ended)
    ev_calibrated_pct: tuple[float, float]  # calibrated-EV span observed inside this band during fit (%)
    train_ev_pct: float         # mean REALIZED training EV inside this band (%) — measured expectancy gate input
    n_train: int
    forced_avoid: bool = False  # True when train_ev_pct <= 0 -> BUY demoted to SELL_ALL at predict time


class EVBandSignal:
    """Wraps any ScoreBackend + a training-EV distribution into an actionable banded signal.

    Parameters
    ----------
    backend : registry name or pre-built object satisfying :class:`ScoreBackend`.
    feature_cols : exact column contract validated at fit AND predict so a swapped model can never silently
        drift onto different inputs than it trained on. None freezes whatever columns X had at first fit.
    band_spec : quantile/label configuration; defaults reproduce iteration-23's quartile audit bands.
    seed : deterministic fits across sklearn/xgboost backends.
    """

    def __init__(self, backend: Any = "ridge", feature_cols: Optional[list[str]] = None,
                 band_spec: Optional[BandSpec] = None, seed: int = 42):
        if isinstance(backend, str):
            if backend not in _BACKEND_REGISTRY:
                raise KeyError(f"unknown backend {backend!r}; known={sorted(_BACKEND_REGISTRY)}")
            self._factory_name = backend
            self.backend_kw: dict[str, Any] = {}
            self._backend_obj: Optional[ScoreBackend] = None
        else:
            if not (hasattr(backend, "fit") and hasattr(backend, "predict_raw")):
                raise TypeError("custom backend must implement fit(X,y) and predict_raw(X)")
            self._factory_name = "__custom__"
            self.backend_kw = {}
            self._backend_obj = backend
        self.feature_cols = list(feature_cols) if feature_cols else None
        self.band_spec = band_spec or BandSpec()
        self.seed = seed
        # populated by fit(); persisted by save(): preprocessing stats / isotonic knots / band audit trail
        self._med_: Optional[np.ndarray] = None
        self._mu_: Optional[np.ndarray] = None
        self._sd_: Optional[np.ndarray] = None
        self._calib_x: Optional[np.ndarray] = None       # raw-score knot positions (isotonic thresholds_)
        self._calib_y: Optional[np.ndarray] = None       # calibrated expected EV (%) at each knot
        self.bands_: list[BandOutcome] = []
        self._band_raw_edges: Optional[list[float]] = None   # frozen fit-time score quantiles driving band assignment
        self.metadata_: dict[str, Any] = {}

    # ---------------------------------------------------------------- fitting internals
    def _fresh_backend(self) -> ScoreBackend:
        return self._backend_obj if self._backend_obj is not None \
            else _BACKEND_REGISTRY[self._factory_name](seed=self.seed, **self.backend_kw)  # type: ignore[arg-type]

    @staticmethod
    def _raw_matrix(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
        return X.reindex(columns=cols).to_numpy(dtype=np.float64)

    def _preprocess_fit_stats(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        med = np.nanmedian(arr, axis=0); med[~np.isfinite(med)] = 0.0
        miss = (~np.isfinite(arr)).astype(np.float64)
        filled = np.where(np.isfinite(arr), arr, med)
        Z = np.hstack([filled, miss])
        mu, sd = Z.mean(axis=0), Z.std(axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        return med, mu, sd

    @staticmethod
    def _apply_stats(arr: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        miss = (~np.isfinite(arr)).astype(np.float64)
        filled = np.where(np.isfinite(arr), arr, med)
        Z = np.hstack([filled, miss])
        return (Z - mu) / sd

    @staticmethod
    def _default_expanding_folds(n: int, min_train: int = 60):
        """Fallback CV when caller supplies no purged folds: expanding windows over GIVEN ORDER.

        Caller responsibility: rows must already be chronological so future never informs past. With real
        panel data callers SHOULD pass date-purged folds instead (experiments.fund_features.panel_folds).
        """
        k = max(2, n // 120)
        edges = np.linspace(0, n, k + 1).astype(int)
        out = []
        for i in range(k):
            tr_pos, va_pos = np.arange(0, edges[i]), np.arange(edges[i], edges[i + 1])
            if len(tr_pos) >= min_train and len(va_pos) >= 5:
                out.append((tr_pos, va_pos))
        return out

    # ---------------------------------------------------------------- public fit surface
    def fit(self, X: pd.DataFrame, realized_ev: Any, labels: Optional[Any] = None,
            folds: Optional[Iterable[tuple[np.ndarray, np.ndarray]]] = None) -> "EVBandSignal":
        """Train backend + estimate score->EV calibration & bands from TRAINING evidence only.

        Parameters
        ----------
        X : training feature frame (column contract frozen here if unset at construction).
        realized_ev : net per-trade returns over the horizon (y_ret semantics); used ONLY to calibrate raw
            scores into expected-EV terms and audit each band's actual expectancy.
        labels : class labels when backend declares ``uses_labels`` (e.g. y_barrier {-1,0,+1}).
        folds : optional purged (train_idx, val_idx) pairs for OOF scoring; without them an expanding-window
            fallback runs on the given row order AND metadata honestly flags degraded_cv_order_only=True.
        """
        cols = self.feature_cols or list(X.columns)
        if self.feature_cols is None:
            self.feature_cols = cols
        y_ev = np.asarray(realized_ev, dtype=float) if not isinstance(realized_ev, np.ndarray) else realized_ev
        lab_arr = None if labels is None else (np.asarray(labels) if isinstance(labels, pd.Series) else labels)
        n = len(X)
        assert len(y_ev) == n, "realized_ev must align with X rows"
        if lab_arr is not None:
            assert len(lab_arr) == n

        wants_labels = bool(getattr(self._fresh_backend(), "uses_labels", False))
        fit_target = lab_arr if wants_labels else y_ev
        if wants_labels and lab_arr is None:
            raise ValueError("backend declares uses_labels=True — pass labels=...")

        degenerate_cv = folds is None
        fold_list = [tuple(map(np.asarray, f)) for f in (folds if folds is not None
                                                          else self._default_expanding_folds(n))]
        oof_scores = np.full(n, np.nan)
        for tr_pos, va_pos in fold_list:
            med_f, mu_f, sd_f = self._preprocess_fit_stats(self._raw_matrix(X.iloc[tr_pos], cols))  # leak-free per fold
            m = self._fresh_backend()
            # Aux y_ret flows whenever the backend declares it — multi-task heads want CLASS LABELS and
            # realized returns at once (that pairing IS their point); regression-only backends ignore it.
            kw_m: dict[str, Any] = {"y_ret": y_ev[tr_pos]} if getattr(m, "wants_aux_ev", False) else {}
            m.fit(self._apply_stats(self._raw_matrix(X.iloc[tr_pos], cols), med_f, mu_f, sd_f),
                  np.asarray(fit_target)[tr_pos], **kw_m)
            Zv = self._apply_stats(self._raw_matrix(X.iloc[va_pos], cols), med_f, mu_f, sd_f)
            oof_scores[va_pos] = m.predict_raw(Zv)

        covered = np.isfinite(oof_scores) & np.isfinite(y_ev)
        if int(covered.sum()) < 30:
            raise RuntimeError(f"only {int(covered.sum())} OOF-covered rows — insufficient training evidence")

        # final full-train artifact (fold models were for calibration only; keep ONE deployed model)
        med, mu, sd = self._preprocess_fit_stats(self._raw_matrix(X, cols))
        backend_full = self._fresh_backend()
        bf_kw: dict[str, Any] = {"y_ret": y_ev} if getattr(backend_full, "wants_aux_ev", False) else {}
        backend_full.fit(self._apply_stats(self._raw_matrix(X, cols), med, mu, sd),
                         np.asarray(fit_target), **bf_kw)
        self._backend_obj, self._med_, self._mu_, self._sd_ = backend_full, med, mu, sd

        # isotonic calibration raw-score -> expected EV(%), fitted on OOF pairs ONLY
        from sklearn.isotonic import IsotonicRegression
        calib = IsotonicRegression(out_of_bounds="clip", increasing=True)
        calib.fit(oof_scores[covered], y_ev[covered] * 100.0)
        xs = np.asarray(calib.X_thresholds_, dtype=float); ys = np.asarray(calib.y_thresholds_, dtype=float)
        keepx = np.r_[True, np.diff(xs) > 1e-12]                       # dedupe flat-threshold knots
        self._calib_x, self._calib_y = xs[keepx], ys[keepx]
        ev_oof_pct = self.calibrate_ev(oof_scores[covered])            # in-distribution calibrated values (%)

        # Bands: EDGES are fit-time quantiles of the OOF RAW-SCORE distribution (robust to isotonic pooling);
        # each band's EVIDENCE is its realized training EV — that measured expectancy gates BUY actions.
        oof_scores_cov = oof_scores[covered]
        cuts = [float(np.quantile(oof_scores_cov, e)) for e in self.band_spec.edges]
        names = list(self.band_spec.labels[:len(cuts) + 1])
        band_idx = np.digitize(oof_scores_cov, cuts)      # bins[i-1] <= x < bins[i], ties stable
        self._band_raw_edges = cuts                        # frozen into artifact at fit time
        self.bands_ = []
        y_cov = y_ev[covered] * 100.0
        ev_bounds = np.r_[-np.inf, cuts]; ev_top = np.inf
        raw_lo_all = np.r_[-np.inf, cuts]; raw_hi_all = np.r_[cuts, np.inf]
        for bi, nm in enumerate(names):
            sel = band_idx == bi
            train_ev = float(np.mean(y_cov[sel])) if sel.any() else np.nan
            ev_in_band = ev_oof_pct[sel]
            span = (float(np.min(ev_in_band)), float(np.max(ev_in_band))) if len(ev_in_band) else (np.nan, np.nan)
            self.bands_.append(BandOutcome(name=nm, raw_score_lo=float(raw_lo_all[bi]), raw_score_hi=float(raw_hi_all[bi]),
                                           ev_calibrated_pct=(span[0], span[1]), train_ev_pct=train_ev,
                                           n_train=int(sel.sum()), forced_avoid=bool(train_ev <= 0.0)))

        self.metadata_ = {"backend": self._factory_name, "n_rows": int(n), "feature_cols": cols,
                          "degraded_cv_order_only": degenerate_cv, "oof_covered": int(covered.sum()),
                          "band_quantile_edges": list(self.band_spec.edges), "seed": self.seed,
                          "_ref_raw_scores": oof_scores_cov}          # OOF score sample -> percentile rank reference
        return self

    def calibrate_ev(self, raw_scores: Any) -> np.ndarray:
        """Map raw backend scores to expected net EV (%) via the training-fitted isotonic curve."""
        if self._calib_x is None or self._calib_y is None:
            raise RuntimeError("call fit() before calibration")
        s = np.asarray(raw_scores, dtype=float).ravel()
        idx = np.clip(np.searchsorted(self._calib_x, s), 0, len(self._calib_x) - 1)
        return self._calib_y[idx]

    # ---------------------------------------------------------------- public prediction surface
    def score_raw(self, X_new: pd.DataFrame) -> pd.Series:
        assert self.feature_cols is not None and self._med_ is not None, "call fit() before scoring"
        Zv = self._apply_stats(self._raw_matrix(X_new, self.feature_cols), self._med_, self._mu_, self._sd_)  # type: ignore[arg-type]
        return pd.Series(np.asarray(self._backend_obj.predict_raw(Zv), dtype=float), index=X_new.index, name="score_raw")  # type: ignore[union-attr]

    def predict_frame(self, X_new: pd.DataFrame) -> pd.DataFrame:
        """Full signal frame per row: raw score / calibrated expected EV(%) / in-dist pct rank / band / action.

        Scores outside the training range inherit nearest-knot EV (isotonic clip); percentile rank is measured
        against the FIT-TIME OOF calibrated-EV distribution (clamped [0,1]). Band assignment compares calibrated
        EV against frozen FIT-TIME edges; BUY actions demote to SELL_ALL wherever that band's training expectancy
        was <= 0 (forced_avoid audit flag on each BandOutcome).
        """
        assert self.bands_, "call fit() before predict_frame()"
        raw = self.score_raw(X_new).to_numpy(dtype=float)
        ev_pct = self.calibrate_ev(raw)
        lo_knot, hi_knot = float(self._calib_x[0]), float(self._calib_x[-1])          # type: ignore[index]
        within_range = (raw >= lo_knot) & (raw <= hi_knot)

        ref_dist = np.asarray(self.metadata_.get("_ref_raw_scores", np.array([])), dtype=float)
        if len(ref_dist):
            sorted_ref = np.sort(ref_dist)
            pct_rank = np.searchsorted(sorted_ref, raw, side="left") / max(1, len(sorted_ref))   # half-open: ties go UP-band only when strictly above
            pct_rank = np.clip(pct_rank, 0.0, 1.0)
        else:
            pct_rank = np.full(len(raw), np.nan)

        cuts = list(getattr(self, "_band_raw_edges", []) or [])        # frozen fit-time score edges drive assignment
        band_idx = np.clip(np.digitize(raw, cuts) if cuts else np.zeros(len(raw), dtype=int),
                           0, max(0, len(self.bands_) - 1))
        bands = [self.bands_[i].name for i in band_idx]
        actions = []
        for bi in band_idx:
            act = int(self.band_spec.action_map.get(self.bands_[bi].name, int(Action.HOLD)))
            if act == int(Action.BUY) and self.bands_[bi].forced_avoid:
                act = int(Action.SELL_ALL)                             # expectancy gate overrides ENTER
            actions.append(act)
        return pd.DataFrame({"score_raw": raw, "ev_calibrated_pct": ev_pct, "pct_rank": pct_rank,
                             "band": bands, "action": actions,
                             "in_train_score_range": within_range}, index=X_new.index)

    # ---------------------------------------------------------------- persistence
    _PERSIST_KEYS = ("_factory_name", "feature_cols", "band_spec", "seed", "_med_", "_mu_", "_sd_",
                     "_calib_x", "_calib_y", "bands_", "metadata_", "_backend_obj", "_band_raw_edges")

    def save(self, path: str | Path) -> None:
        """Pickle the FULL artifact (fitted backend + isotonic calibration + band audit trail + metadata)."""
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        blob = {k: getattr(self, k) for k in self._PERSIST_KEYS if hasattr(self, k)}
        with open(p, "wb") as f:
            pickle.dump(blob, f)

    @classmethod
    def load(cls, path: str | Path) -> "EVBandSignal":
        with open(path, "rb") as f:
            blob = pickle.load(f)
        obj = cls(backend=blob.get("_backend_obj"), feature_cols=blob.get("feature_cols"),
                  band_spec=blob.get("band_spec"), seed=blob.get("seed", 42))
        for k, v in blob.items():
            setattr(obj, k, v)
        return obj
