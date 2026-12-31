"""Primary direct-EV indicator heads — committed 2026-12-30 after >= 2024 sandbox walk-forward validation.

Two heads are production-primary for stretched-entry signals; everything else in
``data/models/ev_reg_*.pkl`` is research-grade:

* ``momentum_long_s1``   — ev_reg_gbdt_huber_momentum_s1.pkl  (PRUNED 56-col contract fit)
                           fires when predicted net trade EV > 0.
* ``reversion_buy_s1.5`` — ev_reg_gbdt_huber_reversion_s1.5.pkl (FULL 78-col build)
                           fires when predicted net trade EV > 0.

Validation of record (scripts/run_ev_walkforward_sandbox.py, data/sandbox_reports/):
expanding quarterly folds from 2024-01-01 over NVDA/AMD/AMZN/META/AAPL/MSFT/GOOGL,
real OHLCV fills at next close with 10 bps slippage + $1/order, point-in-time market
views per fold. Per-account annualised Sharpe ~0.90 (momentum) / ~0.75 (reversion),
mean total return +8.0pp / +6.0pp per quarter-account vs same-window buyhold control
+6.6pp. Margins rules (τ = bias + k·σ_err) were NOT promoted: they cut fills without
adding risk-adjusted edge on this era. Caveats carried forward: single-era evidence,
7-ticker sample; multi-era replication required before sizing beyond research stakes.

Usage::

    from src.signals.primary_heads import load_primary_head, score_frame

    head = load_primary_head("momentum_long_s1")        # cached after first call
    pred_ev = score_frame(head, feature_df)             # pd.DataFrame aligned to head.feature_cols
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "data" / "models"

FIRE_THRESHOLD_DEFAULT = 0.0   # rule of record: predicted EV > 0 (margin τ variants rejected — see module docstring)


@dataclass(frozen=True)
class PrimaryHead:
    """A deployable direct-EV regression head with its firing contract."""

    name: str                       # registry key, e.g. "momentum_long_s1"
    artifact_path: Path
    track: str                      # "momentum" | "reversion"
    threshold_sigma: float          # setup z-threshold the dataset was built at (informational)
    fire_threshold: float           # predicted EV cut; default 0.0
    _feature_cols: tuple[str, ...]
    _med: np.ndarray
    _mu: np.ndarray
    _sd: np.ndarray
    _model: Any

    def predict_ev(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted net trade return (y_ret scale, costs included) for rows in ``df``.

        Args:
            df: Feature frame containing every column in :attr:`feature_cols`
                (missing entries raise; we never silently fill — training-time NaNs were
                median-imputed and saved as ``_med``, so callers must supply raw values).

        Returns:
            Float array of predicted EV per row, same order as input.
        """
        missing = [c for c in self._feature_cols if c not in df.columns]
        if missing:
            raise KeyError(f"{self.name}: feature columns absent from frame: {missing}")
        arr = np.asarray(df[list(self._feature_cols)].to_numpy(dtype=np.float64))
        filled = np.where(np.isfinite(arr), arr, self._med)      # train-fitted imputation only
        return np.asarray(self._model.predict((filled - self._mu) / self._sd), dtype=float)

    @property
    def feature_cols(self) -> tuple[str, ...]:
        return self._feature_cols


_CACHE: dict[str, PrimaryHead] = {}

_HEAD_ARTIFACTS: dict[str, dict[str, Any]] = {
    "momentum_long_s1": {
        "artifact_path": MODELS_DIR / "ev_reg_gbdt_huber_momentum_s1.pkl",
        "track": "momentum",
        "threshold_sigma": 1.0,
    },
    "reversion_buy_s1.5": {
        "artifact_path": MODELS_DIR / "ev_reg_gbdt_huber_reversion_s1.5.pkl",
        "track": "reversion",
        "threshold_sigma": 1.5,
    },
}


def load_primary_head(name: str, fire_threshold: float = FIRE_THRESHOLD_DEFAULT) -> PrimaryHead:
    """Load (and memoise) a committed primary head by registry name.

    Args:
        name: One of :data:`_HEAD_ARTIFACTS` keys ("momentum_long_s1" | "reversion_buy_s1.5").
        fire_threshold: EV cut for firing decisions; default 0.0 per validation of record.

    Returns:
        Ready-to-use :class:`PrimaryHead`.
    """
    if name in _CACHE:
        return _CACHE[name]
    if name not in _HEAD_ARTIFACTS:
        raise KeyError(f"unknown primary head '{name}'; known: {sorted(_HEAD_ARTIFACTS)}")
    spec = dict(_HEAD_ARTIFACTS[name])
    path: Path = spec.pop("artifact_path")
    if not path.exists():
        raise FileNotFoundError(
            f"{name}: artifact missing at {path}. Rebuild via the sigma-sweep notebook fits "
            "(notebooks/sigma_cfg_mom1_rev2p5.ipynb) — these heads are frozen TRAIN-era models."
        )
    with open(path, "rb") as f:
        art = pickle.load(f)
    head = PrimaryHead(
        name=name,
        artifact_path=path,
        fire_threshold=fire_threshold,
        _feature_cols=tuple(str(c) for c in art["feature_cols"]),
        _med=np.asarray(art["_med_"], dtype=np.float64),
        _mu=np.asarray(art["_mu_"], dtype=np.float64),
        _sd=np.asarray(art["_sd_"], dtype=np.float64),
        _model=art["_backend_obj"],
        **spec,
    )
    _CACHE[name] = head
    return head


def score_frame(head: PrimaryHead, df: pd.DataFrame) -> np.ndarray:
    """Convenience wrapper mirroring the module-level API used by callers."""
    return head.predict_ev(df)
