"""Primary direct-EV indicator heads — mega-cap-tech sector models, trained on that universe only.

Canonical artifact home is ``src/signals/models/*.pkl`` with the registry at
``registry.json`` beside them; train/retrain new sectors via ``scripts/train_sector_head.py``
(the ``ticker-intake`` skill documents the full backfill -> retrain workflow).

Two heads are production-primary for stretched-entry signals; research-grade variants
remain under ``data/models/ev_reg_*.pkl``:

* ``mega_cap_tech.momentum`` — mega_cap_tech_momentum_s1_ev_gbdt_huber.pkl (PRUNED 56-col fit),
                               z_20 > +1.0sigma setups, fires when predicted net trade EV > 0.
* ``mega_cap_tech.reversion`` — mega_cap_tech_reversion_s1p5_ev_gbdt_huber.pkl (FULL-78 build),
                               z_20 < -1.5sigma setups, same pred-EV > 0 rule.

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
MODELS_DIR = Path(__file__).resolve().parent / "models"          # canonical artifact home (tracked)
REGISTRY_PATH = MODELS_DIR / "registry.json"


@dataclass(frozen=True)
class PrimaryHead:
    """A deployable direct-EV regression head with its firing contract."""

    name: str                       # registry key, e.g. "mega_cap_tech.momentum"
    sector: str                     # universe the model was trained on, e.g. "mega_cap_tech"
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

# Rule of record: predicted EV > 0 fires (margin tau variants tested and rejected —
# .agents/notes/primary_ev_heads_committed.md).
FIRE_THRESHOLD_DEFAULT = 0.0


def _registry() -> dict[str, Any]:
    import json
    return json.loads(REGISTRY_PATH.read_text())


def list_primary_heads() -> dict[str, dict[str, Any]]:
    """Flat view of every committed head across sectors: key -> registry fields.

    Returns:
        Mapping keyed ``"{sector}.{track}"`` with sector/track/artifact/fire_rule etc.
    """
    out: dict[str, dict[str, Any]] = {}
    for sector, spec in _registry().get("sectors", {}).items():
        for track, tspec in spec.get("tracks", {}).items():
            out[f"{sector}.{track}"] = {"sector": sector, **tspec}
    return out


def load_primary_head(name: str, fire_threshold: float = FIRE_THRESHOLD_DEFAULT) -> PrimaryHead:
    """Load (and memoise) a committed primary head by ``"{sector}.{track}"`` key.

    Args:
        name: Registry key, e.g. "mega_cap_tech.momentum" or "mega_cap_tech.reversion"
              (see :func:`list_primary_heads`; legacy aliases momentum_long_s1 /
              reversion_buy_s1.5 still resolve).
        fire_threshold: EV cut for firing decisions; default 0.0 per validation of record.

    Returns:
        Ready-to-use :class:`PrimaryHead`.
    """
    if name in _CACHE:
        return _CACHE[name]
    aliases = {"momentum_long_s1": "mega_cap_tech.momentum", "reversion_buy_s1.5": "mega_cap_tech.reversion"}
    key = aliases.get(name, name)
    heads = list_primary_heads()
    if key not in heads:
        raise KeyError(f"unknown primary head '{name}'; known: {sorted(heads)}")
    spec = dict(heads[key])
    sector: str = spec.pop("sector")
    path: Path = MODELS_DIR / spec.pop("artifact")
    if not path.exists():
        raise FileNotFoundError(
            f"{name}: artifact missing at {path}. Retrain via scripts/train_sector_head.py "
            "(see the ticker-intake skill) or restore from version control."
        )
    with open(path, "rb") as f:
        art = pickle.load(f)
    track_meta = spec  # remaining registry fields (spec/feature_set/head/fire_rule/...)
    head = PrimaryHead(
        name=key,
        sector=sector,
        artifact_path=path,
        fire_threshold=fire_threshold,
        track=str(track_meta.get("track", key.split(".")[-1])),
        threshold_sigma=float((track_meta.get("spec") or {}).get("threshold_sigma", float("nan"))),
        _feature_cols=tuple(str(c) for c in art["feature_cols"]),
        _med=np.asarray(art["_med_"], dtype=np.float64),
        _mu=np.asarray(art["_mu_"], dtype=np.float64),
        _sd=np.asarray(art["_sd_"], dtype=np.float64),
        _model=art["_backend_obj"],
    )
    _CACHE[key] = head
    return head


def score_frame(head: PrimaryHead, df: pd.DataFrame) -> np.ndarray:
    """Convenience wrapper mirroring the module-level API used by callers."""
    return head.predict_ev(df)
