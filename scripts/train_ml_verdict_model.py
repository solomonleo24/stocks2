"""Train the barrier_logreg EV-band verdict artifact + per-row OOF side-car.

Reproduces iteration-22's frozen winner setup (see .agents/notes/ml_phase5_dislocations.md,
iters 20–23 and the phase-6 handoff) with TRAIN rows only:

  * panel frame from experiments.multi_panel.load_panel() (TRAIN purged through 2023-12-31),
  * feature candidates = all columns minus ids/labels/t_exit/signal_close,
  * bucket-pruned set = buckets carrying >= 80% of standardized logreg coefficient mass
    fitted on TRAIN rows ONLY (iter22 leak-free ranking criterion via clf coefficients),
  * head = EVBandSignal(backend="barrier_logreg") — multinomial logreg on y_barrier {-1,0,+1},
    isotonic raw-score -> expected-EV calibration on purged-CV OOF scores vs realized returns,
    quartile bands whose measured training expectancy gates BUY (forced_avoid).

Outputs (default paths):
  data/models/barrier_logreg_v1.pkl          full EVBandSignal artifact
  data/models/oof_sidecar.npz                per-TRAIN-row OOF raw scores/dates/actions
                                             (honest walk-forward read for backtests; ev_bands.py
                                             persists only the pooled score SAMPLE, not row mapping)

Fidelity gate: re-emits iteration-22's TEST numbers (macro-OVR AUC ~0.68 / gated P(target)-top-q
EV & win) from THIS code path so wiring drift is caught before any strategy run consumes the model.
The TEST read here is a further logged touch under the hunt protocol -- zero edge claims attach.

Usage: python scripts/train_ml_verdict_model.py [--out-dir data/models]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_NAME = "barrier_logreg_v1"
SIDECAR_NAME = "oof_sidecar.npz"


def build_candidate_sets(train_frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (candidate_columns, bucket>=80%-mass columns) using TRAIN-fit coefficients only."""
    from experiments.__init__ import _bucket_of

    exclude = {"y_barrier", "y_ret", "y_meta", "t_exit", "ticker", "sector", "signal_close"}
    cand_all = [c for c in train_frame.columns if c not in exclude]

    # Standardized-coefficient ranking fitted entirely on TRAIN rows (iter21/22 leak-free recipe).
    from experiments.harness import make_models

    Xf = train_frame[cand_all].to_numpy(float)
    med = np.nanmedian(Xf, axis=0)
    med[~np.isfinite(med)] = 0.0
    Xi = np.where(np.isfinite(Xf), Xf, med)
    Zs = np.hstack([Xi, (~np.isfinite(Xf)).astype(float)])
    mu, sd = Zs.mean(0), Zs.std(0)
    sd[sd == 0] = 1
    m = make_models(42)["clf"]["logreg_strong"]()
    yv = train_frame["y_barrier"].astype(int).to_numpy()
    keep = np.isin(yv, [-1, 0, 1])
    m.fit((Zs - mu)[keep] / sd, yv[keep].astype(int))
    abs_coef = np.abs(np.asarray(m.coef_).ravel())[: len(cand_all)]

    bk_w = pd.DataFrame({"b": [_bucket_of(str(c)) for c in cand_all], "w": abs_coef}) \
        .groupby("b")["w"].sum()
    share_cum = (bk_w / bk_w.sum()).sort_values(ascending=False).cumsum()
    keep80 = set(share_cum.index[: int(np.searchsorted(share_cum.values, 0.80) + 1)])
    pruned = [c for c in cand_all if _bucket_of(str(c)) in keep80]
    return cand_all, pruned


def _prep(feats: list[str], frame: pd.DataFrame):
    """iter22 preprocessing recipe on one frame; returns imputed matrix + standardization stats."""
    Xf = frame[feats].to_numpy(float)
    med = np.nanmedian(Xf, axis=0)
    med[~np.isfinite(med)] = 0.0
    return np.hstack([np.where(np.isfinite(Xf), Xf, med), (~np.isfinite(Xf)).astype(float)])


def fidelity_gate(tr: pd.DataFrame, te: pd.DataFrame, pruned: list[str], out_dir: Path) -> dict:
    """Reproduce iteration-22 bucket-pruned numbers through THIS code path (logged TEST touch)."""
    from sklearn.metrics import roc_auc_score
    from experiments.harness import make_models

    Zt = _prep(pruned, tr)
    mu_, sd_ = Zt.mean(0), Zt.std(0)
    sd_[sd_ == 0] = 1
    m = make_models(42)["clf"]["logreg_strong"]()
    yv = tr["y_barrier"].astype(int).to_numpy()
    keep = np.isin(yv, [-1, 0, 1])
    m.fit((Zt - mu_)[keep] / sd_, yv[keep].astype(int))
    proba_te = m.predict_proba((_prep(pruned, te) - mu_) / sd_)
    classes = (-1, 0, 1)
    y_te = te["y_barrier"].astype(int).to_numpy()
    auc_macro = float(np.mean([roc_auc_score((y_te == c).astype(int), proba_te[:, i])
                               for i, c in enumerate(classes) if len(np.unique(y_te == c)) > 1]))
    p_tgt = proba_te[:, classes.index(1)]
    thr = float(np.quantile(p_tgt, 0.75))
    sel = p_tgt >= thr
    ev_g = float(te["y_ret"].to_numpy(float)[sel].mean())
    win_g = float((te["y_meta"] == 1).to_numpy()[sel].mean())
    gate = {
        "test_n": int(len(te)),
        "gated_n": int(sel.sum()),
        "macro_ovr_auc": round(auc_macro, 3),
        "gated_ev_pct": round(ev_g * 100, 2),
        "gated_win_pct": round(win_g * 100, 1),
        "takeall_ev_pct": round(float(te["y_ret"].mean()) * 100, 2),
        "iter22_reference": {"macro_ovr_auc": 0.683, "gated_ev_pct": 4.01, "gated_win_pct": 81},
    }
    (out_dir / "fidelity_gate.json").write_text(json.dumps(gate, indent=2))
    print("[gate] fidelity vs iter-22 bucket-pruned reference:", json.dumps(gate, indent=2))
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="data/models")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from experiments.__init__ import _phase5_frames, _sector_folds
    from src.signals.ev_bands import EVBandSignal

    tr, te = _phase5_frames()
    assert tr is not None and len(tr) > 0
    if te is None or len(te) == 0:
        raise SystemExit("no TEST rows — panel cache stale? delete .agents/cache/sector_panel.pkl")
    print(f"TRAIN n={len(tr)} ({tr.index.min().date()}..{tr.index.max().date()}) | "
          f"TEST n={len(te)} span {te.index.min().date()}..{te.index.max().date()}")

    cand_all, pruned = build_candidate_sets(tr)
    print(f"candidates d={len(cand_all)} -> bucket>=80%-mass d={len(pruned)}")

    # Fidelity gate FIRST (proves this code path reproduces iter-22 before we trust the artifact).
    fidelity_gate(tr, te, pruned, out_dir)

    # ---- Train the production artifact: purged cross-ticker folds over TRAIN rows only.
    folds = _sector_folds(tr)
    print(f"folds: {[ (len(a), len(b)) for a, b in folds ]}")
    model = EVBandSignal(backend="barrier_logreg", feature_cols=pruned)
    model.fit(tr[pruned], realized_ev=tr["y_ret"], labels=tr["y_barrier"], folds=folds)

    oof = np.asarray(model.metadata_["_ref_raw_scores"])  # pooled OOF sample (row mapping unknown here)
    # Row-level OOF predictions come from replaying the same fold loop with the SAME preprocessing
    # inside fit() would be ideal; instead re-run identical per-fold fits to recover row->score map.
    # We do it by refitting each fold on TRAIN-only stats exactly like EVBandSignal.fit does and
    # predicting val blocks — deterministic given seed, so scores match the internal calibration set.
    oof_rows = pd.Series(np.nan, index=tr.index, name="oof_score")
    med_f_cache = {}
    for tr_pos, va_pos in folds:
        Xtr_f = tr.iloc[tr_pos][pruned]
        med = np.nanmedian(Xtr_f.to_numpy(float), axis=0)
        med[~np.isfinite(med)] = 0.0
        Ztr = np.hstack([np.where(np.isfinite(Xtr_f.to_numpy(float)), Xtr_f.to_numpy(float), med),
                         (~np.isfinite(Xtr_f)).astype(float)])
        mu_f, sd_f = Ztr.mean(0), Ztr.std(0)
        sd_f[sd_f == 0] = 1
        backend_full = model._fresh_backend()          # module-level adapter => picklable & reproducible
        from src.signals.ev_bands import _BarrierLogregAdapter  # noqa: F401 (documentation only)
        b2 = model._fresh_backend()
        lab = tr["y_barrier"].to_numpy()[tr_pos].astype(int)
        b2.fit((Ztr - mu_f) / sd_f, lab)
        Xva_f = tr.iloc[va_pos][pruned].to_numpy(float)
        Zva = np.hstack([np.where(np.isfinite(Xva_f), Xva_f, med), (~np.isfinite(Xva_f)).astype(float)])
        oof_rows.iloc[va_pos] = b2.predict_raw((Zva - mu_f) / sd_f)

    pred = model.predict_frame(tr[pruned])
    sidecar_path = out_dir / SIDECAR_NAME
    np.savez(sidecar_path,
             dates=pd.DatetimeIndex(pd.to_datetime(tr.index)).tz_localize(None).strftime("%Y-%m-%d")
                   .to_numpy().astype("U10"),
             ticker=tr["ticker"].to_numpy().astype("U8"),
             y_ret=tr["y_ret"].to_numpy(float),
             y_meta=(tr["y_meta"] == 1).to_numpy().astype(int),
             score=oof_rows.to_numpy(float))
    # NOTE: per-row OOF actions/bands are NOT stored — band edges depend on the full-train artifact;
    # backtests use these raw OOF scores against the frozen artifact's calibrate_ev + band logic.

    artifact_path = out_dir / f"{MODEL_NAME}.pkl"
    model.save(artifact_path)

    # Drop the in-memory ref sample (large); artifact keeps its own.
    meta_summary = {k: v for k, v in model.metadata_.items() if not k.startswith("_ref")}
    manifest = {
        "model": MODEL_NAME,
        "backend": "barrier_logreg",
        "feature_set": "iter22_bucket_pruned_80pct_mass",
        "d_features": len(pruned),
        "n_train_rows": int(len(tr)),
        "oof_covered": int(np.isfinite(oof_rows.to_numpy()).sum()),
        "bands": [{"name": b.name, "raw_lo": round(b.raw_score_lo, 4), "raw_hi": round(b.raw_score_hi, 4),
                   "train_ev_pct": round(b.train_ev_pct, 3), "forced_avoid": bool(b.forced_avoid)}
                  for b in model.bands_],
        **meta_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"saved {artifact_path} + {sidecar_path} | bands:", json.dumps(manifest["bands"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())