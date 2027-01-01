"""Freeze the phase-9 momentum scorer as a persisted production artifact.

Reproduces the phase-9 grid winner setup (hyperparameters frozen in
``.agents/scratch/phase9_mom_grid_results.json``, selection stage untouched and
never re-run here) with TRAIN rows ONLY, mirroring
``experiments.momentum_hunt.stage_test``'s full-train-fit recipe exactly:

  * panel frame from experiments.momentum_hunt.load_momentum_panel / phase9_frames()
    (same enriched + phase-4-norm + rel-feature construction; splits pre-purged),
  * feature candidates via experiments.gbdt_expansion.contract_features,
  * clf head  = multinomial XGBClassifier over y_barrier {-1,0,+1} encoded {0,1,2},
  * reg head  = huber EV XGBRegressor on net trade returns y_ret,
  * impute/winsorize stats fitted on TRAIN rows only (train_stats / apply_train_stats).

Leak guards asserted before any fit:
  * zero TRAIN rows with signal date >= TEST_START (splits already purge this),
  * no row whose t_exit crosses past its split boundary into TEST/HOLDOUT,
  * SPY is excluded by universe construction — tickers echoed in the manifest so
    any drift fails loudly instead of silently training on the eval name.

Outputs (default paths):
  data/models/momentum_clf_v1.pkl                pickle payload dict with both heads,
                                                 the frozen feature column list, train
                                                 impute medians and winsorizer quantiles
  data/models/momentum_clf_v1_manifest.json      params, hyperparams, fit span/rows,
                                                 tickers, sha256 of the pkl, phase-9 provenance

The single-read discipline applies DOWNSTREAM: after this stage runs and logs, the
score/replay/read stages consume momentum_clf_v1 verbatim exactly once; nothing here
is ever refit against later data under this artifact's name.

Usage: python scripts/freeze_momentum_scorer.py [--out-dir data/models]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_NAME = "momentum_clf_v1"
GRID_OUT = ROOT / ".agents" / "scratch" / "phase9_mom_grid_results.json"
TEST_START = pd.Timestamp("2024-01-01")          # same bound as experiments.multi_panel


def _naive_index(idx) -> pd.DatetimeIndex:
    """Normalize any (possibly tz-aware) DatetimeIndex to naive for boundary math."""
    d = pd.DatetimeIndex(pd.to_datetime(idx))
    return d.tz_localize(None) if d.tz is not None else d


def fit_and_persist(out_dir: Path, seed_note: str = "xgboost random_state=42 via _XGB_COMMON") -> dict:
    """Fit both phase-9 winner heads on TRAIN-only rows and persist artifact + manifest.

    Returns:
        The manifest dict that was written next to the pickle payload.

    Raises:
        FileNotFoundError: When the frozen grid JSON is missing (the grid stage must
            have run first; its winners are the single source of truth).
        AssertionError: On a leak-guard failure — never train around these.
    """
    if not GRID_OUT.exists():
        raise FileNotFoundError(
            f"{GRID_OUT} not found — run `python -m experiments.momentum_hunt --stage grid` first; "
            "this freeze stage consumes its frozen winners only."
        )
    from experiments.gbdt_expansion import (_make_xgb, apply_train_stats, contract_features,
                                            train_stats)
    from experiments.momentum_hunt import phase9_frames

    grid = json.loads(GRID_OUT.read_text())
    p_clf, p_reg = grid["winner_clf"]["params"], grid["winner_reg"]["params"]

    tr, te = phase9_frames()                     # pre-purged splits; TEST held aside here untouched

    # ---- leak guards -------------------------------------------------------
    idx_tr = _naive_index(tr.index)
    assert not (idx_tr >= TEST_START).any(), "TRAIN frame contains signal dates inside the TEST span"
    t_exit_tr = _naive_index(pd.to_datetime(tr["t_exit"]).to_numpy())
    assert not (t_exit_tr > pd.Timestamp("2023-12-31")).any(), "TRAIN row exit crosses into TEST era"
    tickers = sorted(set(str(t) for t in tr["ticker"].unique()))
    assert "SPY" not in tickers, "phase-9 panel universe unexpectedly includes SPY — stop and reconcile"
    assert len(te) > 0, "empty TEST slice — cannot record eval provenance"

    feats, missing = contract_features(tr)
    assert not missing, f"contract columns missing from momentum TRAIN frame: {missing}"

    # ---- fit both heads exactly as stage_test does -------------------------
    med_tr, qw_tr = train_stats(tr, feats)
    Z_tr = apply_train_stats(tr[feats].to_numpy(dtype=np.float64), med_tr, qw_tr)
    y_bar_enc = tr["y_barrier"].astype(int).to_numpy() + 1     # {-1,0,+1} -> {0,1,2}

    m_clf = _make_xgb("clf", p_clf)
    m_clf.fit(Z_tr, y_bar_enc)
    m_reg = _make_xgb("reg", p_reg)
    m_reg.fit(Z_tr, tr["y_ret"].to_numpy(dtype=float))

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": MODEL_NAME,
        "track": "momentum_continuation_phase9",
        "feature_cols": feats,
        "impute_medians": med_tr,
        "winsorize_quantiles": qw_tr,
        "clf_head": {"model": m_clf, "classes_encoded": [int(c) for c in m_clf.classes_],
                     "target_class_index": 1},                    # P(y_barrier=+1) lives at column 1
        "reg_head": {"model": m_reg, "output_units": "net trade return (fraction)"},
    }
    pkl_path = out_dir / f"{MODEL_NAME}.pkl"
    with open(pkl_path, "wb") as f:
        import pickle
        pickle.dump(payload, f)

    manifest = {
        "model": f"{MODEL_NAME}.pkl",
        "sha256": hashlib.sha256(pkl_path.read_bytes()).hexdigest(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid_source": str(GRID_OUT.relative_to(ROOT)),
        "winner_clf_params": p_clf,
        "winner_reg_params": p_reg,
        "seed_note": seed_note,
        "train_span": [str(idx_tr.min().date()), str(idx_tr.max().date())],
        "train_rows": int(len(tr)),
        "test_held_aside_rows": int(len(te)),       # count only — zero outcomes read here
        "d_features": len(feats),
        "tickers": tickers,                          # SPY excluded by construction; audited above
        "provenance": ".agents/notes/ml_phase9_momentum.md (phase-9 grid winners)",
    }
    man_path = out_dir / f"{MODEL_NAME}_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[freeze-mom] artifact -> {pkl_path}  manifest -> {man_path}")
    print(json.dumps({k: manifest[k] for k in ("train_rows", "train_span", "d_features")}, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="data/models")
    args = parser.parse_args(argv)
    fit_and_persist(Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())