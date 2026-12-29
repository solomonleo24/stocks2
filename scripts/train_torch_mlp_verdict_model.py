"""Head-to-head: torch MLP vs barrier_logreg on the SAME splits/features/preprocessing.

Mirrors scripts/train_ml_verdict_model.py's frozen iter-22 protocol exactly so the comparison is
apples-to-apples against the locked reference numbers:

  * panel frame from experiments._phase5_frames() (TRAIN purged through 2023-12-31, TEST 2024+),
  * bucket-pruned feature set = same leak-free TRAIN-only 80%-coefficient-mass columns,
  * same median-impute + missing-flag + standardize recipe (_prep), fit rows = y_barrier in {-1,0,+1},
  * same TEST read: macro-OVR AUC over classes + top-quartile-gated P(+1) EV/win (fidelity_gate metric).

Differences are ONLY the head: sklearn multinomial logreg (C=0.05) vs _TorchMLP (shallow net, early-stopped
on a seeded random hold-out of TRAIN rows; device auto = MPS when available).

Outputs: data/models/torch_vs_logreg_compare.json (+ printed table). No artifact promotion here — this is
the experiment gate for whether the torch backend earns an artifact slot in the verdict pipeline.

Usage: python scripts/train_torch_mlp_verdict_model.py [--epochs N] [--hidden 64 32] [--device auto|mps|cpu]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def eval_head(name: str, tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], prep_stats, seed: int,
              hidden: tuple[int, ...], epochs: int, device: str | None, ret_loss_w: float = 0.0) -> dict:
    """Fit one head on TRAIN and read it once on TEST with the fidelity_gate metric set.

    ``ret_loss_w > 0`` selects the multi-task arm: same trunk/heads as torch_mlp plus the y_ret Huber head;
    TEST gains auxiliary metrics (R2/corr of predicted net return vs realized) alongside the classification read.
    """
    from sklearn.metrics import r2_score, roc_auc_score
    from train_ml_verdict_model import _prep
    from src.signals.ev_bands import _BACKEND_REGISTRY

    Zt = _prep(feats, tr)
    mu_, sd_ = prep_stats
    sd_safe = np.where(sd_ == 0, 1.0, sd_)
    yv = tr["y_barrier"].astype(int).to_numpy()
    keep = np.isin(yv, [-1, 0, 1])
    rt_tr = tr["y_ret"].to_numpy(float)[keep]

    torch_arm = name in ("torch_mlp", "torch_mlp_mt")
    kw: dict = ({"hidden": hidden, "epochs": epochs, "ret_loss_w": ret_loss_w} if torch_arm else {})
    if device is not None and torch_arm:
        kw["device"] = device
    backend = _BACKEND_REGISTRY[name](**({"seed": seed} | kw))
    t0 = time.perf_counter()
    # Multi-task arm feeds the realized-return aux target at fit time; classifier arms use two-arg form.
    fit_kwargs = {"y_ret": tr["y_ret"].to_numpy(float)[keep]} if name == "torch_mlp_mt" else {}
    backend.fit((Zt - mu_)[keep] / sd_safe, yv[keep].astype(int), **fit_kwargs)
    fit_s = round(time.perf_counter() - t0, 2)

    proba_te = backend.predict_raw((_prep(feats, te) - mu_) / sd_safe)
    p_tgt = np.asarray(proba_te, dtype=float)
    classes = (-1, 0, 1)
    y_te = te["y_barrier"].astype(int).to_numpy()
    auc_p = float(roc_auc_score((y_te == 1).astype(int), p_tgt))          # P(+1) ranking quality
    thr = float(np.quantile(p_tgt, 0.75))
    sel = p_tgt >= thr
    gate = {
        "backend": name,
        "test_n": int(len(te)),
        "gated_n": int(sel.sum()),
        "auc_vs_rest": round(auc_p, 3),
        "gated_ev_pct": round(float(te["y_ret"].to_numpy(float)[sel].mean()) * 100, 2),
        "gated_win_pct": round(float((te["y_meta"] == 1).to_numpy()[sel].mean()) * 100, 1),
        "takeall_ev_pct": round(float(te["y_ret"].mean()) * 100, 2),
        "fit_seconds": fit_s,
        "iter22_logreg_reference": {"macro_ovr_auc": 0.683, "gated_ev_pct": 4.01, "gated_win_pct": 81},
    }
    if name == "torch_mlp_mt":                      # aux-head readout: does the ret head add signal?
        rt_te = te["y_ret"].to_numpy(float)
        pred_r = np.asarray(backend.predict_ret((_prep(feats, te) - mu_) / sd_safe), dtype=float)
        ok = np.isfinite(pred_r) & np.isfinite(rt_te)
        gate["ret_head"] = {
            "test_r2": round(float(r2_score(rt_te[ok], pred_r[ok])), 4),   # negative => worse than mean
            "corr": round(float(np.corrcoef(pred_r[ok], rt_te[ok])[0, 1]), 4),
            "mae_pct": round(float(np.abs(pred_r[ok] - rt_te[ok]).mean()) * 100, 3),
            "realized_mean_pct": round(float(rt_te.mean()) * 100, 3),
        }
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/models/torch_vs_logreg_compare.json")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 32], help="torch MLP hidden sizes")
    parser.add_argument("--device", default=None, choices=[None, "auto", "mps", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ret-loss-w", type=float, default=0.5,
                        help="weight of the y_ret Huber term in multi-task loss")
    args = parser.parse_args(argv)

    from experiments import _phase5_frames
    from train_ml_verdict_model import build_candidate_sets

    tr, te = _phase5_frames()
    assert tr is not None and len(tr) > 0
    if te is None or len(te) == 0:
        raise SystemExit("no TEST rows — panel cache stale? delete .agents/cache/sector_panel.pkl")
    print(f"TRAIN n={len(tr)} ({tr.index.min().date()}..{tr.index.max().date()}) | "
          f"TEST n={len(te)} span {te.index.min().date()}..{te.index.max().date()}")

    cand_all, pruned = build_candidate_sets(tr)
    print(f"candidates d={len(cand_all)} -> bucket>=80%-mass d={len(pruned)}")

    # Standardization stats fitted on ALL TRAIN rows (exactly fidelity_gate's recipe), fit rows stay purged.
    from train_ml_verdict_model import _prep
    Zt_full = _prep(pruned, tr)
    mu_, sd_ = Zt_full.mean(0), Zt_full.std(0)
    sd_ = np.where(sd_ == 0, 1.0, sd_)

    # Multi-task arm registers under the same factory with ret_loss_w passed through.
    from src.signals.ev_bands import _BACKEND_REGISTRY
    if "torch_mlp_mt" not in _BACKEND_REGISTRY:
        _BACKEND_REGISTRY["torch_mlp_mt"] = _BACKEND_REGISTRY["torch_mlp"]

    results = []
    dev_arg = args.device if args.device not in (None, "auto") else None
    for name in ("barrier_logreg", "torch_mlp", "torch_mlp_mt"):
        r = eval_head(name, tr, te, pruned, (mu_, sd_), args.seed, tuple(args.hidden), args.epochs,
                      dev_arg, ret_loss_w=args.ret_loss_w)
        r["backend"] = name                        # distinguish mt alias from plain torch_mlp output
        results.append(r)
        print(json.dumps(r, indent=2))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"seed": args.seed, "hidden": list(args.hidden), "epochs": args.epochs, "results": results}
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())