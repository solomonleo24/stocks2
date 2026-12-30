"""Per-track feature pruning for the setup datasets (momentum / reversion INDEPENDENTLY).

Follows the repo's leak-free iter-21/22 convention verbatim (see
scripts/train_ml_verdict_model.build_candidate_sets): rank standardized
multinomial-logreg |coefficients| fitted on TRAIN rows ONLY, aggregate mass per
pre-specified bucket (experiments._bucket_of), keep buckets until cumulative
|coef|-mass >= 80%. Nothing is fitted on or selected from TEST rows; the q60
protocol numbers quoted afterwards are logged TEST touches under the hunt
ledger (single-read per artifact name still applies to whatever gets promoted).

Outputs (data/models/setup_datasets/):
  feature_pruning_report.json     per track: kept/dropped lists, bucket shares,
                                  column-level ranks+weights, n_kept
  <track>_pruned_v1.csv           signal_date + ticker + kept columns only, so a
                                  pruned panel can be loaded without repickling

Validation (--validate) reruns the frozen q60 notebook protocol
(notebooks/q60_method_comparison.ipynb cells reused in-process) for each track
on BOTH its full and pruned feature set and prints side-by-side tables. That is
an additional TEST touch -> directional comparison only, no edge claims attach.

Usage: python scripts/prune_setup_features.py [--validate]
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "models" / "setup_datasets"
TEST_START = pd.Timestamp("2024-01-01")          # same bound as the q60 notebook
TRACKS = ("momentum_buy", "reversion_buy")


def load_track(name: str) -> dict:
    with open(OUT_DIR / f"{name}_v1.pkl", "rb") as f:
        return pickle.load(f)


def _naive(s):
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(s)))
    return d.tz_localize(None) if d.tz is not None else d


def train_rows(p: dict) -> np.ndarray:
    """TRAIN mask identical to notebooks/q60_method_comparison (purged through TEST_START)."""
    dates = _naive(p["X"]["signal_date"])
    t_exit = _naive(p["y"]["t_exit"])
    is_te = np.asarray(dates >= TEST_START)
    tr_ok = (~is_te) & (np.asarray(t_exit < TEST_START) | pd.isna(t_exit))
    return tr_ok & (dates < TEST_START)


from experiments.__init__ import _bucket_of


def bucket_prune(p: dict, mass_threshold: float = 0.80):
    """Iter-22 recipe per track: TRAIN-only standardized logreg coef buckets -> >=80% mass.

    Returns (kept_cols, dropped_cols, report_dict).
    """
    from sklearn.linear_model import LogisticRegression

    feats = list(p["feature_cols"])
    tr = train_rows(p)
    Xf = p["X"].iloc[np.asarray(tr)][feats].to_numpy(dtype=np.float64)
    med = np.nanmedian(Xf, axis=0); med[~np.isfinite(med)] = 0.0
    Xi = np.where(np.isfinite(Xf), Xf, med)
    mu, sd = Xi.mean(0), Xi.std(0); sd[sd == 0] = 1.0
    Z = (Xi - mu) / sd
    codes = (p["y"]["y_barrier"].astype(int).to_numpy()[np.asarray(tr)] + 1)   # {-1,0,1}->{0,1,2}
    m = LogisticRegression(C=0.01, max_iter=2000)          # harness 'logreg_strong' params
    m.fit(Z, codes)
    w = np.abs(np.asarray(m.coef_).mean(axis=0))           # per-class-averaged |coef| mass
    share_total = float(w.sum())
    rows = sorted(zip(feats, [_bucket_of(f) for f in feats], w.tolist()), key=lambda r: -r[2])
    bk_w: dict[str, float] = {}
    for _, bkt, v in rows:
        bk_w[bkt] = bk_w.get(bkt, 0.0) + v
    share_cum = pd.Series({b: v / share_total for b, v in bk_w.items()}).sort_values(ascending=False).cumsum()
    keep_buckets = set(share_cum.index[: int(np.searchsorted(share_cum.values, mass_threshold) + 1)])
    kept = [f for f, b, _ in rows if b in keep_buckets]     # order = descending weight rank
    dropped = [f for f, b, _ in rows if b not in keep_buckets]

    report = {
        "method": "iter22 bucket >=80% standardized logreg |coef| mass (TRAIN-only fit)",
        "n_train_rows": int(tr.sum()),
        "mass_threshold": mass_threshold,
        "kept_buckets": {k: round(v / share_total, 4)
                         for k, v in pd.Series(bk_w).sort_values(ascending=False).items()},
        "kept_bucket_names": sorted(keep_buckets),
        "bucket_share_by_col_rank_top15": [{"col": c, "bucket": b, "weight": round(v, 5)}
                                           for c, b, v in rows[:15]],
        "column_ranks": [{"rank": i + 1, "col": c, "bucket": b, "weight": round(v, 6),
                          "kept": b in keep_buckets} for i, (c, b, v) in enumerate(rows)],
        "kept_cols": kept, "dropped_cols": dropped,
        "n_kept": len(kept), "n_dropped": len(dropped),
    }
    return kept, dropped, report


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate", action="store_true",
                    help="also rerun the q60 protocol full-vs-pruned per track")
    args = ap.parse_args(argv)

    manifest_path = OUT_DIR / "feature_pruning_report.json"
    out: dict = {"created_utc": pd.Timestamp.now("UTC").isoformat(), "tracks": {}}
    pruned_feats: dict[str, list[str]] = {}

    for name in TRACKS:
        p = load_track(name)
        kept, dropped, rep = bucket_prune(p)
        pruned_feats[name] = kept
        csv_out = OUT_DIR / f"{name}_pruned_v1.csv"
        cols = ["signal_date"] + [c for c in ("ticker", "sector") if c in p["X"].columns] + kept
        p["X"][cols].to_csv(csv_out, index=False)
        out["tracks"][name] = {**rep, "n_full_features": len(p["feature_cols"]),
                               "artifacts": {"pruned_csv": str(csv_out.relative_to(ROOT))}}
        print(f"[{name}] {len(p['feature_cols'])} -> {len(kept)} features | "
              f"buckets kept {sorted(set(_bucket_of(c) for c in kept))}")
        print(f"[{name}] top kept: {[r['col'] for r in rep['column_ranks'][:8] if r['kept']] }")
        print(f"[{name}] dropped : {dropped}\n")

    with open(manifest_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[done] report -> {manifest_path.relative_to(ROOT)}")

    if args.validate:
        _validate(pruned_feats)
    return 0


def _validate(pruned_feats: dict[str, list[str]]) -> None:
    """Rerun the frozen q60 protocol on full vs pruned feature sets (logged TEST touch)."""
    import json as _json
    nb = _json.loads((ROOT / "notebooks" / "q60_method_comparison.ipynb").read_text())
    src_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # Cells: load/split helpers (1-3), MLP (4), run_track + driver (5..). Cut the driver loop.
    cut = src_cells[4].index("for _name, _p in")
    ns: dict = {"__name__": "__main__"}
    exec(compile("\n".join(src_cells[:4]), "<nb-helpers>", "exec"), ns)
    exec(compile(src_cells[4][:cut], "<nb-runtrack>", "exec"), ns)
    run_track = ns["run_track"]

    summary_rows = []
    for name in TRACKS:
        p_full = load_track(name)
        payloads = {"full": p_full}
        p_pr = {**p_full, "feature_cols": pruned_feats[name]}   # X keeps extra cols; harness slices by names
        payloads["pruned"] = p_pr
        print("=" * 20, f"{name}: full vs pruned ({len(pruned_feats[name])}/{len(p_full['feature_cols'])} feats)", "=" * 20)
        rows = []
        for tag, pay in payloads.items():
            rows.append(pd.DataFrame(run_track(name, pay)).assign(feature_set=tag))
        table = (pd.concat(rows).drop(columns=["track"])
                 .set_index(["feature_set", "model"]))
        print(table.to_string())
        for tag in payloads:
            sub = table.xs(tag, level="feature_set")
            ta, best = sub.loc["TAKE-ALL"], sub.drop(index="TAKE-ALL")
            bevw = best.sort_values("ev_lift_vs_all", ascending=False).index[0]
            summary_rows.append({"track": name, "features": len(payloads[tag]["feature_cols"]),
                                 "best_gated_model": bevw,
                                 "gated_ev%": float(sub.loc[bevw, "ev_pct"]),
                                 "takeall_ev%": float(ta["ev_pct"]),
                                 "auc_best": float(best["auc_macro_ovr"].max())})

    s = pd.DataFrame(summary_rows)
    out = json.loads((OUT_DIR / "feature_pruning_report.json").read_text())
    out["validation_q60_full_vs_pruned"] = s.to_dict(orient="records")
    with open(OUT_DIR / "feature_pruning_report.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 24, "pruning validation summary (TEST; logged touch — directional only)", "=" * 24)
    print(s.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
