"""Build dual-conviction signal maps for src.sandbox replay (offline I/O lives HERE, not in the strategy).

Union of momentum + reversion candidate dates per ticker from the frozen opt-loop bundles
(``.agents/cache/opt_loop/scored_<track>.pkl``). Weight rule (ledger addendum-6 conviction test):
1.25 when that track's frozen P(+1) clears its q60 cut on the date, else 1.0; kind labels drive the
strategy's per-lot exit geometry ("mom" rides with trail only, "rev" half-sells at TP then trails).

Era semantics match every prior loop read: TRAIN era (< 2024-01-01) scores come from purged-fold OOF
(``train_scores.p_oof``, fold-covered rows only); TEST era uses the deployed full-train artifact
(``test_scores.p_plus1``). Candidate DATES come from fresh build_dataset panels via candidate_frame.

Output: data/sandbox_reports/dual_conviction_<stamp>/params_<SYM>.json — a ready ``--params`` payload
({"signals": [[date_iso, weight], ...], "kinds": [...]}), plus summary README.md.

Usage: python scripts/build_dual_conviction_map.py [--era train|test] [--tickers SPY AAPL TSLA NVDA]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.sleeve_signals import CACHE_DIR, TEST_START, candidate_frame

TICKERS = ["SPY", "AAPL", "TSLA", "NVDA"]


def _spy_close() -> pd.Series:
    bench = pickle.loads((ROOT / ".agents" / "cache" / "benchmarks.pkl").read_bytes())["series"]
    spy = bench["SPY"].copy()
    idx = pd.DatetimeIndex(pd.to_datetime(spy.index))
    spy.index = idx.tz_localize(None) if idx.tz is not None else idx
    return spy.sort_index()


def build_maps(tickers: list[str], era: str, spy_close: pd.Series) -> dict[str, dict]:
    bundles = {}
    for track in ("momentum", "reversion"):
        with open(CACHE_DIR / f"scored_{track}.pkl", "rb") as f:
            bundles[track] = pickle.load(f)

    out: dict[str, dict] = {}
    for tk in tickers:
        rows: dict[pd.Timestamp, tuple[float, str]] = {}     # date -> (weight, kind); mom wins collisions
        for track, kind in (("momentum", "mom"), ("reversion", "rev")):
            b = bundles[track]
            cut = float(b["q60_cut"])
            scores_src = b["test_scores"] if era == "test" else b["train_scores"]
            col = "p_plus1" if era == "test" else "p_oof"
            sc = scores_src[scores_src.ticker == tk].set_index("date")[col] if len(scores_src) else pd.Series(dtype=float)
            x = candidate_frame(tk, track, spy_close)["X"]
            m = np.asarray(x.signal_date < TEST_START) if era == "train" \
                else np.asarray(x.signal_date >= TEST_START)
            for d in pd.DatetimeIndex(x.loc[m, "signal_date"]).unique():
                p = sc.get(d, np.nan)
                weight = 1.25 if (pd.notna(p) and float(p) >= cut) else 1.0
                if d not in rows:                            # first-listed (momentum) priority on dupe days
                    rows[d] = (weight, kind)
        ordered = sorted(rows.items())
        out[tk] = {"signals": [[d.date().isoformat(), w] for d, (w, _) in ordered],
                   "kinds": [k for _, (_, k) in ordered]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--era", choices=["train", "test"], default="test")
    ap.add_argument("--tickers", nargs="*", default=TICKERS)
    args = ap.parse_args(argv)

    maps = build_maps(args.tickers, args.era, _spy_close())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "data" / "sandbox_reports" / f"dual_conviction_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [f"# Dual-conviction signal maps — era={args.era}", "",
             "| ticker | dates | w=1.25 | w=1.0 | mom | rev |", "|---|---|---|---|---|---|"]
    for tk, m in maps.items():
        (out_dir / f"params_{tk}.json").write_text(json.dumps(m))
        n_hi = sum(1 for _, w in m["signals"] if w == 1.25)
        n_mom = sum(1 for k in m["kinds"] if k == "mom")
        lines.append(f"| {tk} | {len(m['signals'])} | {n_hi} | {len(m['signals']) - n_hi} | {n_mom} | "
                     f"{len(m['kinds']) - n_mom} |")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[saved] {out_dir.relative_to(ROOT)} — feed with:\n"
          f"  python -m src.sandbox.run --symbol <SYM> ... --strategy dual_conviction \\\n"
          f"    --params \"$(cat {out_dir.name}/params_<SYM>.json)\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
