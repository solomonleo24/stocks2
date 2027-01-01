"""Build two ENTIRELY SEPARATE candidate-trade datasets for two independent models.

Uses only ``src.signals`` machinery (no ml_momentum legacy track):

  * **momentum buy**  -> setups.DEFAULT_SETUPS["mom_long"]
        stretched ABOVE equilibrium within lookback (rolling max z_20 > +0.5 per
        plan decision D1; a same-day ±1.0 experiment was reverted — see setups note)
        AND close breaks above the prior day's high at signal bar t;
  * **reversion buy** -> setups.DEFAULT_SETUPS["rev_buy"]
        stretched BELOW equilibrium recently (rolling min z_20 < -1.0 per the
        2027 loosening of D1's rev threshold; was -1.5)
        AND close reclaims above the prior day's high at signal bar t.

Each class is built through its OWN ``build_dataset(setups=[spec])`` call — a
separate selection pass, separate label geometry (direction-mirrored), and
separate per-ticker cleaning — so nothing ever mixes rows across the two
tracks. The pooled artifacts are two independent ``(X, y)`` payload dicts:

    data/models/setup_datasets/momentum_buy_v1.pkl
    data/models/setup_datasets/reversion_buy_v1.pkl

each carrying {"X", "y", "feature_cols", "raw_windows", ...}; a joined CSV
per model plus one shared manifest JSON records counts, spans, label mix,
tickers and sha256 for auditability.

Artifacts carry a ``spec_fingerprint`` in payload+manifest so a threshold or
registry change is visible as drift: re-running overwrites prior files and the
manifest shows what changed.

Universe = the frozen 27-ticker ML panel universe (experiments.gbdt_expansion
._all_sectors, same as phases 8/9); SPY fetches only as market_close context
for cross-sectional features, never contributes rows.

Usage: python scripts/build_setup_datasets.py [--horizon 40] [--ticker AAPL ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "models" / "setup_datasets"
MODELS = {           # output name -> unified setup spec key in src.signals.setups
    "momentum_buy": "mom_long",
    "reversion_buy": "rev_buy",
}


def _rel_or_abs(path: Path) -> str:
    """Repo-relative when inside ROOT (default out dir), absolute otherwise."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one_track(name: str, tickers: dict[str, str], spy_close: pd.Series,
                    horizon: int, lookback_bars: int
                    ) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """Build one class's pooled (X, y) across the universe, fully cleaned.

    Returns ``(pooled_X, pooled_y, stacked_raw_windows, info_dict)`` — all three
    row artifacts share one ordering; pool cleaning drops columns only.

    Each ticker gets its own ``build_dataset(setups=[spec])`` call; per-ticker
    degenerate-column drops can leave NaN/zero-variance columns visible only at
    pool level, so a final pool-wide finite/std pass guarantees both frames are
    fit-ready exactly once — after pooling, never inside either model's loop.
    """
    from src.signals.dataset import build_dataset
    from src.signals.setups import DEFAULT_SETUPS

    spec = DEFAULT_SETUPS[MODELS[name]]
    xs, ys, wins = [], [], []
    skipped = {}
    for sector, tk_list in tickers.items():
        for tk in tk_list:
            try:
                ds = build_dataset(ticker=tk, market_close=spy_close, setups=[spec],
                                   horizon=horizon, lookback_bars=lookback_bars)
            except ValueError as e:      # no labelable candidates -> skip loudly but safely
                print(f"[{name}] {tk}: skipped ({e})")
                skipped[tk] = str(e)
                continue
            assert len(ds.raw_windows) == len(ds), f"{tk}: window/row count mismatch"
            # Flatten to plain columns up front: per-ticker DatetimeIndexes are
            # NOT unique across tickers, so positional pairing (never .loc on a
            # pooled index) is the only safe join key from here on.
            x = ds.X.reset_index(names="signal_date")
            y_ = ds.y.reset_index(names="signal_date")
            assert (x["signal_date"].values == y_["signal_date"].values).all()
            x["ticker"] = tk; x["sector"] = sector
            y_["ticker"] = tk; y_["sector"] = sector
            xs.append(x); ys.append(y_); wins.append(ds.raw_windows)

    X = pd.concat(xs, ignore_index=True)
    y = pd.concat(ys, ignore_index=True)
    # One shared stable permutation reorders X, y AND raw windows together,
    # keeping signal-day ordering chronological without desyncing the arrays.
    perm = np.lexsort((np.arange(len(X)), X["signal_date"].values))
    X, y = X.iloc[perm].reset_index(drop=True), y.iloc[perm].reset_index(drop=True)

    # Pool-wide cleaning pass: drop any column NaN-anywhere or zero-variance.
    num_cols = X.select_dtypes(include="number").columns
    ok = np.isfinite(X[num_cols].to_numpy(dtype=float)).all(axis=0) & (X[num_cols].std(axis=0) > 0)
    keep_feats = (["signal_date"] + [c for c in num_cols[ok]]
                  + [c for c in ("ticker", "sector") if c in X.columns])
    dropped = [c for c in X.columns if c not in keep_feats]
    X, y = X[keep_feats], y
    assert len(X) == len(y)
    assert (X["signal_date"].values == y["signal_date"].values).all()
    wins = np.concatenate(wins)[perm] if wins else np.empty((0, 0, 5))
    return X, y, wins, {"n_rows": int(len(X)), "dropped_pool_cols": dropped,
                        "skipped_tickers": skipped}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--horizon", type=int, default=40, help="label horizon H (bars)")
    ap.add_argument("--lookback-bars", type=int, default=50,
                    help="raw OHLCV window per row (50 matches the phase-9 panels)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--tickers", nargs="*", default=None,
                    help="restrict universe to these symbols (debug)")
    args = ap.parse_args(argv)

    from src.signals.setups import DEFAULT_SETUPS as _DEFAULT_SETUPS
    from experiments.gbdt_expansion import _all_sectors
    from experiments.multi_panel import _fetch_spy_close

    tickers = _all_sectors()
    if args.tickers:
        want = {t.upper() for t in args.tickers}
        tickers = {s: [t for t in lst if t in want] for s, lst in tickers.items()}
        tickers = {s: v for s, v in tickers.items() if v}
    n_univ = sum(len(v) for v in tickers.values())
    print(f"[universe] {n_univ} tickers across {len(tickers)} sectors")

    spy_close = _fetch_spy_close()
    print(f"[market] SPY close thru {spy_close.index[-1].date()} ({len(spy_close)} bars)")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"created_utc": pd.Timestamp.now("UTC").isoformat(),
                      "horizon": args.horizon, "lookback_bars": args.lookback_bars,
                      "universe_tickers": sorted(t.lower() for v in tickers.values() for t in v),
                      "models": {}}

    t0 = time.time()
    for name in MODELS:
        X, y, wins, info = build_one_track(name, tickers, spy_close,
                                          horizon=args.horizon,
                                          lookback_bars=args.lookback_bars)
        pkl_path = out_dir / f"{name}_v1.pkl"
        csv_path = out_dir / f"{name}_v1.csv"
        spec_fp = dataclasses.asdict(_DEFAULT_SETUPS[MODELS[name]])       # drift audit
        payload = {"X": X, "y": y, "raw_windows": wins,
                   "feature_cols": [c for c in X.columns
                                    if c not in ("signal_date", "ticker", "sector")],
                   "model_name": name, "setup_spec": MODELS[name],
                   "spec_fingerprint": spec_fp,
                   "horizon": args.horizon, "lookback_bars": args.lookback_bars}
        # Hard fit-readiness contract on the saved artifact before anything else.
        assert len(X) == len(y) == wins.shape[0], "row count mismatch across artifacts"
        assert np.isfinite(X[payload["feature_cols"]].to_numpy(dtype=float)).all()
        assert (X["signal_date"].values == y["signal_date"].values).all()
        import pickle  # local: keeps module import cheap for --help paths
        with open(pkl_path, "wb") as f:
            pickle.dump(payload, f)
        # Positional join — X and y are row-aligned by construction (asserted above).
        labels = y.set_axis(X.index)[["y_barrier", "y_ret", "y_meta", "t_exit"]]
        X.join(labels).to_csv(csv_path)

        mix = (y["y_barrier"].value_counts(normalize=True).sort_index().round(3)).to_dict() \
            if len(y) else {}
        manifest["models"][name] = {
            **info,
            "n_tickers": int(X["ticker"].nunique()),
            "span": [str(X["signal_date"].min().date()), str(X["signal_date"].max().date())]
                    if len(X) else None,
            "barrier_mix_-1/0/+1": {str(k): v for k, v in mix.items()},
            "spec_fingerprint": spec_fp,
            "mean_net_ret": float(y["y_ret"].mean()) if len(y) else None,
            "feature_cols": payload["feature_cols"],
            "artifacts": {"pkl": _rel_or_abs(pkl_path), "csv": _rel_or_abs(csv_path)},
            "sha256_pkl": _sha256(pkl_path),
        }
        print(f"[{name}] {len(X)} rows | {X['ticker'].nunique()} tickers | "
              f"features={len(payload['feature_cols'])} | span "
              f"{manifest['models'][name]['span']} | barrier mix={mix}")

    man_path = out_dir / "manifest.json"
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[done] two independent datasets -> {out_dir} ({time.time()-t0:.1f}s)")
    print(f"[manifest] {_rel_or_abs(man_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())