"""Daily close-of-day direct-EV signal read across committed sector heads.

Scores EVERY ticker in each registry-sector universe against that sector's own
frozen momentum/reversion heads (``src/signals/models/*.pkl``) using only bars
through the requested as-of date, then prints candidates ranked by predicted
net trade EV per sector x track.

Data discipline (DB first, yfinance only to patch gaps):
  * Coverage of ``technical_data`` is checked FIRST via TechnicalStorage; any
    universe member missing or stale relative to --as-of is refreshed with an
    incremental ``python -m src.ingest technical`` run (never --force-full).
  * Fundamentals existence is checked and REPORTED (10-K backfill is opt-in
    via --backfill-fundamentals); trees tolerate NaN fundamental columns.

Fire rule (registry "predicted net EV > 0"): a candidate must satisfy its
track's stretch+trigger setup on the scoring bar AND predict_ev > fire
threshold. Non-firing candidates are listed too, flagged NO-EDGE, so the read
is never silently empty-by-threshold.

Output: console table + CSV at data/signal_reads/{as_of}_ev_signal_read.csv.

Usage::

    python scripts/ev_signal_read.py                          # all sectors, auto as-of
    python scripts/ev_signal_read.py --sectors financials tech
    python scripts/ev_signal_read.py --as-of 2027-01-15 --check-only
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import subprocess
import sys
import time
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "stocks.db"
OUT_DIR = ROOT / "data" / "signal_reads"

# Registry track name -> DEFAULT_SETUPS base class (long legs only, matches
# the registered mom_long_s* / rev_buy_s* specs). Thresholds come from the
# REGISTRY per sector (never retuned here) — see ticker-intake skill.
TRACK_BASE_KEY = {"momentum": "mom_long", "reversion": "rev_buy"}
MIN_BARS = 40          # z_20 warmup + trigger needs prior-day range; below this a bar can't be honest


def load_ohlcv(storage, ticker: str) -> pd.DataFrame | None:
    """Load one ticker's stored bars into a canonical OHLCV frame (tz-naive index).

    Args:
        storage: TechnicalStorage instance (reads technical_data from SQLite).
        ticker: Symbol to load.

    Returns:
        DataFrame with Open/High/Low/Close/Volume columns and a naive
        DatetimeIndex oldest-first, or None when no complete rows exist.
    """
    rows = storage.query_range(ticker)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "open" not in df.columns:
        raise KeyError(f"{ticker}: unexpected query_range schema {list(df.columns)}")
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.empty:
        return None
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"]))
    out = pd.DataFrame({
        "Open": df["open"].astype(float).to_numpy(),
        "High": df["high"].astype(float).to_numpy(),
        "Low": df["low"].astype(float).to_numpy(),
        "Close": df["close"].astype(float).to_numpy(),
        "Volume": df["volume"].fillna(0).astype("int64").to_numpy(),
    }, index=idx)
    out.index = out.index.tz_localize(None) if getattr(out.index, "tz", None) is not None else out.index
    return out.sort_index()


def fundamentals_counts(tickers: list[str]) -> dict[str, int]:
    """Row counts per ticker in the fundamentals table (existence check only)."""
    with sqlite3.connect(str(DB_PATH)) as conn:
        have = dict(conn.execute(
            "SELECT ticker, COUNT(*) FROM fundamentals WHERE ticker IN (%s) GROUP BY ticker"
            % ",".join("?" * len(tickers)), tickers).fetchall())
    return {t: int(have.get(t, 0)) for t in tickers}


def refresh_stale(storage, universe: list[str], as_of: str, bench_last: str) -> list[str]:
    """Incrementally patch any universe member missing/stale vs as-of; return refreshed tickers.

    Args:
        storage: TechnicalStorage instance used for coverage checks.
        universe: Sector universe (registry order preserved).
        as_of: Target scoring date (YYYY-MM-DD).
        bench_last: Benchmark ETF's latest bar date — fallback freshness anchor.

    Returns:
        Tickers that were sent through incremental technical ingest.
    """
    stale = []
    for tk in universe:
        latest = storage.get_latest_date(tk)
        if latest is None or latest < min(as_of, bench_last):
            stale.append(tk)
    if not stale:
        print(f"[data ] all {len(universe)} tickers current through {min(as_of, bench_last)}")
        return []
    print(f"[data ] {len(stale)} stale/missing tickers -> incremental ingest: {' '.join(stale)}")
    proc = subprocess.run(
        [sys.executable, "-m", "src.ingest", "technical", "--tickers", ",".join(stale)],
        cwd=str(ROOT), capture_output=True, text=True)
    tail = [ln for ln in (proc.stdout + proc.stderr).splitlines() if ln.strip()][-5:]
    for ln in tail:
        print(f"       | {ln}")
    if proc.returncode != 0:
        print("[warn ] technical ingest exited non-zero; those tickers may score stale or skip")
    return stale


def align_bench(bench: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Forward-fill benchmark closes onto bar dates without crossing long gaps."""
    s = pd.Series(bench.to_numpy(), index=pd.DatetimeIndex(bench.index))
    return s.reindex(index).ffill(limit=5)


def main(argv=None) -> int:
    from scripts.train_sector_head import benchmark_close          # cache-first, yfinance fallback
    from src.signals import feature_frame, _normalize_ohlcv
    from src.signals.primary_heads import list_primary_heads, load_primary_head
    from src.signals.setups import SetupSpec, evaluate_setup
    from src.ingest.technical_storage import TechnicalStorage

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sectors", nargs="*", default=None,
                    help="registry sector keys to score (default: all)")
    ap.add_argument("--as-of", default=None,
                    help="scoring date YYYY-MM-DD (default: today's date)")
    ap.add_argument("--check-only", action="store_true",
                    help="report DB coverage and exit; no ingest, no scoring")
    ap.add_argument("--backfill-fundamentals", action="store_true",
                    help="also run fundamentals ingest for tickers with zero rows")
    ap.add_argument("--no-save-csv", action="store_true")
    args = ap.parse_args(argv)

    import json

    as_of = args.as_of or _date.today().isoformat()
    reg = json.loads((ROOT / "src" / "signals" / "models" / "registry.json").read_text())["sectors"]
    sectors = args.sectors or sorted(reg.keys())
    unknown = [s for s in sectors if s not in reg]
    if unknown:
        print(f"[err  ] unknown sector(s) {unknown}; known: {sorted(reg)}")
        return 2

    storage = TechnicalStorage(str(DB_PATH))
    heads = list_primary_heads()
    t0 = time.time()
    records: list[dict] = []
    skips: list[str] = []

    for sector in sectors:
        spec = reg[sector]
        universe: list[str] = spec["universe"]
        etf: str = spec.get("benchmark_etf", "SPY")
        bench = benchmark_close(etf)
        bench_last = bench.index[-1].date().isoformat()
        print(f"\n=== {sector} | universe={len(universe)} | bench={etf} thru {bench_last} ===")

        stale = refresh_stale(storage, universe, as_of, bench_last)

        fcounts = fundamentals_counts(universe)
        no_fund = [t for t, n in fcounts.items() if n == 0]
        if no_fund:
            print(f"[fund ] no fundamentals rows: {' '.join(no_fund)} (trees tolerate NaN; "
                  f"backfill via `python -m src.ingest fundamentals --tickers ...`)"
                  + (" — auto-backfill enabled" if args.backfill_fundamentals else ""))
            if args.backfill_fundamentals:
                subprocess.run([sys.executable, "-m", "src.ingest", "fundamentals",
                                "--tickers", ",".join(no_fund)], cwd=str(ROOT), check=False)

        if args.check_only:
            continue

        bench_aligned_cache: dict[str, pd.Series] = {}
        for track in ("momentum", "reversion"):
            hkey = f"{sector}.{track}"
            if hkey not in heads:
                skips.append(f"{hkey}: not in registry")
                continue
            tspec = spec["tracks"][track]["spec"]
            theta = float(tspec["threshold_sigma"])
            base_key = TRACK_BASE_KEY[track]
            setup_spec = SetupSpec(name=f"{base_key}_s{theta:g}", direction=+1,
                                   threshold=theta, lookback_days=int(tspec.get("lookback_days", 5)),
                                   z_col=tspec.get("z_col", "z_20"),
                                   side=tspec.get("side", "above" if track == "momentum" else "below"),
                                   trigger_side="up")
            head = load_primary_head(hkey)

            fired_rows, noedge_rows = [], []
            for tk in universe:
                try:
                    ohlcv = load_ohlcv(storage, tk)
                except Exception as e:                                    # noqa: BLE001 — loud skip, keep going
                    skips.append(f"{tk} ({sector}): {e}")
                    continue
                if ohlcv is None or len(ohlcv) < MIN_BARS:
                    skips.append(f"{tk} ({sector}): insufficient bars in DB")
                    continue
                # Hard as-of cutoff: never let a back-dated read see future bars.
                ohlcv = ohlcv[ohlcv.index <= pd.Timestamp(as_of)]
                if len(ohlcv) < MIN_BARS:
                    skips.append(f"{tk} ({sector}): fewer than {MIN_BARS} bars through {as_of}")
                    continue
                last_date = ohlcv.index[-1].date().isoformat()
                # Market-relative columns are part of the frozen feature schema — always align the bench.
                mkt = align_bench(bench, ohlcv.index) if not mkt_is_nan_only(bench) else None
                feats = feature_frame(_normalize_ohlcv(ohlcv), market_close=mkt)
                stretched, triggered = evaluate_setup(ohlcv, feats, setup_spec)
                if not (bool(stretched.iloc[-1]) and bool(triggered.iloc[-1])):
                    continue
                row = feats.iloc[[-1]]
                missing = [c for c in head.feature_cols if c not in row.columns]
                if missing:
                    skips.append(f"{tk} ({sector}): feature frame lacks {missing[:4]}...")
                    continue
                ev = float(head.predict_ev(row)[0])
                rec = {"sector": sector, "track": track, "ticker": tk,
                       "setup_class": setup_spec.name, "close": float(ohlcv["Close"].iloc[-1]),
                       "bar_date": last_date, "stale_vs_asof": last_date < as_of,
                       "z_col": setup_spec.z_col,
                       "z_value": float(feats[setup_spec.z_col].iloc[-1])
                       if setup_spec.z_col in feats.columns else np.nan,
                       "pred_net_ev": ev, "fired": bool(ev > head.fire_threshold)}
                (fired_rows if rec["fired"] else noedge_rows).append(rec)

            fired_rows.sort(key=lambda r: -r["pred_net_ev"])
            noedge_rows.sort(key=lambda r: -r["pred_net_ev"])
            records.extend(fired_rows + noedge_rows)
            print(f"--- {sector}.{track} (s{theta:g}, fire EV>{head.fire_threshold}) ---")
            for i, r in enumerate(fired_rows, 1):
                tag = "STALE" if r["stale_vs_asof"] else ""
                z = f"{r['z_value']:+.2f}" if np.isfinite(r["z_value"]) else " nan"
                print(f" {i:>3}. {r['ticker']:<7} close={r['close']:>9.2f}  z_20={z}  "
                      f"predEV={r['pred_net_ev']:+.4f}  bar={r['bar_date']} {tag}")
            if not fired_rows:
                print(" (no fired candidates)")
            for r in noedge_rows:
                z = f"{r['z_value']:+.2f}" if np.isfinite(r["z_value"]) else " nan"
                print(f"   . {r['ticker']:<7} setup met but predEV={r['pred_net_ev']:+.4f} <= 0 "
                      f"(NO-EDGE) z_20={z}")

    if records and not args.no_save_csv and not args.check_only:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"{as_of}_ev_signal_read.csv"
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
        print(f"\n[saved] {out_path.relative_to(ROOT)} ({len(records)} candidate rows)")
    if skips:
        print("\n[skips]")
        for s in skips:
            print(f" - {s}")
    print(f"\n[done ] {time.time()-t0:.1f}s | fired candidates: "
          f"{sum(1 for r in records if r['fired'])} of {len(records)} setups evaluated")
    return 0


def mkt_is_nan_only(bench: pd.Series) -> bool:
    """True when the benchmark series carries no usable closes (never happens today; guard rail)."""
    try:
        return bool(np.isnan(pd.to_numeric(bench, errors="coerce").to_numpy(dtype=float)).all())
    except Exception:                                                    # noqa: BLE001
        return True


if __name__ == "__main__":
    raise SystemExit(main())
