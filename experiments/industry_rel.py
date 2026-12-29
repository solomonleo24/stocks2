"""Phase 5 — sector-index / market-relative dislocation features (H15 track).

User-directed extension of the Phase-4 normalization work: compare each ticker
against its SECTOR proxy index and against SPY (+ VIX regime state), then train
one model PER SECTOR to hunt dislocations relative to the industry rather than
in isolation. All columns are dimensionless return-differences/z-scores by construction.

Benchmarks (free daily proxies — no paid index licenses):
  SPY -> total-market leg (already the cross_sectional feed in phase <=4)
  XLK -> mega_cap_tech sector leg (Tech Select Sector SPDR)
  SOXX-> semis sector leg        (iShares Semiconductor ETF)
  ^VIX-> market-stress LEVEL only (regime feature, never a per-ticker ratio)

PIT by construction: every value at row t uses ONLY benchmark/ticker dates <= t;
z-score windows are past-only slices with minimum warmup.

Pre-specified competing directions for rb_ind_rel_63 (locked before any outcome):
  LOW  = 'industry dislocation' mean-reversion prior (deep laggard vs own sector snaps back)
  HIGH = momentum reading (leaders keep leading)
Both get reported; neither may be silently chosen post-hoc after seeing signs.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".agents" / "cache"
BENCH_CACHE = CACHE_DIR / "benchmarks.pkl"
REL_CACHE = CACHE_DIR / "rel_features.pkl"

SECTOR_BENCH = {"mega_cap_tech": "XLK", "semis": "SOXX"}   # keep in sync with multi_panel.SECTORS
MARKET_BENCH = "SPY"
VIX = "^VIX"
Z_WINDOW_DAYS = 252          # past-only window for relative-return z-scores (~1y)
Z_MIN_OBS = 120              # min history before a z-score is emitted
REL_WINDOWS = (5, 21, 63)    # 1w / 1m / 1q horizons

REL_NEW_COLS = ([f"rb_mkt_rel_{k}" for k in REL_WINDOWS]
                + [f"rb_ind_rel_{k}" for k in REL_WINDOWS]
                + ["rb_ind_z_63", "rb_mkt_z_63", "vix_level_z"])


def load_benchmarks(force_refresh: bool = False, extra_symbols: tuple[str, ...] = ()) -> dict[str, pd.Series]:
    """Cached daily Close series per benchmark symbol.

    ``extra_symbols`` lets later phases request additional legs (e.g., phase-8's extended
    universe maps new sectors onto SOXX/XLK already covered here); cached results are shared.
    """
    from src.signals import fetch_daily

    symbols = [MARKET_BENCH, VIX, *sorted(set(SECTOR_BENCH.values())), *extra_symbols]
    blob: dict = {"series": {}}
    if BENCH_CACHE.exists() and not force_refresh:
        with open(BENCH_CACHE, "rb") as f:
            blob = pickle.load(f)
        missing = [s for s in symbols if s not in blob.get("series", {})]
        if not missing:
            return blob["series"]
    t0 = time.time()
    have = blob.setdefault("series", {})
    for sym in symbols:
        if sym in have:
            continue
        try:
            have[sym] = fetch_daily(sym, period="max")["Close"]
        except Exception as e:                       # honest gaps reported downstream; never padded
            print(f"[bench] {sym}: FAILED ({e})")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(BENCH_CACHE, "wb") as f:
        pickle.dump(blob, f)
    print(f"[bench] benchmarks ready in {time.time()-t0:.1f}s | symbols={sorted(have)}")
    return have


def _tz_naive(index: pd.Index) -> pd.Index:
    return index.tz_localize(None) if getattr(index, "tz", None) is not None else index


def build_rel_features(panel_train_test: pd.DataFrame, force_rebuild: bool = False,
                       sector_bench_extra: dict[str, str] | None = None,
                       cache_path: Path | None = None) -> pd.DataFrame:
    """Add rb__* / vix_* columns to the TRAIN+TEST panel frame (by ticker+date identity).

    ``sector_bench_extra`` extends SECTOR_BENCH for sectors introduced after phase 5
    (phase-8 maps new semis/hardware + tech/software groups onto SOXX/XLK legs);
    ``cache_path`` redirects the persisted feature cache so extended-universe builds never
    overwrite the frozen phase-5 artifact. Defaults reproduce phase-5 behavior exactly.
    """
    from src.signals import fetch_daily

    sec_map = {**SECTOR_BENCH, **(sector_bench_extra or {})}
    cache_path = Path(cache_path) if cache_path is not None else REL_CACHE

    if cache_path.exists() and not force_rebuild:
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)["frame"]
        locs = row_locs(panel_train_test, cached)
        out = panel_train_test.copy()
        for c in REL_NEW_COLS:
            out[c] = cached[c].to_numpy()[locs]
        print("[phase5] using cached relative-benchmark features")
        return out

    bench = load_benchmarks(extra_symbols=tuple(sorted(set(sec_map.values()))))
    b_mkt = bench.get(MARKET_BENCH)
    b_vix = bench.get(VIX)
    sec_close: dict[str, pd.Series] = {sec: bench.get(sym) for sec, sym in sec_map.items()}

    # VIX level PIT z-score per date (shared across tickers; past-only window, shifted slice)
    vix_z_by_date: dict[pd.Timestamp, float] = {}
    if b_vix is not None:
        v = pd.Series(np.nan, index=_tz_naive(b_vix.index), dtype=float)
        v[:] = b_vix.to_numpy(float)
        mu = v.shift(1).rolling(Z_WINDOW_DAYS, min_periods=Z_MIN_OBS).mean()
        sd = v.shift(1).rolling(Z_WINDOW_DAYS, min_periods=Z_MIN_OBS).std()
        raw_z = (v - mu) / sd.replace(0.0, np.nan)
        vix_z_by_date = {ts.date(): float(z) for ts, z in raw_z.items() if np.isfinite(z)}

    ticker_cache: dict[str, pd.DataFrame] = {}
    additions: dict[str, list[float]] = {c: [] for c in REL_NEW_COLS}

    for tk, sector, ts in zip(panel_train_test["ticker"].tolist(),
                              panel_train_test["sector"].tolist(),
                              panel_train_test.index):
        if tk not in ticker_cache:
            ticker_cache[tk] = fetch_daily(tk, period="max")
        df = ticker_cache[tk]
        cser = df["Close"]
        ci = _tz_naive(cser.index)
        ts_naive = _tz_naive(pd.DatetimeIndex([ts]))[0]
        loc = ci.get_loc(ts_naive) if ts_naive in ci else -1
        val: dict[str, float] = {c: np.nan for c in REL_NEW_COLS}

        px_t = float(cser.iloc[loc]) if (loc >= 0 and np.isfinite(cser.iloc[loc])) else np.nan

        def kday_ret(px_series_loc: int, k: int) -> float:
            with np.errstate(divide="ignore", invalid="ignore"):
                base = float(cser.iloc[px_series_loc - k]) if px_series_loc - k >= 0 else np.nan
                return px_t / base - 1.0 if (np.isfinite(base) and base != 0 and np.isfinite(px_t)) else np.nan

        bench_syms_for_sector = [MARKET_BENCH] + ([sec_map[sector]] if sector in sec_map else [])
        tkr_rets = {k: kday_ret(loc, k) for k in REL_WINDOWS} if loc >= max(REL_WINDOWS) else {}

        for sym in bench_syms_for_sector:
            bser = bench.get(sym)
            if bser is None or loc < 0:
                continue
            bi = _tz_naive(bser.index)
            blocc = bi.get_loc(ts_naive) if ts_naive in bi else -1
            prefix = "rb_mkt_" if sym == MARKET_BENCH else "rb_ind_"
            if blocc < 0:
                continue
            bp_t = float(bser.iloc[blocc])
            for k in REL_WINDOWS:
                if blocc - k < 0:
                    continue
                base_b = float(bser.iloc[blocc - k])
                tk_r = tkr_rets.get(k, np.nan)
                br = bp_t / base_b - 1.0 if (base_b != 0 and np.isfinite(bp_t)) else np.nan
                if np.isfinite(tk_r) and np.isfinite(br):
                    val[f"{prefix}rel_{k}"] = tk_r - br      # dimensionless return difference

        # own-history PAST-ONLY z-scores of the two headline 63d relative returns, built from
        # this ticker's own full daily history at every bar up to t (shift(1).rolling pattern)
        ind_sym = sec_map.get(sector)
        for src_key, dst_col, bsym in (("ind", "rb_ind_z_63", ind_sym), ("mkt", "rb_mkt_z_63", MARKET_BENCH)):
            if loc < Z_MIN_OBS or bsym is None:
                continue
            bser2 = bench[bsym]
            bi2 = _tz_naive(bser2.index)
            bs_nz = pd.Series(bser2.to_numpy(float), index=_tz_naive(bser2.index), name="b")
            join = pd.DataFrame({"t": cser.to_numpy(float)}, index=ci).join(bs_nz, how="left").ffill()
            # relative-return trajectory: ticker's 63d return minus benchmark's 63d return at each bar
            hist_rel = (join["t"] / join["t"].shift(63)) - (join["b"] / join["b"].shift(63))
            w = hist_rel.iloc[max(0, loc - Z_WINDOW_DAYS):loc]              # PAST-ONLY, shifted boundary at t
            w = w[np.isfinite(w)]
            cur = float(hist_rel.iloc[loc]) if loc < len(hist_rel) and np.isfinite(hist_rel.iloc[loc]) else np.nan
            if len(w) >= Z_MIN_OBS and np.std(w) > 0 and np.isfinite(cur):
                val[dst_col] = float((cur - float(np.mean(w))) / float(np.std(w)))

        val["vix_level_z"] = vix_z_by_date.get(ts.date(), np.nan)
        for c in REL_NEW_COLS:
            additions[c].append(val[c])

    out = panel_train_test.copy()
    for c in REL_NEW_COLS:
        out[c] = additions[c]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"frame": out}, f)
    print(f"[phase5] built relative-benchmark features for {len(out)} rows -> cached ({cache_path.name})")
    return out


def row_locs(target: pd.DataFrame, source: pd.DataFrame) -> np.ndarray:
    """Map target (ticker,date) pairs into source row positions by identity."""
    def key(df: pd.DataFrame):
        return pd.MultiIndex.from_arrays(
            [df["ticker"].to_numpy(),
             pd.DatetimeIndex(pd.to_datetime(df.index).tz_localize(None)).to_numpy()],
            names=["t", "d"])
    locs = key(source).get_indexer(key(target))
    assert (locs >= 0).all(), "rel-feature cache missing panel rows — delete .agents/cache/rel_features.pkl"
    return locs
