"""Multi-ticker sector panel builder for the ML signal exploration track.

Extends the single-ticker SPY pipeline (`src.signals.dataset.build_dataset`) to
a grouped universe of S&P names with three changes that matter scientifically:

1. **Panel structure** — one `Dataset` per ticker, concatenated into a long
   frame carrying `ticker` / `sector` metadata so walk-forward CV can purge by
   DATE across tickers (a validation window overlapping any ticker's open trade
   must drop that row, regardless of which name produced it).

2. **Point-in-time fundamentals** — every signal row gets an as-of lookup from
   the local EDGAR 10-K cache (`src.fundamentals.pit.get_fundamental_as_of`,
   filing_date-keyed => no lookahead), producing `fund_*` columns merged onto X.
   Forward-looking multiples are NOT consensus estimates (those need paid
   vintage data); instead we compute PIT-computable proxies from consecutive
   filings known at t: trailing P/E vs close, earnings growth between the two
   most recent filings, and a naive next-year EPS extrapolation used only as a
   clearly-labeled proxy column. See .agents/notes/ml_edge_iterations.md iter 8.

3. **New split protocol (user-specified)** — TRAIN signals 2000-01-01..2023-12-31,
   TEST signals 2024-01-01..2025-12-31, HOLDOUT = anything with a signal date in
   2026+ is EXCLUDED ENTIRELY and never read by any selection code path here.
   Boundary purging: train rows whose trade span [signal..t_exit] extends into
   TEST are dropped (label would peek at test-era outcomes); likewise test rows
   extending past 2025-12-31 into the holdout year are dropped so test results
   contain zero post-2025 information either.

SPY itself is fetched once as `market_close` for cross-sectional features inside
build_dataset (the previously-empty cross_sectional bucket now populates).

Usage::

    from experiments.multi_panel import load_panel
    panel, splits = load_panel()          # cached pickle after first build
    train_rows = panel[splits["train"]]
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".agents" / "cache"
PANEL_CACHE = CACHE_DIR / "sector_panel.pkl"

# Sector groups — keep in sync with experiments/backfill_universe.py UNIVERSE.
SECTORS: dict[str, list[str]] = {
    "mega_cap_tech": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
    "semis": ["AMD", "INTC", "QCOM", "TXN", "MU"],
}

TRAIN_START = pd.Timestamp("2000-01-01")
TRAIN_END = pd.Timestamp("2023-12-31")     # inclusive signal-date bound
TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2025-12-31")      # holdout starts 2026-01-01 (excluded)

HORIZON = 30                                # trading days per trade (matches notebook track)


@dataclass
class PanelSplit:
    """Boolean-ish membership tables over the panel's row index."""
    train: np.ndarray
    test: np.ndarray
    holdout_dropped: int                    # rows excluded for signal date >= 2026
    purged_train_into_test: int             # train-span overlap with TEST window
    purged_test_into_holdout: int           # test-span crossing 2025-12-31
    notes: list[str] = field(default_factory=list)


def _fetch_spy_close() -> pd.Series:
    from src.signals import fetch_daily
    return fetch_daily("SPY", period="max")["Close"]


def build_ticker_dataset(ticker: str, spy_close: Optional[pd.Series] = None,
                         force_rebuild: bool = False,
                         sector: Optional[str] = None) -> "pd.DataFrame | None":
    """Build one ticker's candidate-trade Dataset as a flat DataFrame.

    Returns X (+fund_* merged), y labels, plus ticker/sector metadata columns on
    BOTH frames' shared DatetimeIndex. None when the ticker yields no surviving
    signals (e.g., data too short for warmup).
    """
    from src.signals.dataset import build_dataset

    # ``sector`` override lets later phases (e.g., phase-8's extended universe) tag rows
    # with their own sector labels without mutating this module's frozen SECTORS table.
    sector = sector or next((s for s, ts in SECTORS.items() if ticker in ts), "unknown")
    try:
        ds = build_dataset(ticker=ticker, horizon=HORIZON, market_close=spy_close,
                           lookback_bars=50)
    except ValueError as e:                 # no labelable candidates -> skip loudly but safely
        print(f"[panel] {ticker}: skipped ({e})")
        return None

    frame = ds.X.join(ds.y[["y_barrier", "y_ret", "y_meta", "t_exit"]], how="inner")
    frame["ticker"] = ticker
    frame["sector"] = sector
    return frame


def attach_pit_fundamentals(frame: pd.DataFrame) -> pd.DataFrame:
    """Merge point-in-time fundamental columns onto signal rows (filing_date-keyed).

    For each row's signal date d: latest cached 10-K with filing_date <= d gives
    levels/margins/solvency; the PREVIOUS such filing gives earnings-growth and
    a naive forward-EPS extrapolation proxy. Both come from the same PIT query
    machinery so nothing can see a future filing. Coverage stats are printed;
    missing values stay NaN (tree models handle them natively).
    """
    import sqlite3

    db_path = str(ROOT / "data" / "stocks.db")

    def _two_filings(ticker: str, as_of_iso: str):
        """Latest + previous filing on/before as_of via direct SQL (same rules as pit.py)."""
        cols = ("ticker", "filing_date", "period_end_date", "eps_diluted", "revenue",
                "gross_margin", "operating_margin", "net_margin", "fcf_margin",
                "debt_to_equity", "current_ratio", "net_income", "free_cash_flow")
        q = f"""SELECT {', '.join(cols)} FROM fundamentals
                WHERE ticker=? AND filing_date!='' AND filing_date<=?
                ORDER BY filing_date DESC LIMIT 2"""
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(q, (ticker.upper(), as_of_iso)).fetchall()]

    # Position-based iteration: the panel index has DUPLICATE dates across tickers,
    # so label lookups (get_loc/iloc[row-label]) are unsafe — collect per-position
    # lists instead and assign whole columns once at the end.
    out = frame.copy()
    fund_cols = ["fund_gross_margin", "fund_operating_margin", "fund_net_margin",
                 "fund_fcf_margin", "fund_debt_to_equity", "fund_current_ratio",
                 "fund_eps_diluted", "fund_revenue", "fund_pe_trailing",
                 "fund_earnings_yield", "fund_eps_growth_pit", "fund_fwd_eps_proxy"]
    values: dict[str, list[float]] = {c: [] for c in fund_cols}

    tickers = out["ticker"].tolist()
    dates = [ts.strftime("%Y-%m-%d") for ts in out.index]
    cache: dict[tuple[str, str], list] = {}
    covered = 0
    for tk, ds_iso in zip(tickers, dates):
        key = (tk, ds_iso)
        if key not in cache:
            cache[key] = _two_filings(tk, ds_iso)
        filings = cache[key]
        row_vals = {c: np.nan for c in fund_cols if c not in ("fund_pe_trailing", "fund_earnings_yield", "fund_fwd_pe_proxy")}
        if filings:
            latest = filings[0]
            for src, dst in (("gross_margin", "fund_gross_margin"), ("operating_margin", "fund_operating_margin"),
                             ("net_margin", "fund_net_margin"), ("fcf_margin", "fund_fcf_margin"),
                             ("debt_to_equity", "fund_debt_to_equity"), ("current_ratio", "fund_current_ratio"),
                             ("eps_diluted", "fund_eps_diluted"), ("revenue", "fund_revenue")):
                v = latest.get(src)
                row_vals[dst] = float(v) if v is not None else np.nan
            # growth between the two most recent PIT-visible filings + naive 1y-forward EPS proxy
            eps = latest.get("eps_diluted")
            if len(filings) >= 2 and eps is not None and filings[1].get("eps_diluted"):
                prev_eps = float(filings[1]["eps_diluted"])
                if prev_eps != 0:
                    growth = float(eps) / prev_eps - 1.0
                    row_vals["fund_eps_growth_pit"] = growth
                    row_vals["fund_fwd_eps_proxy"] = float(eps) * (1.0 + growth)   # NOT a consensus estimate — see notes iter 8
            covered += 1
        for c in fund_cols:
            values[c].append(row_vals.get(c, np.nan))

    for c in fund_cols:
        out[c] = values[c]

    print(f"[pit] fundamentals coverage: {covered}/{len(frame)} rows have a cached filing on/before signal date")
    return out


def attach_signal_close(prices_by_ticker: dict[str, pd.Series], frame: pd.DataFrame) -> pd.DataFrame:
    """Add `signal_close` (close of the signal day per ticker) so P/E multiples are
    computed against information genuinely available at decision time.
    Position-based (duplicate index dates across tickers make label reindex unsafe).
    """
    out = frame.copy()
    close_series = []
    for tk, ts in zip(out["ticker"].tolist(), out.index):
        px = prices_by_ticker.get(tk)
        if px is None or ts not in getattr(px, "index", ()):
            close_series.append(np.nan)
        else:
            v = px.get(ts, np.nan)
            close_series.append(float(v) if v is not None and np.isfinite(v) else np.nan)
    out["signal_close"] = close_series
    eps = out["fund_eps_diluted"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.where((eps != 0) & np.isfinite(eps), out["signal_close"].to_numpy(dtype=float) / eps, np.nan)
        ey = np.where(np.isfinite(eps), eps / out["signal_close"].to_numpy(dtype=float), np.nan)
    out["fund_pe_trailing"] = pe
    out["fund_earnings_yield"] = ey
    # fwd proxy multiple uses same close denominator
    fwd = out["fund_fwd_eps_proxy"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["fund_fwd_pe_proxy"] = np.where((fwd != 0) & np.isfinite(fwd),
                                            out["signal_close"].to_numpy(dtype=float) / fwd, np.nan)
    return out


def load_panel(force_rebuild: bool = False, refresh_prices: bool = True):
    """Build-or-load the cached sector panel + split tables.

    Cache stores (panel_frame_without_fundamentals_and_splits); fundamentals and
    signal-close attachment happen AFTER cache load so code changes there don't
    require re-pulling every ticker's bars from yfinance.
    """
    if PANEL_CACHE.exists() and not force_rebuild:
        with open(PANEL_CACHE, "rb") as f:
            blob = pickle.load(f)
        frame = blob["frame"]
        splits: PanelSplit = blob["splits"]
        prices: dict[str, pd.Series] = blob["prices"]
    else:
        t0 = time.time()
        spy_close = _fetch_spy_close()
        frames, prices = [], {}
        for tickers in SECTORS.values():
            for tk in tickers:
                fr = build_ticker_dataset(tk, spy_close=spy_close)
                if fr is None:
                    continue
                frames.append(fr)
                from src.signals import fetch_daily
                prices[tk] = fetch_daily(tk, period="max")["Close"]
        frame = pd.concat(frames).sort_index()
        print(f"[panel] built {len(frame)} rows across {frame['ticker'].nunique()} tickers "
              f"in {time.time()-t0:.1f}s | span {frame.index[0].date()} -> {frame.index[-1].date()}")
        splits = _make_splits(frame)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(PANEL_CACHE, "wb") as f:
            pickle.dump({"frame": frame, "splits": splits, "prices": prices}, f)

    # post-cache enrichment (cheap; safe to redo every load)
    enriched = attach_pit_fundamentals(frame.drop(columns=["signal_close"], errors="ignore"))
    enriched = attach_signal_close(prices, enriched)
    return enriched, splits


def _make_splits(frame: pd.DataFrame) -> PanelSplit:
    """Apply the user-specified date protocol with boundary purging.

    - holdout_dropped: signal dates >= 2026-01-01 removed entirely (never read).
    - train purge: any TRAIN row whose t_exit > TEST_START would carry test-era
      outcomes backwards into training labels -> excluded from train.
    - test purge: any TEST row whose t_exit > TEST_END reaches into the holdout
      year -> excluded so test metrics contain zero post-2025 information.
    Rows failing both train and test membership after purging are simply unused.
    All datetime comparisons run on tz-naive dates: yfinance signal indexes are
    tz-aware while label-side timestamps may be naive — comparing across the two
    raises TypeError, so we normalize BOTH sides before any boundary math.
    """
    idx = pd.DatetimeIndex(frame.index).tz_localize(None)          # normalize index to naive
    t_exit = pd.to_datetime(frame["t_exit"]).dt.tz_localize(None)  # same for exit spans
    notes: list[str] = []
    holdout_mask = np.asarray(idx >= pd.Timestamp("2026-01-01"))
    n_holdout = int(holdout_mask.sum())

    is_train_sig = (idx >= TRAIN_START) & (idx <= TRAIN_END)
    is_test_sig = (idx >= TEST_START) & (idx <= TEST_END)
    train_ok = is_train_sig & (t_exit < TEST_START)        # no span crossing into test
    test_ok = is_test_sig & (t_exit <= TEST_END)           # no span crossing into 2026+

    purged_tr = int((is_train_sig & ~train_ok).sum())
    purged_te = int((is_test_sig & ~test_ok).sum())
    notes.append(f"purged {purged_tr} train rows spanning into TEST; "
                 f"{purged_te} test rows spanning past {TEST_END.date()}")
    if n_holdout:
        notes.append(f"excluded {n_holdout} HOLDOUT-era signal rows (>=2026) entirely")
    return PanelSplit(train=train_ok.to_numpy(), test=test_ok.to_numpy(),
                      holdout_dropped=n_holdout,
                      purged_train_into_test=purged_tr, purged_test_into_holdout=purged_te,
                      notes=notes)


def split_masks(frame: pd.DataFrame, splits: PanelSplit):
    """Convenience boolean Series aligned to frame.index for the given splits."""
    return {"train": pd.Series(splits.train, index=frame.index),
            "test": pd.Series(splits.test, index=frame.index)}