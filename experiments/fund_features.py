"""Phase-3 fundamental FEATURE construction for the sector panel (TTM/dislocation track).

Builds two families of point-in-time-safe features from the local EDGAR caches
(annual ``fundamentals`` + quarterly ``quarterly_fundamentals`` tables), then
exposes them to the iteration functions in ``experiments/__init__.py``:

ISOLATION family (``ff_*``): each ticker's own fundamental trajectory at its own
signal date — TTM earnings growth, YoY same-quarter growth, acceleration, margin
trend, and TTM multiples vs signal-day close. The user hypothesis these serve:
trailing-multiple dynamics separate a DISLOCATED stock (earnings falling while
price lags / multiple already compressed on bad news) from one going through a
genuine REVALUATION (earnings outrunning price -> trailing multiple compressing
even as the stock rises).

PEER-RELATIVE family (``prz__*``): the same quantities expressed against the
ticker's SECTOR contemporaneous window (rows of sibling tickers whose signal
date falls within +/- PEER_WINDOW_DAYS). "Cheap" and "improving" only mean
something relative to peers, so every isolation feature gets a peer z-score.

PIT safety: every row is served by filings with ``filing_date <= signal_date``,
served through src.fundamentals.pit.get_filings_as_of semantics replicated with
a per-ticker bisect cache (same rules, no network, fast enough for 1k+ rows).

Granularity caveat (documented in .agents/notes/ml_edge_iterations.md Phase 2b):
quarterly coverage begins ~2015 (backfill start), so quarterly-basis features
are NaN for early-era signals — never imputed; iterations report era coverage
before drawing any conclusion. Annual fallback columns (fund_eps_growth_pit etc.)
already exist from iter 8 and are reused as-is where noted.
"""
from __future__ import annotations

import bisect
import pickle
import sqlite3
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".agents" / "cache"
FEATURES_CACHE = CACHE_DIR / "fund_features.pkl"

# Peer-window parameters LOCKED before any outcome was read (coverage-density-only
# decision; see Phase-3 notes): PAST-ONLY 60-day window, >=3 siblings. Sibling values
# come from sector-mates' OWN earlier signal rows, whose fundamental values are keyed
# by their filing dates <= their row date < our row date -> no lookahead possible.
PEER_WINDOW_DAYS = 60         # how far BACK a sibling row may sit (never forward)
MIN_PEER_COUNT = 3            # below this many sibling values -> peer z stays NaN

# Columns pulled from the DB union view. Must stay a SUBSET of
# src.fundamentals.pit.PIT_UNION_COLUMNS — that shared contract is what lets
# feature code read common rows (margins, debt, shares) from whichever filing
# type is fresher for the signal date (see _pick_common below).
from src.fundamentals.pit import PIT_UNION_COLUMNS as _PIT_CONTRACT  # noqa: E402

_UNION_COLS = tuple(c for c in (
    "form", "filing_date", "period_end_date", "revenue", "net_income",
    "operating_income", "free_cash_flow", "eps_diluted", "total_assets",
    "cash_and_equivalents", "stockholders_equity", "fiscal_year", "quarter_label",
    # Shared raw rows + derived ratios (10-K/10-Q parity alignment):
    "gross_profit", "cost_of_revenue", "inventories", "accounts_receivable_net",
    "current_liabilities", "long_term_debt", "short_term_debt",
    "common_shares_outstanding", "capital_expenditures",
    "operating_margin", "net_margin", "roa", "roe",
    "debt_to_equity", "current_ratio", "asset_turnover", "fcf_margin",
) if c in _PIT_CONTRACT)
assert not (set(_UNION_COLS) - set(_PIT_CONTRACT)), \
    f"fund_features union cols drifted from pit contract: {set(_UNION_COLS) - set(_PIT_CONTRACT)}"


def _pick_common(annual_rows: list[dict], quarterly_rows: list[dict]) -> dict:
    """One merged row of COMMON fields, freshest filing type winning per field.

    Both 10-K and 10-Q rows expose the SAME shared column set (raw values +
    derived ratios); whichever side last filed a usable value for each field is
    what models should see. Ties broken toward the quarterly row only when its
    filing_date strictly exceeds the annual one (never on equal dates — an
    amended 10-K supersedes same-day noise).

    Args:
        annual_rows: Newest-first 10-K dicts (pit-visible slice).
        quarterly_rows: Newest-first 10-Q dicts (pit-visible slice).

    Returns:
        Merged dict keyed by _UNION_COLS; missing values stay None.
    """
    ann = annual_rows[0] if annual_rows else {}
    qtr = quarterly_rows[0] if quarterly_rows else {}
    ann_filed = str(ann.get("filing_date") or "")
    qtr_filed = str(qtr.get("filing_date") or "")
    out: dict = {}
    for col in _UNION_COLS:
        if col in ("form",):
            continue
        av, qv = ann.get(col), qtr.get(col)
        # Freshest-wins per field; equal dates prefer the ANNUAL basis (full-year
        # figures are more complete than a stub quarter) unless only the q has it.
        if qv is not None and (av is None or qtr_filed > ann_filed):
            out[col] = qv
        elif av is not None:
            out[col] = av
        else:
            out[col] = qv  # both None — keep key presence stable
    return out


# ────────────────────────────────────────────────────────────── PIT filing store

def _naive_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Normalize a DatetimeIndex to tz-naive (yfinance indexes are America/New_York)."""
    return index.tz_convert(None) if getattr(index, "tz", None) is not None else index




def _load_ticker_filings(ticker: str, db_path: Optional[str] = None) -> tuple[list[dict], list[dict]]:
    """Return (annual_rows, quarterly_rows), each sorted by filing_date ASC then period DESC.

    Both row sets carry the SAME pit.PIT_UNION_COLUMNS key set (missing values
    are None), which is what lets feature code pull a common metric from
    whichever filing type last filed it (_pick_common freshest-wins).

    Args:
        ticker: Stock ticker symbol.
        db_path: SQLite path override (defaults to data/stocks.db).

    Returns:
        Tuple of row-dict lists; either may be empty.
    """
    path = str(db_path or ROOT / "data" / "stocks.db")
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        ann_schema = {r[1] for r in conn.execute("PRAGMA table_info(fundamentals)")}
        sel_cols = [c if c != "form" else "'10-K' AS form" for c in _UNION_COLS]
        annual_sel = []
        for c, base in zip(_UNION_COLS, sel_cols):
            if c == "form":
                annual_sel.append(base)
            elif c in ann_schema:
                annual_sel.append("shares_outstanding AS common_shares_outstanding"
                                  if c == "common_shares_outstanding" else c)
            elif c in ("fiscal_year", "quarter_label"):
                annual_sel.append(f"CAST(NULL AS TEXT) AS {c}")
            else:
                annual_sel.append(f"CAST(NULL AS REAL) AS {c}")
        annual = [dict(r) for r in conn.execute(f"""
            SELECT {', '.join(annual_sel)} FROM fundamentals
            WHERE ticker=? AND filing_date IS NOT NULL AND filing_date != ''""", (ticker.upper(),))]
        try:
            q_cols = ", ".join(
                c if c not in ("form", "common_shares_outstanding")
                else ("COALESCE(form, '10-Q') AS form" if c == "form"
                      else "shares_outstanding AS common_shares_outstanding")
                for c in _UNION_COLS)
            quarterly = [dict(r) for r in conn.execute(f"""
                SELECT {q_cols} FROM quarterly_fundamentals
                WHERE ticker=? AND filing_date IS NOT NULL AND filing_date != ''""", (ticker.upper(),))]
        except sqlite3.OperationalError:
            quarterly = []

    annual.sort(key=lambda r: (r.get("filing_date") or "",))
    quarterly.sort(key=lambda r: (r.get("filing_date") or "", r.get("period_end_date") or ""))
    return annual, quarterly


class _PitIndex:
    """Bisect-based PIT slices over cached per-ticker filing lists."""

    def __init__(self) -> None:
        self._annual: dict[str, tuple[list, list]] = {}     # ticker -> (rows, filing_dates asc)
        self._quarterly: dict[str, tuple[list, list]] = {}
        self._loaded: set[str] = set()

    def visible(self, ticker: str, as_of_iso: str) -> tuple[list[dict], list[dict]]:
        """Filings filed on/before ``as_of_iso``: (annual newest-first, quarterly newest-first)."""
        tk = ticker.upper()
        if tk not in self._loaded:
            ann, qtr = _load_ticker_filings(tk)
            self._annual[tk] = (ann, [r["filing_date"] for r in ann])
            self._quarterly[tk] = (qtr, [r["filing_date"] for r in qtr])
            self._loaded.add(tk)
        out = []
        for store in (self._annual, self._quarterly):
            rows, dates = store[tk]
            hi = bisect.bisect_right(dates, as_of_iso)
            out.append(list(reversed(rows[:hi])))          # newest first, PIT cutoff applied
        return out[0], out[1]


_PIT = _PitIndex()


# ──────────────────────────────────────────────────────────── per-row extraction

def _dedupe_periods(rows: list[dict], field: str = "period_end_date") -> list[dict]:
    """Keep the latest-filed row per period_end_date; returns oldest-first order."""
    best: dict[str, dict] = {}
    for r in rows:                       # rows arrive newest-first
        p = r.get(field) or ""
        if p and p not in best:
            best[p] = r
    return list(reversed(best.values()))  # oldest -> newest by period


def _yoy_pair(q_rows: list[dict], metric: str) -> Optional[float]:
    """Growth of ``metric`` vs the SAME quarter one fiscal year earlier.

    Matches on (fiscal_year - 1, same quarter_label) when labels exist; falls
    back to a period_end ~365±45 days apart. ``q_rows`` must be oldest-first,
    de-duplicated periods with non-null ``metric`` filtered by caller.

    Args:
        q_rows: Quarterly rows, oldest first.
        metric: Column name ('revenue', 'net_income', 'eps_diluted').

    Returns:
        Growth ratio (cur/prior - 1) or None when no aligned pair exists.
    """
    if len(q_rows) < 2:
        return None
    latest = q_rows[-1]
    cur_val = latest.get(metric)
    if cur_val is None:
        return None
    cur_fy = (latest.get("fiscal_year") or (latest.get("period_end_date") or "")[:4])
    qlab = latest.get("quarter_label")
    prior = None
    for r in reversed(q_rows[:-1]):
        try:
            fy_match = str(r.get("fiscal_year") or (r.get("period_end_date") or "")[:4]) == \
                       (str(int(cur_fy) - 1) if str(cur_fy).isdigit() else "")
        except ValueError:
            fy_match = False
        lab_match = (qlab is None and r.get("quarter_label") is None) or (qlab == r.get("quarter_label"))
        pe, pp = r.get("period_end_date") or "", latest.get("period_end_date") or ""
        date_close = False
        if pe and pp:
            try:
                delta = abs((date.fromisoformat(pp) - date.fromisoformat(pe)).days)
                date_close = 320 <= delta <= 410
            except ValueError:
                pass
        if (fy_match and lab_match) or date_close:
            prior = r
            break
    if prior is None or prior.get(metric) is None or float(prior[metric]) == 0:
        return None
    return float(cur_val) / float(prior[metric]) - 1.0


def _ttm_window(q_rows: list[dict], metric: str) -> tuple[Optional[float], Optional[float]]:
    """Sum the last up-to-4 single-quarter values for TTM, plus prior-year window.

    Requires >=3 quarters spanning <=548 days for 'now', same bar for the
    trailing 4-quarter window ~1 year earlier; both windows must not overlap.

    Args:
        q_rows: Quarterly rows oldest-first, periods de-duplicated.
        metric: Value column ('revenue' etc.).

    Returns:
        (ttm_now, ttm_prior_year) — either may be None when data is too thin.
    """
    dated = [r for r in q_rows if r.get("period_end_date") and r.get(metric) is not None]
    if len(dated) < 6:
        return None, None
    try:
        ends = [date.fromisoformat(r["period_end_date"]) for r in dated]
    except ValueError:
        return None, None

    def _window(end_idx_lo: int, end_idx_hi: int):
        # consecutive-index window ending at position end_idx_hi within `dated`
        vals, span_ok = [], True
        for i in range(end_idx_lo, end_idx_hi + 1):
            vals.append(float(dated[i][metric]))
        if len(vals) >= 3 and (ends[end_idx_hi] - ends[end_idx_lo]).days <= 548:
            return sum(vals)
        return None

    n = len(dated)
    ttm_now = _window(max(0, n - 4), n - 1)
    ttm_prior = _window(max(0, n - 8), max(-1, n - 5))
    return ttm_now, ttm_prior


def _row_features(ticker: str, as_of_iso: str, close: float) -> dict:
    """All isolation-basis features for one signal row (NaN when unavailable)."""
    annual, quarterly = _PIT.visible(ticker, as_of_iso)
    q = _dedupe_periods(quarterly)                       # oldest-first periods
    a = _dedupe_periods(annual)                          # oldest-first fiscal years
    out = {k: np.nan for k in (
        "ff_rev_yoy", "ff_eps_yoy", "ff_accel_rev", "ff_accel_eps",
        "ff_margin_delta_q", "ff_ttm_earnings_yield", "ff_ttm_pe", "ff_ttm_eps_g",
    )}

    rev_rows = [r for r in q if r.get("revenue") is not None]
    ni_rows = [r for r in q if r.get("net_income") is not None]
    eps_rows = [r for r in q if r.get("eps_diluted") is not None and r.get("eps_diluted") != 0]

    g = _yoy_pair(rev_rows, "revenue") if len(rev_rows) >= 2 else None
    out["ff_rev_yoy"] = g if g is not None else np.nan
    g = _yoy_pair(eps_rows, "eps_diluted") if len(eps_rows) >= 2 else None
    out["ff_eps_yoy"] = g if g is not None else np.nan

    # acceleration: current YoY minus the one-computed-earlier pair's YoY
    def _accel(rows, metric):
        g_now = _yoy_pair(rows, metric)
        if g_now is None or len(rows) < 4:
            return np.nan
        g_prev = _yoy_pair(rows[:-1], metric)   # drop latest quarter -> its own YoY
        return np.nan if g_prev is None else (g_now - g_prev)

    out["ff_accel_rev"] = _accel(rev_rows, "revenue") if len(rev_rows) >= 4 else np.nan
    out["ff_accel_eps"] = _accel(eps_rows, "eps_diluted") if len(eps_rows) >= 4 else np.nan

    # quarterly margin trend: net-income margin of last two complete quarters
    comp = [r for r in q if r.get("net_income") is not None and r.get("revenue")]
    if len(comp) >= 2:
        m1, m0 = comp[-1], comp[-2]
        try:
            out["ff_margin_delta_q"] = float(m1["net_income"]) / float(m1["revenue"]) \
                                      - float(m0["net_income"]) / float(m0["revenue"])
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    # TTM multiples against signal-day close (the user's core dislocated-vs-
    # revaluation quantity): TTM EPS from <=4 single-quarter rows; trailing P/E
    # and earnings yield at decision-time price. Also YoY TTM growth when both
    # windows resolve — the cleanest 'earnings outrunning price' reading.
    ttm_now, ttm_prior = _ttm_window(eps_rows, "eps_diluted")
    rev_ttm_now, rev_ttm_prior = _ttm_window(rev_rows, "revenue")
    ni_ttm_now, _ = _ttm_window(ni_rows, "net_income")
    eps_for_pe = ttm_now if ttm_now is not None else ni_ttm_now
    if eps_for_pe is not None and np.isfinite(close) and close > 0 and abs(eps_for_pe) > 1e-9:
        out["ff_ttm_earnings_yield"] = eps_for_pe / close
        out["ff_ttm_pe"] = close / eps_for_pe
    if ttm_now is not None and ttm_prior not in (None, 0) and ttm_now != 0:
        out["ff_ttm_eps_g"] = ttm_now / abs(ttm_prior) - 1.0

    return out


# ───────────────────────────────────────────────────────────── peer-relative layer

def build_fund_features(frame: pd.DataFrame, db_path: Optional[str] = None,
                        force: bool = False) -> pd.DataFrame:
    """Attach isolation + peer-relative fundamental feature columns to the panel.

    Position-based iteration (panel index has duplicate dates across tickers —
    label-based reindex is unsafe). Peer z-scores use SECTOR-mates whose signal
    date lies within +/- PEER_WINDOW_DAYS of the row's date; below MIN_PEER_COUNT
    siblings the z stays NaN rather than pretending precision.

    Args:
        frame: Enriched panel from multi_panel.load_panel() (must carry ticker,
            sector, signal_close columns).
        db_path: SQLite override (default data/stocks.db).
        force: Recompute even when a cached pickle exists.

    Returns:
        Copy of ``frame`` with ff_* (isolation) and prz__* (peer-z) columns added.
    """
    global _PIT
    if not force and FEATURES_CACHE.exists():
        with open(FEATURES_CACHE, "rb") as f:
            blob = pickle.load(f)
        same_rows = len(frame) == len(blob.get("index", ())) and \
            bool((_naive_index(pd.DatetimeIndex(frame.index)) == _naive_index(pd.DatetimeIndex(blob["index"]))).all())
        if same_rows:
            out = frame.copy()
            for c, vals in zip(blob["columns"], blob["matrix_cols"]):
                out[c] = vals
            print(f"[fund-features] loaded {len(blob['columns'])} cached feature columns "
                  f"for {len(frame)} rows")
            return out
        print("[fund-features] cache row-shape mismatch — rebuilding")

    _PIT = _PitIndex()
    out = frame.copy()
    iso_cols = ["ff_rev_yoy", "ff_eps_yoy", "ff_accel_rev", "ff_accel_eps",
                "ff_margin_delta_q", "ff_ttm_earnings_yield", "ff_ttm_pe", "ff_ttm_eps_g"]
    dates = [ts.strftime("%Y-%m-%d") for ts in _naive_index(pd.DatetimeIndex(frame.index))]
    tickers = out["ticker"].tolist()
    closes = out["signal_close"].to_numpy(dtype=float) if "signal_close" in out else np.full(len(out), np.nan)

    values: dict[str, list[float]] = {c: [] for c in iso_cols}
    row_cache: dict[tuple[str, str], dict] = {}
    covered = 0
    for tk, d_iso, px in zip(tickers, dates, closes):
        key = (tk, d_iso)
        if key not in row_cache:
            row_cache[key] = _row_features(tk, d_iso, float(px))
        feats = row_cache[key]
        if any(np.isfinite(v) for v in feats.values()):
            covered += 1
        for c in iso_cols:
            values[c].append(feats.get(c, np.nan))
    for c in iso_cols:
        out[c] = values[c]

    # peer-relative z-scores on a fixed subset (isolation levels + existing annual multiples).
    # Past-only window: sibling rows must have signal dates in [d - PEER_WINDOW_DAYS, d),
    # so every value entering the comparison was observable before our decision date.
    peer_sources = ["ff_rev_yoy", "ff_eps_yoy", "ff_accel_eps", "ff_margin_delta_q",
                    "ff_ttm_earnings_yield", "fund_pe_trailing"]
    ts_naive = _naive_index(pd.DatetimeIndex(frame.index))
    sectors_arr = np.asarray(out["sector"].tolist())
    day_window = np.timedelta64(PEER_WINDOW_DAYS, "D")

    for col_src in peer_sources:
        src_vals = out[col_src].to_numpy(dtype=float) if col_src in out.columns else np.full(len(out), np.nan)
        finite_all = np.isfinite(src_vals)
        res = np.full(len(out), np.nan)
        for sec in pd.unique(sectors_arr):
            idxs = np.where(sectors_arr == sec)[0]
            ds = np.asarray(ts_naive[idxs]).astype("datetime64[ns]")
            vals_sec = src_vals[idxs]
            ok_sec = finite_all[idxs]
            for i_local in range(len(idxs)):
                v = vals_sec[i_local]
                if not np.isfinite(v):
                    continue
                lo = ds[i_local] - day_window
                # strictly-earlier-or-same-day siblings within the past window (exclude self row)
                w = np.searchsorted(ds, lo, side="left")
                peers = vals_sec[w:i_local][ok_sec[w:i_local]]
                if len(peers) < MIN_PEER_COUNT:
                    continue
                med = float(np.median(peers))
                mad = float(np.median(np.abs(peers - med)))
                scale = mad * 1.4826 if mad > 0 else float(np.std(peers))
                res[idxs[i_local]] = (v - med) / scale if scale > 0 else 0.0
        out["prz_" + col_src] = res

    all_cols = iso_cols + ["prz_" + s for s in peer_sources]
    print(f"[fund-features] built {len(all_cols)} columns; "
          f"{covered}/{len(frame)} rows have ANY quarterly/annual feature coverage")
    # cache only when no db override (cache keyed to default DB contents)
    if db_path is None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(FEATURES_CACHE, "wb") as f:
            pickle.dump({"columns": all_cols, "index": pd.DatetimeIndex(frame.index),
                         "matrix_cols": [out[c].to_numpy() for c in all_cols]}, f)
    return out


def panel_folds(in_train_mask: np.ndarray, frame_index: pd.DatetimeIndex,
                t_exit: pd.Series, n_folds: int = 5):
    """Date-ordered expanding folds over TRAIN rows with cross-ticker DATE purging.

    Identical structure to iter9's fold builder (train thresholds come from each
    fold's own training block; validation blocks span the whole sector mix);
    factored here so Phase-3 iterations share one implementation.

    Args:
        in_train_mask: Boolean array over a frame that may contain TRAIN+TEST rows.
        frame_index: DatetimeIndex of the (TRAIN+TEST filtered) frame, tz-naive or aware.
        t_exit: Label-side trade exit timestamps aligned positionally.
        n_folds: Desired number of usable folds.

    Returns:
        List of (train_positions, val_positions) integer arrays into `frame`.
    """
    def _naive(s):
        s = pd.to_datetime(pd.Series(np.asarray(s)))
        return s.dt.tz_convert(None) if getattr(s.dt, "tz", None) is not None else s

    dates = pd.DatetimeIndex(_naive(frame_index))
    exits = _naive(t_exit).to_numpy()
    train_pos = np.where(in_train_mask)[0]
    edges = np.linspace(0, len(train_pos), n_folds + 1).astype(int)
    folds = []
    for i in range(n_folds):
        va_block = train_pos[edges[i]:edges[i + 1]]
        tr_block = train_pos[:edges[i]]
        if len(tr_block) < 30 or len(va_block) < 10:
            continue
        cutoff = dates[va_block[0]]
        keep = exits[tr_block] <= cutoff
        folds.append((tr_block[keep], va_block))
    return folds


def panel_gate_eval(folds, values: np.ndarray, y_ret: np.ndarray, y_meta: np.ndarray,
                    direction: str = "high") -> dict:
    """Fold-local-median gate EV evaluation (iter5/9 pattern) for one feature.

    Args:
        folds: Output of :func:`panel_folds`.
        values: Feature array aligned to the frame.
        y_ret / y_meta: Trade outcome arrays aligned to the frame.
        direction: 'high' takes rows >= fold median; 'low' takes <= median.

    Returns:
        Dict with gated n/EV/win plus take-all baseline EV/win on covered rows.
    """
    taken_r, taken_m, base_r, base_m = [], [], [], []
    for tr_b, va_b in folds:
        fin = np.isfinite(values[tr_b])
        thr = float(np.median(values[tr_b][fin])) if fin.any() else np.nan
        xv = values[va_b]
        ok = np.isfinite(xv)
        if not np.isfinite(thr):
            continue
        sel = ok & ((xv >= thr) if direction == "high" else (xv <= thr))
        taken_r.extend(y_ret[va_b][sel].tolist()); taken_m.extend(y_meta[va_b][sel].tolist())
        base_r.extend(y_ret[va_b][ok].tolist());   base_m.extend(y_meta[va_b][ok].tolist())
    return dict(n=len(taken_r), ev=float(np.mean(taken_r)) if taken_r else np.nan,
                win=float(np.mean(taken_m)) if taken_m else np.nan,
                base_ev=float(np.mean(base_r)) if base_r else np.nan,
                base_win=float(np.mean(base_m)) if base_m else np.nan,
                cov_n=len(base_r))


def panel_perm_p(folds, values: np.ndarray, y_ret: np.ndarray, y_meta: np.ndarray,
                 direction: str = "high", n_perms: int = 500, seed: int = 77) -> float:
    """One-sided permutation p-value for a gate's EV advantage over its covered take-all.

    Shuffles the feature WITHIN each fold's validation block (same construction as
    iter5/9): preserves marginal distribution and NaN pattern while breaking X<->y.

    Args:
        folds/values/y_ret/y_meta/direction: As in :func:`panel_gate_eval`.
        n_perms: Permutation count.
        seed: RNG seed.

    Returns:
        Empirical one-sided p-value of observing gated EV >= real EV.
    """
    rng = np.random.default_rng(seed)
    nulls = []
    obs = panel_gate_eval(folds, values, y_ret, y_meta, direction)["ev"]
    for _ in range(n_perms):
        tot = []
        for tr_b, va_b in folds:
            fin = np.isfinite(values[tr_b])
            thr = float(np.median(values[tr_b][fin])) if fin.any() else np.nan
            xv = rng.permutation(values[va_b])
            ok = np.isfinite(xv) & np.isfinite(thr)
            sel = ok & ((xv >= thr) if direction == "high" else (xv <= thr))
            if sel.any():
                tot.append(float(y_ret[va_b][sel].mean()))
        if tot:
            nulls.append(float(np.mean(tot)))
    if not nulls or not np.isfinite(obs):
        return float("nan")
    return float((np.asarray(nulls) >= obs).mean())


# Panel-run supervised CV is intentionally NOT here yet: iter13 adds it only if the
# slice-level iterations surface something worth a model round (per protocol — no
# throwing families at features that show zero permutation signal first).