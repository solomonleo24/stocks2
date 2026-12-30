"""Candidate-trade dataset assembly: ticker data in -> (X, y) frames out.

This is the glue layer between feature building and labels: read one ticker's
daily bars, run ``feature_frame`` for X, ``build_labels`` for the outcome
targets, select candidate dip entries per the Drift ML plan rules that live
in price data, and return two CLEANED frames indexed by signal day:

    build_dataset(ticker="SPY")  -> Dataset(X, y)

Cleaning guarantees (what makes them "the two required cleaned frames"):

1. **One row per candidate signal.** Rows are selected signal days only —
   stretch fired within lookback AND close broke above the prior day's high
   (see ``select_signal_rows``). Non-candidate bars never enter X or y.
2. **Fully labelable rows only.** Signal days whose outcome window extends
   past the data end (or lack sigma history) are dropped, so X and y carry no
   NaN label columns. Warmup rows without enough features drop automatically
   because they cannot be signals anyway (z-score undefined).
3. **No open trade overlap** (default). Per the plan ("skip new signals while
   a trade in that ticker is open"), later candidates overlapping an earlier
   kept trade's [entry .. t_exit] span are removed — greedy, chronological.
4. **X holds information through close of t only** — guaranteed upstream by
   feature_frame's causality contract; labels look forward BY DESIGN.
5. **Label plumbing never leaks into X.** The audit/comparator columns from
   barrier_labels (entry_price/upper/lower/exit_price/y_fixed/...) live on the
   y frame; X keeps only feature-frame columns, minus degenerate ones
   (constant after cleaning).

The invest-sleeve variant mentioned in the notes (6-12 month
benchmark-relative returns) would need a different entry rule set and longer
horizon; this module covers the swing dip program only for now.

Usage::

    from src.signals.dataset import build_dataset

    ds = build_dataset("SPY")            # or pass ohlcv=frame directly
    model.fit(ds.X[feature_cols], ds.y["y_meta"])

Per the research notes, the indicator networks may also take the raw price/
volume window instead of engineered features: ``ds.raw_windows[i]`` is the
``lookback_bars`` x 5 OHLCV block (Open, High, Low, Close, Volume — fixed
order) for signal i's most recent bars ending WITH the signal day. Scaling
belongs to the network; values here are as-published.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from src.signals.labels import DEFAULT_HORIZON, build_labels, select_signal_rows
from src.signals.setups import SetupSpec, direction_map, select_setup_rows


@dataclasses.dataclass(frozen=True)
class Dataset:
    """Aligned (X, y) candidate-trade frames for one ticker.

    Attributes:
        ticker: Symbol these rows came from ("custom" when built from a raw
            frame without an identity).
        X: Feature matrix — signal-day index x feature columns. Values are
            information available at the close of each signal day. Degenerate
            (zero-variance-after-cleaning) columns already dropped.
        y: Label frame on the SAME index/columns ordering as X — y_barrier
            (+1/-1/0), y_ret (net expected return), y_meta (take-or-skip),
            t_exit (close date, for purging and overlap weighting), plus
            audit columns entry_price/upper/lower/exit_price and comparison
            targets y_fixed/y_vol_scaled. Audit columns exist for inspection;
            never feed them to the model alongside predictions on new data.
        n_signals_before_cleaning: Raw count of selected signal days before
            unlabelable-window and overlap cleaning removed rows.
        raw_windows: Float array shaped ``(len(rows), lookback_bars, 5)``
            giving each row's raw OHLCV lookback block, channel order
            [Open, High, Low, Close, Volume], oldest bar first and the
            signal day last. Rows without a complete window never reach this
            field — NaN-removal drops them together with their X/y rows.
        lookback_bars: Window length backing ``raw_windows`` (documented on
            build_dataset).
        bar_index: The source ticker's full sorted bar-date index — lets
            :meth:`window_frame` label each lookback block with its real
            trading days.
    """

    ticker: str
    X: pd.DataFrame
    y: pd.DataFrame
    n_signals_before_cleaning: int
    raw_windows: np.ndarray = dataclasses.field(default_factory=lambda: np.empty((0, 0, 5)))
    lookback_bars: int = 40
    bar_index: Optional[pd.DatetimeIndex] = None

    def __len__(self) -> int:
        """Number of candidate-trade rows shared by X, y and raw_windows."""
        return len(self.X)

    def window_frame(self, i: int) -> pd.DataFrame:
        """Return row i's raw lookback as a labeled DataFrame.

        Args:
            i: Row position within the Dataset.

        Returns:
            Frame with columns Open/High/Low/Close/Volume; DatetimeIndex when
            ``bar_index`` was captured, otherwise integer positions. Oldest
            bar first, signal day last.
        """
        cols = ["Open", "High", "Low", "Close", "Volume"]
        arr = np.asarray(self.raw_windows[i])
        if self.bar_index is not None and hasattr(self.X.index, "get_loc"):
            # Signal day's position in the source bar series anchors the slice;
            # window_frame callers always have a Dataset whose X rows came
            # straight off that same index.
            signal_pos = int(self.bar_index.get_loc(self.X.index[i])) \
                if i < len(self.X) and self.X.index[i] in self.bar_index else -1
            start = signal_pos - (self.lookback_bars - 1)
            idx = self.bar_index[max(start, 0):signal_pos + 1]
        else:
            idx = range(len(arr))
        return pd.DataFrame(arr, index=idx, columns=cols)


def build_dataset(
    ticker: Optional[str] = None,
    ohlcv: Optional[pd.DataFrame] = None,
    market_close: Optional[pd.Series] = None,
    period: str = "max",
    horizon: int = DEFAULT_HORIZON,
    profit_units: float = 1.0,
    stop_units: float = 1.5,
    cost_roundtrip: float = 0.002,
    z_col: str = "z_20",
    z_threshold: float = -1.5,
    z_lookback: int = 5,
    skip_overlapping_signals: bool = True,
    lookback_bars: int = 40,
    setups: Optional[list[SetupSpec]] = None,
) -> Dataset:
    """Build cleaned candidate-trade (X, y) frames from one ticker's bars.

    Pipeline: fetch/accept daily OHLCV -> feature_frame(X) + build_labels(y)
    in parallel on the same index -> select candidate signal days -> drop
    unlabelable windows -> optionally suppress signals overlapping an open
    trade -> return aligned frames.

    Args:
        ticker: Symbol to fetch via fetch_daily when ``ohlcv`` is not given.
        ohlcv: Pre-loaded daily bars (canonical or lowercase Open/High/Low/
            Close/Volume columns). Takes precedence over ``ticker``.
        market_close: Optional index closes enabling cross-sectional features;
            reindexed onto the bar dates internally. Omit for single-ticker X.
        period: yfinance lookback used only with ``ticker`` ("max" default —
            labels need horizon bars AFTER every signal, so short periods
            silently shrink the usable set).
        horizon: H trading days per trade (plan default 40).
        profit_units: Profit-barrier width in holding-period vol units.
        stop_units: Stop-barrier width in the same units.
        cost_roundtrip: Round-trip costs baked into net-return labels.
        z_col / z_threshold / z_lookback: Dip-entry stretch rule parameters.
        skip_overlapping_signals: When True (default), a later signal inside
            an earlier kept trade's [entry .. t_exit] span is removed, matching
            the plan's one-open-trade-per-ticker rule.
        lookback_bars: Raw OHLCV window length stored per row in
            ``Dataset.raw_windows`` for raw-window indicator networks. Rows
            lacking a complete window are dropped with NaN rows.
        setups: Optional unified setup specs (from src.signals.setups;
            default all four via DEFAULT_SETUPS when given a non-empty list).
            When supplied, candidate selection switches from the legacy
            dip-rule parameters above to the declarative classes, labels mirror
            geometry per trade direction, and y gains ``setup_classes``
            ('|'-joined class names; no cross-class dedupe means one day may
            carry several) plus a numeric ``direction`` column. Ignored when
            None → exact legacy dip-only behavior.

    Returns:
        Dataset whose X and y share exactly the surviving signal-day index
        and contain no NaN rows. Raises ValueError when no candidate survives
        cleaning (caller should widen thresholds or check data quality).

    Raises:
        KeyError: Missing OHLCV column or unknown feature column.
        ValueError: No labelable candidate signals after selection/cleaning.
    """
    if (ticker is None) == (ohlcv is None):
        raise ValueError("provide exactly one of ticker=... or ohlcv=frame")

    from src.signals import _normalize_ohlcv, fetch_daily, feature_frame

    # Both branches run through _normalize_ohlcv (canonical casing AND drops
    # incomplete-session placeholder bars): select_setup_rows / direction_map /
    # raw-window slicing below all assume one gap-free index shared with feats.
    df = _normalize_ohlcv(ohlcv if ohlcv is not None else fetch_daily(ticker, period=period))
    name = ticker if ticker is not None else "custom"

    # Cross-sectional columns come along only with market data; keep schema stable.
    mkt = _align_market(market_close, df.index) if market_close is not None else None
    use_setups = bool(setups)
    feats = feature_frame(df, market_close=mkt)

    x_full = feats                                                 # single build shared by both modes

    if use_setups:
        from src.signals.setups import DEFAULT_SETUPS as _DS  # anchor doc; explicit list wins
        sel = select_setup_rows(df, features=feats, setups=list(setups))
        dirs_series = direction_map(sel, df.index)                 # +1/-1/NaN per bar; unselected NaN
        # No cross-class dedupe (D3): all qualifying classes on one date join that
        # row's setup_classes label instead of suppressing siblings. A day carries at
        # most ONE direction because up/down triggers are mutually exclusive in price.
        classes_by_day = (sel.assign(signal_date=pd.to_datetime(sel["signal_date"]))
                            .groupby("signal_date")["setup_class"]
                            .apply(lambda s: "|".join(sorted(s))))
        signals = pd.DatetimeIndex(classes_by_day.index)
        lab_full = build_labels(df, horizon=horizon, profit_units=profit_units,
                                stop_units=stop_units, cost_roundtrip=cost_roundtrip,
                                directions=dirs_series)
        y_dir_col = dirs_series.reindex(df.index).astype(float)    # numeric column for y audit trail
    else:
        signals = select_signal_rows(df, z_col=z_col, z_threshold=z_threshold,
                                     z_lookback=z_lookback)
        dirs_series = None
        lab_full = build_labels(df, horizon=horizon, profit_units=profit_units,
                                stop_units=stop_units, cost_roundtrip=cost_roundtrip)
    n_raw = len(signals)

    # Cleaning step 1: fully labelable rows only (no tail-window NaN labels).
    label_cols = ["y_barrier", "y_ret", "y_meta", "t_exit"]
    kept_idx = [ts for ts in signals
                if ts in lab_full.index and lab_full.loc[ts, label_cols].notna().all()]

    # Cleaning step 2 (default): one open trade per ticker at a time — drop
    # candidates whose ENTRY falls inside an earlier kept trade's span.
    if skip_overlapping_signals and kept_idx:
        filtered: list[pd.Timestamp] = []
        busy_until: Optional[pd.Timestamp] = None
        for ts in sorted(kept_idx):                       # chronological
            entry_date = df.index[df.index.get_loc(ts)] + pd.Timedelta(days=1)
            exit_date = lab_full.loc[ts, "t_exit"]
            if busy_until is not None and entry_date <= busy_until:
                continue                                   # overlapping trade still open
            filtered.append(ts)
            busy_until = exit_date
        kept_idx = filtered

    if not kept_idx:
        raise ValueError(
            f"{name}: no candidate signal days survive cleaning "
            f"(raw signals={n_raw}, data ends {df.index[-1].date()}, H={horizon})"
        )

    idx_all = pd.DatetimeIndex(sorted(kept_idx))

    # Cleaning step 3: strict no-NaN policy across ALL THREE artifacts — any
    # row with a non-finite value anywhere in X or in y's numeric columns, or
    # without a complete raw-lookback block, is dropped from every frame at once.
    def _finite_rows(Xc: pd.DataFrame, yc: pd.DataFrame) -> np.ndarray:
        ok_x = np.isfinite(Xc.to_numpy(dtype=float)).all(axis=1)
        numeric_cols = yc.select_dtypes(include="number").columns
        ok_y = (np.isfinite(yc[numeric_cols].to_numpy(dtype=float)).all(axis=1)
                if len(numeric_cols) else np.ones(len(yc), dtype=bool))
        pos = df.index.get_indexer(Xc.index)
        ok_win = (pos + 1 >= lookback_bars) & (pos >= 0)   # window incl. signal bar fits in history
        return ok_x & ok_y & ok_win

    # Labels are built ONCE here using whichever selection mode is active;
    # kept_idx already guarantees labelability on its rows.
    probe_X = x_full.loc[idx_all]
    probe_y = lab_full.loc[idx_all]

    # Degenerate-column drop must run BEFORE the row filter: without market
    # data the cross-sectional group is an all-NaN placeholder block that would
    # otherwise flag every row as uncleanable.
    stds = probe_X.std(axis=0, skipna=True)
    keep_cols = [c for c in probe_X.columns if bool((stds[c] == stds[c]) and stds[c] > 0)]
    dropped_degenerate = len(probe_X.columns) - len(keep_cols)
    probe_X = probe_X[keep_cols]

    keep_mask = _finite_rows(probe_X, probe_y)
    idx = idx_all[keep_mask]
    n_dropped_nan = int((~keep_mask).sum())

    X = probe_X.loc[idx].copy()
    y = probe_y.loc[idx].copy()
    if use_setups:
        # Unified-mode provenance on the label frame itself (never leaks into X):
        # which classes fired that day ('|'-joined) and the trade's signed direction.
        y["setup_classes"] = classes_by_day.reindex(idx).astype(str)
        y["direction"] = y_dir_col.reindex(idx)

    # Raw lookback blocks for the retained rows: [t - L + 1 .. t] inclusive,
    # oldest first; channels pinned to fixed OHLCV order. Rows here already
    # passed the complete-window check above, so slicing never pads or wraps.
    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]
    arr = df[ohlcv_cols].to_numpy(dtype=float)
    pos_final = df.index.get_indexer(idx)
    if len(pos_final):
        raw_windows = np.stack([arr[p - lookback_bars + 1:p + 1] for p in pos_final])
    else:
        raw_windows = np.empty((0, lookback_bars, 5), dtype=float)

    ds = Dataset(ticker=name, X=X, y=y, n_signals_before_cleaning=n_raw,
                 raw_windows=raw_windows, lookback_bars=lookback_bars,
                 bar_index=df.index)
    _log_summary(ds, dropped_degenerate=dropped_degenerate, horizon=horizon,
                 dropped_nan=n_dropped_nan)
    return ds


def _align_market(market_close: Optional[pd.Series], index: pd.DatetimeIndex) -> Optional[pd.Series]:
    """Forward-fill a market series onto bar dates without crossing gaps."""
    if market_close is None:
        return None
    s = pd.Series(market_close)
    s.index = pd.DatetimeIndex(s.index)
    return s.reindex(index).ffill(limit=5)


def _log_summary(ds: Dataset, dropped_degenerate: int, horizon: int,
                 dropped_nan: int = 0) -> None:
    """One-line audit trail of what cleaning produced (stdout-friendly).

    In unified-setup mode the class mix ('setup_classes' column) is appended so
    a single glance shows both outcome balance and which candidates populated
    the frame — momentum vs reversion proportions matter when comparing tracks.
    """
    labeled = ds.y["y_barrier"].value_counts(normalize=True).sort_index()
    dist = "/".join(f"{int(k * 1):>2}:{v:.2f}" for k, v in labeled.items())
    extra = ""
    if "setup_classes" in ds.y.columns:
        mix = (ds.y["setup_classes"].str.split("|").explode().value_counts(normalize=True)
               .round(2).to_dict())
        extra = f" | classes={mix}"
    print(
        f"[dataset] {ds.ticker}: {ds.n_signals_before_cleaning} raw signals -> "
        f"{len(ds)} rows (dropped NaN/incomplete-window: {dropped_nan}) | "
        f"features={ds.X.shape[1]} (dropped degenerate: {dropped_degenerate}) "
        f"| barrier mix -1/0/+1 = {dist} | win-rate(y_meta)="
        f"{ds.y['y_meta'].mean():.3f} | mean net ret={ds.y['y_ret'].mean():+.2%}{extra}"
    )


__all__ = ["Dataset", "build_dataset"]