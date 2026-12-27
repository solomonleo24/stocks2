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
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from src.signals.labels import DEFAULT_HORIZON, build_labels, select_signal_rows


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
    """

    ticker: str
    X: pd.DataFrame
    y: pd.DataFrame
    n_signals_before_cleaning: int

    def __len__(self) -> int:
        """Number of candidate-trade rows shared by X and y."""
        return len(self.X)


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

    df = _normalize_ohlcv(ohlcv) if ohlcv is not None else fetch_daily(ticker, period=period)
    name = ticker if ticker is not None else "custom"

    # Cross-sectional columns come along only with market data; keep schema stable.
    mkt = _align_market(market_close, df.index) if market_close is not None else None
    x_full = feature_frame(df, market_close=mkt)
    lab_full = build_labels(df, horizon=horizon, profit_units=profit_units,
                            stop_units=stop_units, cost_roundtrip=cost_roundtrip)

    signals = select_signal_rows(df, z_col=z_col, z_threshold=z_threshold,
                                 z_lookback=z_lookback)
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

    idx = pd.DatetimeIndex(sorted(kept_idx))
    X = x_full.loc[idx].copy()
    y = lab_full.loc[idx].copy()

    # Drop degenerate feature columns: all-NaN (pandas std -> NaN) or zero
    # variance across the surviving rows. Pandas' own std avoids the numpy
    # nanstd degrees-of-freedom RuntimeWarning entirely.
    stds = X.std(axis=0, skipna=True)
    keep_cols = [c for c in X.columns if bool((stds[c] == stds[c]) and stds[c] > 0)]
    dropped_degenerate = len(X.columns) - len(keep_cols)
    X = X[keep_cols]

    ds = Dataset(ticker=name, X=X, y=y, n_signals_before_cleaning=n_raw)
    _log_summary(ds, dropped_degenerate=dropped_degenerate, horizon=horizon)
    return ds


def _align_market(market_close: Optional[pd.Series], index: pd.DatetimeIndex) -> Optional[pd.Series]:
    """Forward-fill a market series onto bar dates without crossing gaps."""
    if market_close is None:
        return None
    s = pd.Series(market_close)
    s.index = pd.DatetimeIndex(s.index)
    return s.reindex(index).ffill(limit=5)


def _log_summary(ds: Dataset, dropped_degenerate: int, horizon: int) -> None:
    """One-line audit trail of what cleaning produced (stdout-friendly)."""
    labeled = ds.y["y_barrier"].value_counts(normalize=True).sort_index()
    dist = "/".join(f"{int(k * 1):>2}:{v:.2f}" for k, v in labeled.items())
    print(
        f"[dataset] {ds.ticker}: {ds.n_signals_before_cleaning} raw signals -> "
        f"{len(ds)} rows | features={ds.X.shape[1]} (dropped degenerate: {dropped_degenerate}) "
        f"| barrier mix -1/0/+1 = {dist} | win-rate(y_meta)="
        f"{ds.y['y_meta'].mean():.3f} | mean net ret={ds.y['y_ret'].mean():+.2%}"
    )


__all__ = ["Dataset", "build_dataset"]