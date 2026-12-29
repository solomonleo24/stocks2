"""Momentum-track dataset assembly — mirror of ``src.signals.dataset.build_dataset``.

Identical pipeline shape (fetch/accept bars -> feature_frame(X) + build_labels(y)
on the same index -> select candidate rows -> drop unlabelable windows ->
suppress overlapping trades -> strict no-NaN cleaning), with ONE substitution:
row selection uses :func:`src.ml_momentum.select_momentum_rows` (dislocation
slightly ABOVE equilibrium + continuation breakout bar) instead of the dip rule.

Everything else is imported READ-ONLY from the dip track so label geometry,
feature construction and cleaning guarantees stay byte-comparable across tracks:

* features  — ``src.signals.feature_frame`` (same six checklist groups);
* labels    — ``src.signals.labels.build_labels`` (same barrier geometry: entry at
  t+1 open, vol-scaled U/L barriers around E, H=40 default, net-of-cost y_ret);
* frames    — ``src.signals.dataset.Dataset`` dataclass (X/y/raw_windows/bar_index).

Usage::

    from src.ml_momentum import build_momentum_dataset

    ds = build_momentum_dataset("SPY")
    model.fit(ds.X[feature_cols], ds.y["y_meta"])
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.ml_momentum.selection import MOMENTUM_Z_THRESHOLD, select_momentum_rows
from src.signals import _normalize_ohlcv, fetch_daily, feature_frame
from src.signals.dataset import Dataset, _align_market, _log_summary
from src.signals.labels import DEFAULT_HORIZON, build_labels

__all__ = ["build_momentum_dataset"]


def build_momentum_dataset(
    ticker: Optional[str] = None,
    ohlcv: Optional[pd.DataFrame] = None,
    market_close: Optional[pd.Series] = None,
    period: str = "max",
    horizon: int = DEFAULT_HORIZON,
    profit_units: float = 1.0,
    stop_units: float = 1.5,
    cost_roundtrip: float = 0.002,
    stretch_col: str = "z_20",
    stretch_threshold: float = MOMENTUM_Z_THRESHOLD,
    stretch_lookback: int = 5,
    skip_overlapping_signals: bool = True,
    lookback_bars: int = 40,
) -> Dataset:
    """Build cleaned momentum-continuation candidate-trade (X, y) frames.

    Mirror of ``src.signals.dataset.build_dataset``; see that docstring for the
    full contract. Differences vs the dip builder, and only those:

    * selection is :func:`select_momentum_rows` — z-stretch ABOVE equilibrium
      within the lookback + close-above-prior-high continuation trigger;
    * parameters are named ``stretch_*`` rather than ``z_*`` because the sign
      convention matters here (+threshold), while every other default matches
      the frozen dip geometry exactly so cross-track reads stay honest.

    Args/Returns: identical semantics to ``build_dataset``; raises ValueError
    when no momentum candidate survives cleaning.
    """
    if (ticker is None) == (ohlcv is None):
        raise ValueError("provide exactly one of ticker=... or ohlcv=frame")

    df = _normalize_ohlcv(ohlcv) if ohlcv is not None else fetch_daily(ticker, period=period)
    name = ticker if ticker is not None else "custom"

    mkt = _align_market(market_close, df.index) if market_close is not None else None
    x_full = feature_frame(df, market_close=mkt)
    lab_full = build_labels(df, horizon=horizon, profit_units=profit_units,
                            stop_units=stop_units, cost_roundtrip=cost_roundtrip)

    signals = select_momentum_rows(df, stretch_col=stretch_col,
                                   stretch_threshold=stretch_threshold,
                                   stretch_lookback=stretch_lookback)
    n_raw = len(signals)

    # Cleaning step 1: fully labelable rows only (no tail-window NaN labels).
    label_cols = ["y_barrier", "y_ret", "y_meta", "t_exit"]
    kept_idx = [ts for ts in signals
                if ts in lab_full.index and lab_full.loc[ts, label_cols].notna().all()]

    # Cleaning step 2: one open trade per ticker at a time (identical greedy rule).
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
            f"{name}: no momentum candidate signal days survive cleaning "
            f"(raw signals={n_raw}, data ends {df.index[-1].date()}, H={horizon})"
        )

    idx_all = pd.DatetimeIndex(sorted(kept_idx))

    def _finite_rows(Xc: pd.DataFrame, yc: pd.DataFrame) -> np.ndarray:
        ok_x = np.isfinite(Xc.to_numpy(dtype=float)).all(axis=1)
        numeric_cols = yc.select_dtypes(include="number").columns
        ok_y = (np.isfinite(yc[numeric_cols].to_numpy(dtype=float)).all(axis=1)
                if len(numeric_cols) else np.ones(len(yc), dtype=bool))
        pos = df.index.get_indexer(Xc.index)
        ok_win = (pos + 1 >= lookback_bars) & (pos >= 0)   # window incl. signal bar fits in history
        return ok_x & ok_y & ok_win

    probe_X = x_full.loc[idx_all]
    probe_y = lab_full.loc[idx_all]

    # Degenerate-column drop BEFORE the row filter (same rationale as dip builder).
    stds = probe_X.std(axis=0, skipna=True)
    keep_cols = [c for c in probe_X.columns if bool((stds[c] == stds[c]) and stds[c] > 0)]
    dropped_degenerate = len(probe_X.columns) - len(keep_cols)
    probe_X = probe_X[keep_cols]

    keep_mask = _finite_rows(probe_X, probe_y)
    idx = idx_all[keep_mask]
    n_dropped_nan = int((~keep_mask).sum())

    X = probe_X.loc[idx].copy()
    y = probe_y.loc[idx].copy()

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
