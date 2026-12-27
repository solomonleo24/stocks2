"""Trade-outcome labels for meta-labeling dip entries (Drift ML plan).

The research plan (.agents/notes/Drift_ml_notes.md, "Labels and prediction
target") proposes trades with fixed rules — drift eligibility, deep stretch,
and a bullish trigger — and lets the model ACCEPT or SKIP each proposal.
These functions build ``y`` for exactly that setup:

    Row       one candidate trade: ticker observed at signal-day close t
    Entry     E = open of day t+1 (decisions after the close, next-day fills)
    Volatility sigma = trailing realized vol known AT t (default vol_20)
    Barriers  U = E * (1 + profit_units * sigma * sqrt(H))
              L = E * (1 - stop_units   * sigma * sqrt(H))
    Horizon   H trading days scanned starting WITH the entry bar
    Fills     gaps through a barrier fill at the OPEN; same-bar touches of
              both barriers assume the STOP came first (conservative);
              timeout exits at the close of bar t+H

Outputs per label spec:

    y_barrier  +1 / -1 / 0  (profit target / stop / neither in horizon)
    y_ret      exit_fill / E - 1 - round-trip cost   (net expected return)
    y_meta     1 if y_ret > 0 else 0                 (take-or-skip)
    t_exit     calendar date the trade closes        (purging & weighting)

Contract mirrors feature_frame: output length equals input length with NaN
where labels cannot be formed yet — warmup rows without enough history for
sigma, and final rows whose outcome window would extend past the data end.
Labels are pure look-AHEAD quantities by construction; the causality that
matters here is on the FEATURE side (X uses only info at close of t).

Comparison targets from the same plan ("compare these labels with fixed-
horizon and volatility-scaled returns") are provided alongside:

    fixed_horizon_return   C[t+H] / E - 1 - cost
    vol_scaled_return      fixed-horizon gross return / (sigma * sqrt(H))

Row selection (which signal dates become candidate trades: z_20 < -1.5
within the last 5 days, close above prior day's high, no overlapping open
trade per ticker) is a separate concern layered on top of ``feature_frame``
outputs — see select_signal_rows() as a first-pass selector using the two
price-only conditions from the plan. Quality/filters belong to the rules
baseline phase.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.features_stretch_reversal import feat_stretch_reversal
from src.signals.utils import safe_div

__all__ = [
    "barrier_labels",
    "fixed_horizon_return",
    "vol_scaled_return",
    "build_labels",
    "select_signal_rows",
]

DEFAULT_HORIZON = 40          # trading days, per plan
DEFAULT_PROFIT_UNITS = 1.0    # ~1 unit of holding-period volatility
DEFAULT_STOP_UNITS = 1.5      # ~1.5 units (plan allows up to 2)
DEFAULT_COST_ROUNDTRIP = 0.002  # example row in the plan uses 0.2%


def _daily_sigma(close: pd.Series, window: int = 20) -> pd.Series:
    """Trailing daily-return standard deviation known at each bar's close."""
    return close.pct_change().rolling(window, min_periods=window).std(ddof=1)


# ---------------------------------------------------------------------------
# Barrier labels (the core spec)
# ---------------------------------------------------------------------------

def barrier_labels(
    ohlcv: pd.DataFrame,
    sigma: pd.Series | None = None,
    horizon: int = DEFAULT_HORIZON,
    profit_units: float = DEFAULT_PROFIT_UNITS,
    stop_units: float = DEFAULT_STOP_UNITS,
    cost_roundtrip: float = DEFAULT_COST_ROUNDTRIP,
    sigma_window: int = 20,
) -> pd.DataFrame:
    """Compute y_barrier / y_ret / y_meta / t_exit for every signal day.

    Args:
        ohlcv: Daily bars indexed by date, oldest first, with Open/High/Low/
            Close columns (case-insensitive names accepted). Labels are read
            from ENTRY-bar forward data; Volume is not used here.
        sigma: Per-bar daily volatility known at each signal day's close,
            aligned to ``ohlcv.index``. Defaults to the trailing-``sigma_window``
            std of daily returns (vol_20), i.e. information available at t.
        horizon: H trading days scanned starting WITH the entry bar (t+1).
        profit_units: Profit-barrier width in holding-period vol units.
        stop_units: Stop-barrier width in the same units.
        cost_roundtrip: Round-trip costs subtracted from gross exit return.
        sigma_window: Lookback for default sigma when none supplied.

    Returns:
        DataFrame aligned with ``ohlcv`` (same length and index) with columns:

        * ``y_barrier`` — +1 profit target hit first, -1 stop hit first,
          0 neither within horizon; NaN where unlabelable.
        * ``y_ret`` — exit_fill / E - 1 - round-trip cost; NaN where
          unlabelable.
        * ``y_meta`` — 1 if y_ret > 0 else 0; NaN where unlabelable.
        * ``t_exit`` — Timestamp the trade closed on (barrier or timeout);
          NaT where unlabelable.
        * ``entry_price``, ``upper``, ``lower``, ``exit_price`` — audit trail
          of how each label was formed.
    """
    df = _normalize(ohlcv)
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    idx = df.index
    n = len(df)

    sig = (_daily_sigma(df["Close"], sigma_window).reindex(idx)
           if sigma is None else pd.Series(sigma).reindex(idx))
    sig_arr = sig.to_numpy(dtype=float)

    numeric_cols = ["y_barrier", "y_ret", "y_meta", "entry_price", "upper", "lower", "exit_price"]
    out = {col: np.full(n, np.nan) for col in numeric_cols}
    # Timestamps go through a Python list; pandas 3/numpy 2 reject building
    # NaT arrays directly via dtype coercion.
    t_exit_list: list[pd.Timestamp | None] = [None] * n
    sqrt_h = float(np.sqrt(horizon))

    for i in range(n):
        entry_j = i + 1                       # fill at next bar's open
        last_j = i + horizon                  # scan includes the entry bar (day 1 .. H)
        s = sig_arr[i]
        if entry_j >= n or last_j >= n or not np.isfinite(s):
            continue                          # window incomplete / warmup -> NaN

        e = o[entry_j]
        u = e * (1.0 + profit_units * s * sqrt_h)
        l_bar = e * (1.0 - stop_units * s * sqrt_h)
        outcome = 0                           # timeout: exit at close of final bar
        exit_fill = c[last_j]

        for j in range(entry_j, last_j + 1):
            gap_up = o[j] >= u
            gap_dn = o[j] <= l_bar
            hit_low = l[j] <= l_bar
            hit_high = h[j] >= u
            if gap_up:                        # gapped through target: fill at open
                outcome, exit_fill = 1, o[j]
                break
            if gap_dn:                        # gapped through stop: fill at open
                outcome, exit_fill = -1, o[j]
                break
            if hit_low and hit_high:          # both touched same bar: stop first
                outcome, exit_fill = -1, l_bar
                break
            if hit_low:
                outcome, exit_fill = -1, l_bar
                break
            if hit_high:
                outcome, exit_fill = 1, u
                break

        gross = exit_fill / e - 1.0
        net = gross - cost_roundtrip
        out["y_barrier"][i] = float(outcome)
        out["y_ret"][i] = net
        out["y_meta"][i] = 1.0 if net > 0 else 0.0
        t_exit_list[i] = pd.Timestamp(idx[last_j])
        out["entry_price"][i] = e
        out["upper"][i] = u
        out["lower"][i] = l_bar
        out["exit_price"][i] = exit_fill

    frame = {**out, "t_exit": pd.to_datetime(t_exit_list)}
    return pd.DataFrame(frame, index=idx)


# ---------------------------------------------------------------------------
# Comparison targets from the plan
# ---------------------------------------------------------------------------

def fixed_horizon_return(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    cost_roundtrip: float = DEFAULT_COST_ROUNDTRIP,
) -> pd.Series:
    """Net close-to-close return over a fixed horizon (comparison label).

    Measures C[t+H] / open(t+1) - 1 minus round-trip costs — no barriers or
    path dependence, isolating how much of ``barrier_labels``' signal comes
    from the barrier geometry itself versus plain forward drift.

    Args:
        ohlcv: Daily bars with Open/Close columns.
        horizon: Trading days between entry and measurement, inclusive scan
            from the entry bar, matching :func:`barrier_labels`.
        cost_roundtrip: Costs subtracted from gross.

    Returns:
        Series aligned with input; NaN during warmup or when the window
        would extend past the data end.
    """
    df = _normalize(ohlcv)
    o = df["Open"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    n = len(df)
    vals = np.full(n, np.nan)
    for i in range(n):
        entry_j, last_j = i + 1, i + horizon
        if entry_j >= n or last_j >= n:
            continue
        vals[i] = c[last_j] / o[entry_j] - 1.0 - cost_roundtrip
    return pd.Series(vals, index=df.index, name="y_fixed")


def vol_scaled_return(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    sigma_window: int = 20,
) -> pd.Series:
    """Gross fixed-horizon return divided by holding-period volatility.

    The plan's third comparison target: normalizing forward returns by
    sigma * sqrt(H) puts horizons and tickers of different volatility on one
    scale before benchmarking barrier labels against them.

    Args:
        ohlcv: Daily bars with Open/Close columns.
        horizon: Same convention as :func:`fixed_horizon_return`.
        sigma_window: Lookback for the trailing daily vol known at t.

    Returns:
        Series aligned with input; NaN where either side is unlabelable.
    """
    df = _normalize(ohlcv)
    c = df["Close"].to_numpy(dtype=float)
    o = df["Open"].to_numpy(dtype=float)
    n = len(df)
    vals = np.full(n, np.nan)
    sig = _daily_sigma(df["Close"], sigma_window).to_numpy(dtype=float)
    sqrt_h = float(np.sqrt(horizon))
    for i in range(n):
        entry_j, last_j = i + 1, i + horizon
        s = sig[i]
        if entry_j >= n or last_j >= n or not (np.isfinite(s) and s > 0):
            continue
        gross_i = c[last_j] / o[entry_j] - 1.0          # GROSS, no costs here
        vals[i] = gross_i / (s * sqrt_h)
    return pd.Series(vals, index=df.index, name="y_vol_scaled")


def build_labels(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    profit_units: float = DEFAULT_PROFIT_UNITS,
    stop_units: float = DEFAULT_STOP_UNITS,
    cost_roundtrip: float = DEFAULT_COST_ROUNDTRIP,
) -> pd.DataFrame:
    """Assemble the full label set per bar: barrier trio plus comparators.

    Args:
        ohlcv: Daily bars indexed by date with Open/High/Low/Close columns.
        horizon: H trading days; shared across all labels so comparisons are
            horizon-aligned.
        profit_units: Profit-barrier width in holding-period vol units.
        stop_units: Stop-barrier width in the same units.
        cost_roundtrip: Round-trip cost fraction for net-return labels.

    Returns:
        DataFrame aligned with input carrying y_barrier, y_ret, y_meta,
        t_exit, audit columns (entry_price/upper/lower/exit_price), and the
        two comparison targets y_fixed / y_vol_scaled. NaN wherever any
        constituent label is unformable at that row.
    """
    barriers = barrier_labels(ohlcv, horizon=horizon, profit_units=profit_units,
                              stop_units=stop_units, cost_roundtrip=cost_roundtrip)
    extras = pd.concat([fixed_horizon_return(ohlcv, horizon, cost_roundtrip),
                        vol_scaled_return(ohlcv, horizon)], axis=1)
    return pd.concat([barriers, extras], axis=1)


# ---------------------------------------------------------------------------
# Row selection glue (first-pass candidate trades from features + OHLCV)
# ---------------------------------------------------------------------------

def select_signal_rows(
    ohlcv: pd.DataFrame,
    z_col: str = "z_20",
    z_threshold: float = -1.5,
    z_lookback: int = 5,
) -> pd.DatetimeIndex:
    """First-pass dip-candidate signal days using price-only plan conditions.

    Implements two of the plan's four entry rules that live purely in price
    data — the other two (drift/quality eligibility filters) belong to the
    rules-baseline layer and join on top later:

      1. stretch: ``z_col`` was below ``z_threshold`` at some bar within the
         last ``z_lookback`` days (a deep pullback happened recently);
      2. trigger: close of t is above the PRIOR day's high (reclaim bar).

    Args:
        ohlcv: Daily bars with Open/High/Low/Close columns.
        z_col: Feature column name holding the z-score (default ``z_20``, as
            produced by feature_frame / feat_stretch_reversal).
        z_threshold: Stretch cutoff; default -1.5 per plan.
        z_lookback: Days during which the stretch condition must have fired.

    Returns:
        DatetimeIndex of signal-day timestamps satisfying all conditions.
        Bars where either condition cannot be evaluated are excluded.
    """
    df = _normalize(ohlcv)
    feats = feat_stretch_reversal(df)
    if z_col not in feats.columns:
        raise KeyError(f"feature frame has no {z_col!r}; got {list(feats.columns)[:8]}...")

    # Compare -> float cast (NaN-safe), then rolling max: any True in window.
    was_stretched = (feats[z_col] < z_threshold).astype(float)
    rolled = was_stretched.rolling(z_lookback, min_periods=z_lookback).max()
    stretched = rolled.fillna(0.0) > 0
    trigger = pd.Series(
        np.nan_to_num(df["Close"].to_numpy() > df["High"].shift(1).to_numpy(), nan=False),
        index=df.index,
    )
    return df.index[stretched & trigger]


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary-cased column names to canonical OHLCV and sort ascending."""
    lower = {str(c).lower(): c for c in df.columns}
    renames = {}
    for want in ("open", "high", "low", "close"):
        if want not in lower:
            raise KeyError(f"missing required column {want!r}; got {list(df.columns)}")
        renames[lower[want]] = want.capitalize()
    canonical_cols = [renames[lower[w]] for w in ("open", "high", "low", "close")]
    out = df.rename(columns=renames)[canonical_cols].copy()
    out.index = pd.DatetimeIndex(out.index)
    return out.sort_index()