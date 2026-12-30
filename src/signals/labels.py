"""Trade-outcome labels for meta-labeling dip entries and unified setups.

The research plan (.agents/notes/Drift_ml_notes.md, "Labels and prediction
target") proposes trades with fixed rules and lets a model ACCEPT or SKIP each
proposal. These functions build ``y``, generalized per
.agents/plans/unified_setup_labels_plan.md to direction-aware labeling so one
geometry serves momentum/reversion × long/short candidates:

    Row       one candidate trade: ticker observed at signal-day close t
    Entry     E = open of day t+1 (decisions after the close, next-day fills)
    Volatility sigma = trailing realized vol known AT t (default vol_20)
    Barriers  LONG d=+1 : target = E*(1 + p*u*sigma*sqrt(H)), stop below it
              SHORT d=-1: MIRRORED around E — profit target BELOW entry,
                          stop ABOVE it; identical vol-unit widths either way
    Horizon   H trading days scanned starting WITH the entry bar
    Fills     gaps through a barrier fill at the OPEN; same-bar touches of
              both barriers assume the STOP came first (conservative);
              timeout exits at the close of bar t+H

Outputs are measured in TRADE space (relative to the bet's direction), never
raw price direction — a short filling its lower target scores y_barrier=+1
because THE BET paid off:

    y_barrier  +1 / -1 / 0  (profit target hit first / stop hit first / neither)
    y_ret      d*(exit_fill/E - 1) - round-trip cost   (net return OF THE TRADE)
    y_meta     1 if y_ret > 0 else 0                   (take-or-skip)
    t_exit     calendar date the ACTUAL trade closed — barrier-fill bar or
               timeout bar. FIX vs. the original version, which always wrote
               idx[t+H]; overlap suppression and purging size spans from this.

Contract mirrors feature_frame: output length equals input length with NaN
where labels cannot be formed yet — warmup rows without enough history for
sigma, rows whose outcome window would extend past the data end, and undirected
rows when ``directions`` was supplied but lacks a value there. Labels are pure
look-AHEAD quantities by construction; the causality that matters here is on
the FEATURE side (X uses only info at close of t).

Comparison targets from the same plan mirror by direction too so short-row
comparisons stay honest:

    fixed_horizon_return   C[t+H]/E - 1 - cost          [net, signed by d]
    vol_scaled_return      fixed-horizon GROSS return / (sigma * sqrt(H))
                          [signed by d, no costs]

Direction-aware usage (unified setups)::

    sel = select_setup_rows(df)                        # src.signals.setups
    dirs = direction_map(sel, df.index)                # +1/-1/0 per bar
    y  = build_labels(df, directions=dirs)             # shorts mirrored

Default None keeps legacy long-only behavior byte-for-byte, preserving every
historical dataset. Row selection lives in src/signals/setups.py as declarable
specs covering all four classes; select_signal_rows() remains below unchanged
as the legacy first-pass dip selector so old pipelines reproduce exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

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
# Direction plumbing internals
# ---------------------------------------------------------------------------

def _direction_array(
    directions: Optional[pd.Series],
    index: pd.DatetimeIndex,
    name_hint: str = "",
) -> np.ndarray:
    """Validate and expand an optional per-bar direction series to float64.

    Args:
        directions: Optional Series whose values are in {-1, +1}; a value
            outside that set raises instead of silently mislabeling rows.
            Missing timestamps fall back to NaN → unlabelable row. None
            selects the long-only default everywhere.
        index: The label frame's DatetimeIndex; provided series reindex onto
            it so positional mismatches fail loudly rather than shifting
            labels by one bar.
        name_hint: Prefix for error messages.

    Returns:
        Float64 array aligned to ``index`` — ±1 where given (all +1 when
        omitted); NaN wherever a timestamp was absent from ``directions`` or
        explicitly carried 0/NaN there.

    Raises:
        ValueError: A supplied direction is outside {-1, +1}.
        KeyError: Supplied timestamps do not exist in ``index``.
    """
    if directions is None:
        return np.full(len(index), 1.0)

    # Preserve the caller's DatetimeIndex when one was given: np.asarray() would
    # drop it and the reindex below would then align on missing labels -> all NaN.
    if isinstance(directions, pd.Series):
        raw = directions
    else:
        arr = np.asarray(directions, dtype=float)
        if len(arr) != len(index):
            raise ValueError(f"{name_hint}: directions has {len(arr)} values but frame has {len(index)} bars")
        raw = pd.Series(arr, index=index)

    unknown_ts = set(pd.DatetimeIndex(raw.index)) - set(pd.DatetimeIndex(index))
    if unknown_ts:
        sample = sorted(map(str, list(unknown_ts)[:3]))
        raise KeyError(f"{name_hint}: directions carry timestamps absent from bars: {sample}")

    coerced = pd.to_numeric(pd.Series(raw).reindex(index), errors="coerce").to_numpy(dtype=float)
    hard_vals = pd.to_numeric(raw.dropna(), errors="raise").tolist()   # strict parse of GIVEN values
    non_pm1 = sorted(set(hard_vals) - {1.0, -1.0})
    if non_pm1:
        raise ValueError(f"{name_hint}: directions must be +1/-1 (or NaN); got like {non_pm1[:3]}")

    out_arr = np.where(coerced == 0.0, np.nan, coerced)  # 0 treated as undirected → unlabelable
    return out_arr.astype(float)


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
    directions: Optional[pd.Series] = None,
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
        directions: Optional per-bar +1/-1 Series (from
            :func:`src.signals.setups.direction_map`) defining each row's trade
            direction. Shorts MIRROR the geometry around entry E — target below,
            stop above, identical widths. None keeps legacy long-only behavior.

    Returns:
        DataFrame aligned with ``ohlcv`` (same length and index) with columns:

        * ``y_barrier`` — +1 profit target hit first, -1 stop hit first, 0
          neither within horizon; measured in TRADE space regardless of price
          direction (short hitting its lower target = +1); NaN where unlabelable.
        * ``y_ret`` — d*(exit_fill/E − 1) − round-trip cost: net return OF THE
          BET; NaN where unlabelable.
        * ``y_meta`` — 1 if y_ret > 0 else 0; NaN where unlabelable.
        * ``t_exit`` — Timestamp the ACTUAL trade closed on: the barrier-fill
          bar or timeout bar (fixed vs. original always-t+H version); NaT where
          unlabelable.
        * ``entry_price``, ``upper``, ``lower``, ``exit_price`` — audit trail:
          'upper' is ALWAYS the higher level and 'lower' the lower level for
          that row (for shorts their bet-roles invert relative to a long).
    """
    df = _normalize(ohlcv)
    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    idx = pd.DatetimeIndex(df.index)
    n = len(df)
    dir_arr = _direction_array(directions, idx, name_hint="barrier_labels")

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
        d = dir_arr[i]                        # trade direction; NaN rows unlabelable
        if entry_j >= n or last_j >= n or not np.isfinite(s) or not np.isfinite(d):
            continue                          # window incomplete / warmup / undirected
        d_int = int(round(float(d)))

        e = o[entry_j]
        up_width = profit_units * s * sqrt_h      # distance to TARGET in trade space
        dn_width = stop_units * s * sqrt_h        # distance to STOP    in trade space
        # Short rows mirror around E automatically: with d_int=-1 the target term
        # subtracts (lands BELOW entry) and the stop adds (ABOVE entry).
        target_lvl = e * (1.0 + d_int * up_width)
        stop_lvl = e * (1.0 - d_int * dn_width)
        upper, lower = max(target_lvl, stop_lvl), min(target_lvl, stop_lvl)

        outcome = 0                           # timeout: exit at close of final bar
        exit_fill = c[last_j]
        exit_j = last_j                       # audit trail of the ACTUAL exit bar

        for j in range(entry_j, last_j + 1):
            gap_up = o[j] >= upper            # opened through/at the HIGH level
            gap_dn = o[j] <= lower            # opened through/at the LOW  level
            hit_low = l[j] <= lower           # intrabar touched LOWER line
            hit_high = h[j] >= upper          # intrabar touched UPPER line

            if gap_up and not gap_dn and not hit_low:
                # Opened beyond the UPPER level without also crossing/holding the
                # lower one: clean gap fill AT the open (better than a touch).
                # For a long this is its target side (+1); a short can never gap
                # 'into profit upward', so an up-gap through BOTH would be caught
                # below as stop-first.
                win_line_is_upper = d_int >= 0        # longs: upper=target; shorts: upper=stop(-1)
                outcome = 1 if win_line_is_upper else -1
                exit_fill, exit_j = o[j], j
                break
            if gap_dn and not gap_up and not hit_high:
                # Mirror: opened beyond LOWER. Shorts' target lives there (+1);
                # a long's stop does → LOSS at the worse open (-1).
                win_line_is_lower = d_int < 0         # shorts: lower=target
                outcome = 1 if win_line_is_lower else -1
                exit_fill, exit_j = o[j], j
                break
            if hit_low and hit_high:          # both touched same bar: STOP first (conservative)
                stop_line = lower if d_int > 0 else upper   # long-stop-below / short-stop-above
                outcome, exit_fill, exit_j = -1, stop_line, j
                break
            if hit_low:                       # touched LOWER line only
                # Longs bet UP: their stop lives at the lower line → LOSS (-1).
                # Shorts bet DOWN: their TARGET sits at the lower line → WIN (+1).
                outcome = +1 if d_int < 0 else -1
                exit_fill, exit_j = lower, j
                break
            if hit_high:                      # touched UPPER line only — mirror of hit_low
                # Longs: upper is their profit TARGET → WIN (+1).
                # Shorts: upper holds their STOP → LOSS (-1).
                outcome = -1 if d_int < 0 else +1
                exit_fill, exit_j = upper, j
                break

        # Net return OF THE BET: shorts multiply raw price P&L by d=-1.
        gross = d_int * (exit_fill / e - 1.0)
        net = gross - cost_roundtrip
        out["y_barrier"][i] = float(outcome)
        out["y_ret"][i] = net
        out["y_meta"][i] = 1.0 if net > 0 else 0.0
        # Actual trade-close bar (barrier fill or timeout), NOT always idx[t+H]:
        # downstream overlap suppression/purging sizes the busy span from this.
        t_exit_list[i] = pd.Timestamp(idx[exit_j])
        out["entry_price"][i] = e
        out["upper"][i] = upper               # name-true audit cols regardless of direction
        out["lower"][i] = lower
        out["exit_price"][i] = exit_fill

    frame = {**out, "t_exit": pd.to_datetime(t_exit_list)}
    return pd.DataFrame(frame, index=df.index)


# ---------------------------------------------------------------------------
# Comparison targets from the plan (direction-mirrored)
# ---------------------------------------------------------------------------

def fixed_horizon_return(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    cost_roundtrip: float = DEFAULT_COST_ROUNDTRIP,
    directions: Optional[pd.Series] = None,
) -> pd.Series:
    """Net close-to-close return over a fixed horizon (comparison label).

    Measures d*(C[t+H]/open(t+1) − 1) minus round-trip costs — no barriers or
    path dependence, isolating how much of ``barrier_labels``' signal comes
    from the barrier geometry itself versus plain forward drift. Shorts get
    their P&L signed by d=-1 exactly as in y_ret so cross-track comparisons stay
    honest when comparing against vol-scaled returns.

    Args:
        ohlcv: Daily bars with Open/Close columns.
        horizon: Trading days between entry and measurement, inclusive scan
            from the entry bar, matching :func:`barrier_labels`.
        cost_roundtrip: Costs subtracted from gross.
        directions: Optional per-bar ±1 direction series; same semantics as in
            :func:`barrier_labels` (None ⇒ all-long legacy behavior).

    Returns:
        Series aligned with input; NaN during warmup or when the window would
        extend past the data end.
    """
    df = _normalize(ohlcv)
    o = df["Open"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    idx = pd.DatetimeIndex(df.index)
    n = len(df)
    vals = np.full(n, np.nan)
    dir_arr = _direction_array(directions, idx, name_hint="fixed_horizon_return")
    for i in range(n):
        entry_j, last_j = i + 1, i + horizon
        if entry_j >= n or last_j >= n or not np.isfinite(dir_arr[i]):
            continue
        d_int = int(round(float(dir_arr[i])))
        raw_ret = c[last_j] / o[entry_j] - 1.0
        vals[i] = d_int * raw_ret - cost_roundtrip
    return pd.Series(vals, index=df.index, name="y_fixed")


def vol_scaled_return(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    sigma_window: int = 20,
    directions: Optional[pd.Series] = None,
) -> pd.Series:
    """Gross fixed-horizon return divided by holding-period volatility.

    The plan's third comparison target: normalizing forward returns by
    sigma * sqrt(H) puts horizons and tickers of different volatility on one
    scale before benchmarking barrier labels against them. Sign follows the bet
    direction exactly as y_ret does (gross, no costs).

    Args:
        ohlcv: Daily bars with Open/Close columns.
        horizon: Same convention as :func:`fixed_horizon_return`.
        sigma_window: Lookback for the trailing daily vol known at t.
        directions: Optional per-bar ±1 direction series; None ⇒ all-long.

    Returns:
        Series aligned with input; NaN where either side is unlabelable.
    """
    df = _normalize(ohlcv)
    c = df["Close"].to_numpy(dtype=float)
    o = df["Open"].to_numpy(dtype=float)
    idx = pd.DatetimeIndex(df.index)
    n = len(df)
    vals = np.full(n, np.nan)
    sig = _daily_sigma(df["Close"], sigma_window).reindex(idx).to_numpy(dtype=float)
    dir_arr = _direction_array(directions, idx, name_hint="vol_scaled_return")
    sqrt_h = float(np.sqrt(horizon))
    for i in range(n):
        entry_j, last_j = i + 1, i + horizon
        s = sig[i]
        d = dir_arr[i]
        if entry_j >= n or last_j >= n or not (np.isfinite(s) and s > 0) or not np.isfinite(d):
            continue
        gross_i = d * (c[last_j] / o[entry_j] - 1.0)          # GROSS, signed by bet direction
        vals[i] = gross_i / (s * sqrt_h)
    return pd.Series(vals, index=df.index, name="y_vol_scaled")


def build_labels(
    ohlcv: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    profit_units: float = DEFAULT_PROFIT_UNITS,
    stop_units: float = DEFAULT_STOP_UNITS,
    cost_roundtrip: float = DEFAULT_COST_ROUNDTRIP,
    directions: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Assemble the full label set per bar: barrier trio plus comparators.

    Args:
        ohlcv: Daily bars indexed by date with Open/High/Low/Close columns.
        horizon: H trading days; shared across all labels so comparisons are
            horizon-aligned.
        profit_units: Profit-barrier width in holding-period vol units.
        stop_units: Stop-barrier width in the same units.
        cost_roundtrip: Round-trip cost fraction for net-return labels.
        directions: Optional per-bar ±1 series mirroring short geometry everywhere;
            None keeps legacy long-only behavior byte-for-byte.

    Returns:
        DataFrame aligned with input carrying y_barrier, y_ret, y_meta,
        t_exit (actual exit-bar dates), audit columns
        (entry_price/upper/lower/exit_price), and the two comparison targets
        y_fixed / y_vol_scaled — all signed consistently by direction. NaN
        wherever any constituent label is unformable at that row.
    """
    barriers = barrier_labels(ohlcv, horizon=horizon, profit_units=profit_units,
                              stop_units=stop_units, cost_roundtrip=cost_roundtrip,
                              directions=directions)
    extras = pd.concat([
        fixed_horizon_return(ohlcv, horizon, cost_roundtrip, directions=directions),
        vol_scaled_return(ohlcv, horizon, directions=directions),
    ], axis=1)
    return pd.concat([barriers, extras], axis=1)


# ---------------------------------------------------------------------------
# Row selection glue (legacy first-pass dip selector — UNCHANGED semantics)
# ---------------------------------------------------------------------------

def select_signal_rows(
    ohlcv: pd.DataFrame,
    z_col: str = "z_20",
    z_threshold: float = -1.5,
    z_lookback: int = 5,
) -> pd.DatetimeIndex:
    """First-pass dip-candidate signal days using price-only plan conditions.

    NOTE: superseded in spirit by src.signals.setups.select_setup_rows (which
    covers all four unified classes); this function is retained byte-identical
    so historical dip datasets remain exactly reproducible. It implements two
    of the Drift-ML plan's four entry rules that live purely in price data:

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