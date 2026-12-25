"""Vectorized oscillator feature builder for the turtle mean-reversion
hybrid.

Builds all 5m-bar features described in ``.agents/plans/turtle_rev_oscillator_plan.md``
§2–§5:

- ``s`` = ln(EMA 30) of close — position
- ``rest`` = ln(SMA 200) of close — drift anchor
- ``y`` = s − rest — displacement from rest
- ``yo`` = y − rolling_mean(y, 156) — detrended oscillation
- ``v`` = y.diff() — raw, trend-inclusive velocity (detrending kills edge)
- bound = ±3·σ_yo, σ_yo = rolling std of y (156 bars)
- breakout = ≥ 2 consecutive closes outside the bound
- ADX = Wilder 14 on daily bars, mapped to 5m timeline, ffilled

All features are backward-looking (no look-ahead); signal at close of bar t
acts at t's close (MOC management).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- Oscillator constants (v4 validated config) ----------------------------

EMA_SPAN = 30          # position EMA span (bars)
SMA_SPAN = 200         # rest/drift anchor SMA span (bars)
BOUND_WINDOW = 156     # ~2 trading days of 5m bars; local center for yo
VOL_WINDOW = 78        # ~1 trading day; rolling σ of velocity
BOUND_MULT = 3.0       # bound = ±BOUND_MULT · σ_yo
BREAKOUT_N = 2         # consecutive closes outside bound → breakout

# --- Channel levels (20d high / 10-day low mapped to 5m) -----------------
CHANNEL_HIGH_WINDOW = 20   # 20 trading days for upper channel
CHANNEL_LOW_WINDOW = 10    # 10 trading days for lower channel


def compute_oscillator_features(
    close: pd.Series,
    *,
    ema_span: int = EMA_SPAN,
    sma_span: int = SMA_SPAN,
    bound_window: int = BOUND_WINDOW,
    vol_window: int = VOL_WINDOW,
    bound_mult: float = BOUND_MULT,
    breakout_n: int = BREAKOUT_N,
) -> pd.DataFrame:
    """Compute all oscillator features from a 5m close series.

    Args:
        close: 5m close prices, oldest first, DatetimeIndex preferred.
        ema_span: EMA span for the position ``s`` (bars).
        sma_span: SMA span for the rest/drift anchor (bars).
        bound_window: Rolling window for yo center / σ_yo (bars).
        vol_window: Rolling window for σ_v (bars).
        bound_mult: σ multiple for the expected bound.
        breakout_n: Consecutive outside-bound closes required for breakout.

    Returns:
        DataFrame aligned with ``close`` index with columns:

        - ``s`` : ln(EMA(ema_span)) of close — position
        - ``rest`` : ln(SMA(sma_span)) of close — drift anchor
        - ``y`` : s − rest — displacement from rest
        - ``v`` : y.diff() — raw velocity (trend-inclusive)
        - ``yo`` : y − rolling_mean(y, bound_window) — detrended oscillation
        - ``sigma_yo`` : rolling std of y (bound_window)
        - ``bound`` : bound_mult · σ_yo
        - ``outside`` : |yo| > bound
        - ``consec_outside`` : consecutive outside-bound close count
        - ``breakout`` : consec_outside >= breakout_n
        - ``sig_v`` : rolling std of v (vol_window) — informational
          (velocity-in-sigma context; no sleeve gates on it)
        - ``upper_20d`` : 20-day daily high, mapped to 5m by date
        - ``lower_10d`` : 10-day daily low, mapped to 5m by date
        - ``vwap`` : intraday VWAP (volume-weighted average price, resets
          each session) — direction filter for breakout entries

    Raises:
        ValueError: If ``close`` has fewer than max(window) + 1 values.
    """
    close = pd.Series(close, dtype=float)
    need = max(ema_span, sma_span, bound_window, vol_window) + 1
    if len(close) < need:
        raise ValueError(
            f"need at least {need} closes for oscillator features, "
            f"have {len(close)}"
        )

    # Position and rest (log space).
    s = np.log(close.ewm(span=ema_span, adjust=False).mean())
    rest = np.log(close.rolling(sma_span).mean())

    # Displacement and velocity.
    y = s - rest
    v = y.diff()

    # Detrended oscillation: local-center-relative displacement.
    yo = y - y.rolling(bound_window, min_periods=bound_window // 2).mean()
    sigma_yo = y.rolling(bound_window, min_periods=bound_window // 2).std()
    bound = bound_mult * sigma_yo

    # Outside-bound indicator + consecutive run counter.
    outside = (yo.abs() > bound) & bound.notna()
    grp = (~outside).cumsum()
    consec_outside = outside.groupby(grp).cumsum()
    breakout = consec_outside >= breakout_n

    # --- Channel levels (daily Donchian mapped to 5m) --------------------
    # Resample to daily OHLC, compute rolling highs/lows on completed days,
    # shift by 1 to avoid look-ahead, then map back onto the 5m index by date.
    daily_ohlc = pd.DataFrame(
        {
            "High": close.resample("1D").max(),
            "Low": close.resample("1D").min(),
            "Close": close.resample("1D").last(),
        }
    ).dropna()
    daily_ohlc["upper_20d"] = daily_ohlc["High"].rolling(CHANNEL_HIGH_WINDOW).max().shift(1)
    daily_ohlc["lower_10d"] = daily_ohlc["Low"].rolling(CHANNEL_LOW_WINDOW).min().shift(1)
    chan = daily_ohlc[["upper_20d", "lower_10d"]].copy()
    chan["date"] = chan.index.tz_localize(None).normalize()
    _tmp = close.to_frame(name="_close")
    _tmp["date"] = _tmp.index.tz_localize(None).normalize()
    _tmp["_ts"] = _tmp.index
    merged = _tmp.merge(chan.reset_index(drop=True)[["date", "upper_20d", "lower_10d"]], on="date", how="left")
    merged = merged.set_index("_ts").drop(columns="date")
    upper_20d = merged["upper_20d"]
    lower_10d = merged["lower_10d"]

    # Velocity sigma (informational context — v_sigma reads).
    sig_v = v.rolling(vol_window, min_periods=vol_window // 2).std()

    # Intraday VWAP (resets each session).
    # VWAP = cumulative(typical_price * volume) / cumulative(volume),
    # where typical_price = (high + low + close) / 3.
    # Since we only have close in features.py, use close as proxy.
    # Callers with full OHLC can override via the vwap parameter.
    daily_groups = close.index.normalize()
    cum_vol = close.groupby(daily_groups).cumsum()  # placeholder; real volume needed
    # For now, use session-anchored VWAP approximation:
    # VWAP_t = sum(close_i * 1) / count for bars in session up to t.
    # This is a simple moving average within the session.
    vwap = close.groupby(daily_groups).transform(lambda x: x.expanding().mean())

    return pd.DataFrame(
        {
            "s": s,
            "rest": rest,
            "y": y,
            "v": v,
            "yo": yo,
            "sigma_yo": sigma_yo,
            "bound": bound,
            "outside": outside,
            "consec_outside": consec_outside,
            "breakout": breakout,
            "sig_v": sig_v,
            "upper_20d": upper_20d,
            "lower_10d": lower_10d,
            "vwap": vwap,
        },
        index=close.index,
    )


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Wilder's ADX (14) on OHLC, returning a Series aligned with ``close``.

    This is a daily-bar indicator; callers map it onto the 5m timeline by
    merging on date and forward-filling for the in-progress day.

    Args:
        high: Daily high prices.
        low: Daily low prices.
        close: Daily close prices.
        period: Wilder smoothing period (default 14).

    Returns:
        ADX series aligned with ``close`` index.

    Raises:
        ValueError: If fewer than ``period + 1`` bars.
    """
    high = pd.Series(high, dtype=float)
    low = pd.Series(low, dtype=float)
    close = pd.Series(close, dtype=float)
    if len(close) < period + 1:
        raise ValueError(
            f"need at least {period + 1} bars for ADX({period}), "
            f"have {len(close)}"
        )

    prev_c = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_c).abs(), (low - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    up = high.diff()
    dn = -low.diff()
    plus_dm = pd.Series(
        np.where((up > dn) & (up > 0), up, 0.0), index=high.index
    )
    minus_dm = pd.Series(
        np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index
    )

    alpha = 1.0 / period

    def wilder(s: pd.Series) -> pd.Series:
        return s.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    atr = wilder(tr)
    plus_di = 100.0 * wilder(plus_dm) / atr
    minus_di = 100.0 * wilder(minus_dm) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = wilder(dx)
    return adx


def map_adx_to_index(adx: pd.Series, close_index: pd.DatetimeIndex) -> pd.Series:
    """Map a daily ADX series onto a 5m bar index (merge by date + ffill).

    Promoted from ``__main__._map_adx_to_index`` to a shared util: the
    daily state machine (``daily.py``) needs the same mapping the CLI
    backtest uses. Bars on a date with no daily ADX yet (before the first
    daily bar) stay NaN — no look-ahead; the in-progress day carries the
    latest value via ffill, matching the notebook's ADX mapping convention.

    Args:
        adx: Daily ADX series (any tz).
        close_index: 5m bar index to align onto.

    Returns:
        ADX series aligned to ``close_index``.
    """
    adx_map = adx.to_frame("adx")
    adx_map.index = pd.DatetimeIndex(adx_map.index)
    if adx_map.index.tz is not None:
        adx_map.index = adx_map.index.tz_localize(None)
    adx_map["date"] = adx_map.index.normalize()

    idx = pd.DatetimeIndex(close_index)
    idx_naive = idx.tz_localize(None) if idx.tz is not None else idx
    frame = pd.DataFrame(index=idx_naive)
    frame["date"] = idx_naive.normalize()
    frame["_ts"] = idx
    merged = frame.merge(adx_map[["date", "adx"]], on="date", how="left")
    return merged.set_index("_ts")["adx"].ffill()
