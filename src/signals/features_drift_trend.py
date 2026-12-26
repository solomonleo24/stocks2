"""Drift and trend features — checklist group 1.

Window returns, momentum skipping the last month, moving-average distance /
slope / cross, log-price regression quality (R^2 and volatility-normalized
slope), ADX(14), ATR-normalized MACD, 52-week high/low distance and the share
of positive months over the trailing year.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: ``high_dist_252`` <= 0 and ``low_dist_252`` >= 0 by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.utils import safe_div, true_range, wilder_smooth

__all__ = ["feat_drift_trend", "ols_log_price"]


def ols_log_price(log_c: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling OLS of log price on the bar index via strided windows.

    Args:
        log_c: Log-close array (may contain NaNs).
        window: Fit length in bars; windows containing any NaN yield NaN.

    Returns:
        Tuple ``(r2, slope)`` arrays aligned with ``log_c`` (NaN during
        warmup or when the fit is degenerate, e.g. flat prices). Slope is
        per-bar and unnormalized.
    """
    n = len(log_c)
    r2 = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    if n < window:
        return r2, slope

    wins = np.lib.stride_tricks.sliding_window_view(np.asarray(log_c, dtype=float), window)
    x = np.arange(window, dtype=float)
    sx = x.sum()
    denom_x = window * (x * x).sum() - sx * sx  # constant across windows

    # Window t covers bars [t, t + window); its result lands at index t + window - 1.
    tail_r2 = r2[window - 1:]
    tail_slope = slope[window - 1:]

    sy = wins.sum(axis=1)
    sxy = wins @ x
    good = np.isfinite(wins).all(axis=1) & np.isfinite(sy)
    var_y = window * (wins * wins).sum(axis=1) - sy**2

    with np.errstate(divide="ignore", invalid="ignore"):
        b = (window * sxy - sx * sy) / denom_x
        ss_total = var_y  # window * sum((y - ybar)^2)
        fit_ok = (ss_total > 0) & (var_y >= 0)
        tail_r2[:] = np.where(
            good & fit_ok,
            np.clip(b**2 * denom_x / np.maximum(ss_total, 1e-300), 0.0, 1.0),
            np.nan,
        )
        tail_slope[:] = np.where(good & (var_y >= 0), b, np.nan)
    return r2, slope


def feat_drift_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all drift/trend features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    feats: dict[str, pd.Series] = {}

    # --- window returns and momentum skipping the last month -------------
    for w in (21, 63, 126, 252):
        feats[f"ret_{w}"] = c / c.shift(w) - 1.0
    # Price n months ago vs a year ago: strips out the most recent month.
    feats["mom_12_1"] = c.shift(21) / c.shift(252) - 1.0
    feats["mom_6_1"] = c.shift(21) / c.shift(126) - 1.0

    # --- moving averages: distance, slope, cross -------------------------
    sma50 = c.rolling(50).mean()
    sma100 = c.rolling(100).mean()
    sma200 = c.rolling(200).mean()
    feats["sma_dist_50"] = safe_div(c - sma50, sma50)
    feats["sma_dist_100"] = safe_div(c - sma100, sma100)
    feats["sma_dist_200"] = safe_div(c - sma200, sma200)
    feats["sma_slope_50"] = sma50 / sma50.shift(20) - 1.0
    feats["sma_slope_200"] = safe_div(sma200, sma200.shift(20)) - 1.0
    feats["ma_cross_50_200"] = safe_div(sma50 - sma200, sma200)

    # --- trend quality: R^2 and vol-normalized slope of log price --------
    sigma63 = c.pct_change().rolling(63).std(ddof=1)
    for w in (126, 252):
        r2, slope = ols_log_price(np.log(c.to_numpy(dtype=float)), w)
        feats[f"trend_r2_{w}"] = pd.Series(r2, index=df.index)
        feats[f"trend_slope_{w}"] = pd.Series(slope, index=df.index) / sigma63

    # --- ADX(14), true Wilder smoothing; +DI/-DI omitted, ADX gates drift -
    tr = true_range(h, l, c)
    atr14 = wilder_smooth(tr, 14)
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    p_di = 100 * wilder_smooth(plus_dm.fillna(0.0), 14) / atr14
    m_di = 100 * wilder_smooth(minus_dm.fillna(0.0), 14) / atr14
    dx_sum = p_di + m_di
    dx = 100 * (p_di - m_di).abs() / dx_sum.replace(0, np.nan)
    feats["adx_14"] = wilder_smooth(dx, 14)

    # --- MACD line and histogram normalized by ATR -----------------------
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False, min_periods=9).mean().where(macd_line.notna())
    feats["macd_norm"] = safe_div(macd_line, atr14)
    feats["macd_hist"] = safe_div(macd_line - signal, atr14)

    # --- 52-week extremes -------------------------------------------------
    hi52 = h.rolling(252).max()
    lo52 = l.rolling(252).min()
    feats["high_dist_252"] = safe_div(c - hi52, hi52)   # <= 0
    feats["low_dist_252"] = safe_div(c - lo52, lo52)    # >= 0

    # --- up-month fraction: positive months over trailing 12 -------------
    # Each monthly fraction becomes available the FIRST DAY OF THE FOLLOWING
    # MONTH and is carried forward from there. Anchoring to a fixed local rule
    # (never "the last bin is forming") keeps the mapping independent of bars
    # after t — truncating history cannot alter earlier rows — and an in-
    # progress final month never surfaces because its stamp lies beyond the
    # data end. Slightly more conservative than same-day availability.
    month_end_close = c.resample("ME").last()
    pos_month = (month_end_close.pct_change() > 0).astype(float)
    frac_m = pos_month.rolling(13, min_periods=13).sum() / 12.0
    effective = frac_m.index + pd.Timedelta(days=1)          # usable from next day onward
    avail = pd.Series(frac_m.to_numpy(), index=effective)
    feats["up_month_frac"] = avail.reindex(df.index, method="ffill")

    return pd.DataFrame(feats, index=df.index)