"""Drift and trend features — checklist group 1.

Window returns, momentum skipping the last month, moving-average distance /
slope / cross, log-price regression quality (R^2, volatility-normalized slope,
residual dispersion and current-residual z-score), ADX(14), ATR-normalized
MACD, 52-week high/low distance and the share of positive months over the
trailing year.

Indicator math is delegated to **TA-Lib** wherever an equivalent function
exists: ``ret_*`` via ROC, SMA distances/slopes/cross over SMA series,
``trend_slope_*`` via LINEARREG_SLOPE, ``adx_14`` via ADX(14),
``macd_norm`` / ``macd_hist`` from MACD normalized by ATR(14), and the 52-week
extremes against MAX/MIN of High/Low. TA-Lib's Wilder recursion (RMA) seeds
on the SMA of the first ``n`` bars, so values in the early warmup differ
imperceptibly from the previous hand-rolled ewm versions; past ~5·period they
agree to ~1e-6 relative.

Remaining custom pieces (no TA-Lib counterpart): ``mom_*`` (month-skipping
momentum — plain shifted-close arithmetic), ``trend_r2_*`` (rolling R^2 of
log price — :func:`ols_log_price`) and the trendline residual family
(``trend_resid_std_*``, ``trend_resid_z_*`` from
:func:`_trend_resid_stats`; TA-Lib's LINEARREG_SLOPE gives the same least-
squares slope but exposes neither residuals nor their dispersion), plus
``up_month_frac`` (calendar-month availability logic).

The trend line behind all three trend-quality features is fitted per bar as
``log(close) ~ slope * t + intercept`` over a strided window ending AT that
bar, so ``trend_resid_z`` measures how far the close sits from its own
fitted log-trend in units of the window's residual std.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: ``high_dist_252`` <= 0 and ``low_dist_252`` >= 0 by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from src.signals.utils import safe_div, ta_in, ta_out

__all__ = ["feat_drift_trend", "ols_log_price", "trend_resid_stats"]


def ols_log_price(log_c: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling OLS of log price on the bar index via strided windows.

    Kept for the R^2 half of the trend-quality features: TA-Lib exposes
    LINEARREG_SLOPE but no coefficient-of-determination indicator. The slope
    it returns is the same least-squares slope TA-Lib reports.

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


def trend_resid_stats(log_c: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Residual dispersion and current-residual z-score of the rolling OLS fit.

    Each bar t fits ``log_close ~ slope * t + intercept`` by least squares on
    the ``window`` closes ending at t (strided windows, result lands at index
    t — end-aligned like :func:`ols_log_price`), then reports:

    * residual std — population std (ddof=0) of the window's in-fit residuals;
      captures regime-specific fit quality that R^2 alone hides (a low-R^2
      trend can still hug price when volatility is small);
    * residual z — the CURRENT bar's residual divided by that std, i.e. how
      far today's close sits from its own fitted log-trend in residual units.
      A zero/undefined spread (flat prices, degenerate windows) yields NaN via
      safe division rather than an infinite z.

    Args:
        log_c: Log-close array (may contain leading warmup NaNs; windows
            touching non-finite values yield NaN rows).
        window: Fit length in bars.

    Returns:
        Tuple ``(resid_std, resid_z)`` arrays aligned with ``log_c``, NaN over
        warmup and wherever the fit is degenerate or non-finite.
    """
    n = len(log_c)
    std_arr = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    if n < window or window < 3:
        return std_arr, z_arr

    arr = np.asarray(log_c, dtype=float)
    wins = np.lib.stride_tricks.sliding_window_view(arr, window)   # row k -> bars [k..k+window)
    x = np.arange(window, dtype=float)
    sx = x.sum()
    denom_x = window * (x * x).sum() - sx * sx                      # constant across windows

    sy = wins.sum(axis=1)
    sxy = wins @ x
    good = np.isfinite(wins).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (window * sxy - sx * sy) / denom_x
        intercept = (sy - slope * sx) / window                       # ybar - slope * xbar

    resid = wins - (intercept[:, None] + slope[:, None] * x[None, :])
    resid_std = np.sqrt((resid**2).mean(axis=1))                     # population spread of the fit
    cur_resid = resid[:, -1]                                         # window's last bar == result bar
    z = np.where(resid_std > 0, cur_resid / np.maximum(resid_std, 1e-300), np.nan)

    std_arr[window - 1:] = np.where(good & np.isfinite(resid_std), resid_std, np.nan)
    z_arr[window - 1:] = np.where(good & np.isfinite(z), z, np.nan)
    return std_arr, z_arr


def feat_drift_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all drift/trend features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Input columns must be gap-free
            (no interior NaN); leading warmup NaNs are fine.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    idx = df.index
    c, h, l = df["Close"], df["High"], df["Low"]
    feats: dict[str, pd.Series] = {}

    # --- window returns and momentum skipping the last month -------------
    # TA-Lib ROC reports percent change; /100 restores the simple return.
    for w in (21, 63, 126, 252):
        feats[f"ret_{w}"] = ta_out(talib.ROC(ta_in(c), timeperiod=w), idx) / 100.0
    # Price n months ago vs a year ago: strips out the most recent month.
    # No TA-Lib function spans two shifted bases — plain shift arithmetic.
    feats["mom_12_1"] = c.shift(21) / c.shift(252) - 1.0
    feats["mom_6_1"] = c.shift(21) / c.shift(126) - 1.0

    # --- moving averages: distance, slope, cross -------------------------
    sma50 = ta_out(talib.SMA(ta_in(c), timeperiod=50), idx)
    sma100 = ta_out(talib.SMA(ta_in(c), timeperiod=100), idx)
    sma200 = ta_out(talib.SMA(ta_in(c), timeperiod=200), idx)
    feats["sma_dist_50"] = safe_div(c - sma50, sma50)
    feats["sma_dist_100"] = safe_div(c - sma100, sma100)
    feats["sma_dist_200"] = safe_div(c - sma200, sma200)
    # 20-bar rate of change of each MA (ROCP is percent; /100 -> fraction).
    feats["sma_slope_50"] = ta_out(talib.ROCP(sma50.to_numpy(dtype=float), timeperiod=20), idx) / 100.0
    feats["sma_slope_200"] = ta_out(talib.ROCP(sma200.to_numpy(dtype=float), timeperiod=20), idx) / 100.0
    feats["ma_cross_50_200"] = safe_div(sma50 - sma200, sma200)

    # --- trend quality: R^2 and vol-normalized slope of log price --------
    sigma63 = ta_out(talib.STDDEV(_returns(ta_in(c)), timeperiod=63), idx)
    log_c = np.log(ta_in(c))
    for w in (126, 252):
        r2, _slope = ols_log_price(log_c, w)          # TA-Lib has no R^2 indicator
        slope = talib.LINEARREG_SLOPE(log_c, timeperiod=w)
        resid_std, resid_z = trend_resid_stats(log_c, w)
        feats[f"trend_r2_{w}"] = pd.Series(r2, index=idx)
        feats[f"trend_slope_{w}"] = ta_out(slope, idx) / sigma63
        feats[f"trend_resid_std_{w}"] = pd.Series(resid_std, index=idx)
        feats[f"trend_resid_z_{w}"] = pd.Series(resid_z, index=idx)

    # --- ADX(14): full Wilder DI/ADX pipeline inside TA-Lib ---------------
    feats["adx_14"] = ta_out(talib.ADX(ta_in(h), ta_in(l), ta_in(c), timeperiod=14), idx)

    # --- MACD line and histogram normalized by ATR -----------------------
    macd_line, _macd_signal, _macd_hist = talib.MACD(ta_in(c), fastperiod=12, slowperiod=26, signalperiod=9)
    atr14 = ta_out(talib.ATR(ta_in(h), ta_in(l), ta_in(c), timeperiod=14), idx)
    macd_s = ta_out(macd_line, idx)
    feats["macd_norm"] = safe_div(macd_s, atr14)
    feats["macd_hist"] = safe_div(macd_s - ta_out(_macd_signal, idx), atr14)

    # --- 52-week extremes -------------------------------------------------
    hi52 = ta_out(talib.MAX(ta_in(h), timeperiod=252), idx)
    lo52 = ta_out(talib.MIN(ta_in(l), timeperiod=252), idx)
    feats["high_dist_252"] = safe_div(c - hi52, hi52)   # <= 0
    feats["low_dist_252"] = safe_div(c - lo52, lo52)    # >= 0

    # --- up-month fraction: positive months over trailing 12 -------------
    # Calendar-month resampling has no TA-Lib counterpart; each monthly
    # fraction becomes available the FIRST DAY OF THE FOLLOWING MONTH and is
    # carried forward from there. Anchoring to a fixed local rule (never "the
    # last bin is forming") keeps the mapping independent of bars after t —
    # truncating history cannot alter earlier rows — and an in-progress final
    # month never surfaces because its stamp lies beyond the data end.
    month_end_close = c.resample("ME").last()
    pos_month = (month_end_close.pct_change() > 0).astype(float)
    frac_m = pos_month.rolling(13, min_periods=13).sum() / 12.0
    effective = frac_m.index + pd.Timedelta(days=1)          # usable from next day onward
    avail = pd.Series(frac_m.to_numpy(), index=effective)
    feats["up_month_frac"] = avail.reindex(idx, method="ffill")

    return pd.DataFrame(feats, index=idx)


def _returns(close_arr: np.ndarray) -> np.ndarray:
    """Simple daily returns with a leading NaN (structural warmup bar)."""
    out = np.full(len(close_arr), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = close_arr[1:] / close_arr[:-1] - 1.0
    return out