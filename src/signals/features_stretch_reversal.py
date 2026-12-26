"""Stretch and reversal features — checklist group 2.

Oversold/overbought stretch measures (price z-scores, short-horizon returns,
Wilder RSI at several horizons, stochastic %K / Williams %R, Bollinger %B and
width, CCI, Keltner distance), plus reversal-context features (drawdowns from
recent highs, down-close streaks, overnight vs intraday decomposition, gaps
and close location in the day's range).

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: ``rsi_*`` / ``stoch_k_14`` run 0..100; ``williams_r_14`` runs
-100..0 (TA-Lib convention); ``drawdown_*`` <= 0; ``close_loc`` equals the
IBS already defined in ``src/technical/calculations.py``.

Deferred (needs inputs this module does not receive): ``anchored_vwap_dist``
(earnings dates as anchors) and ``keltner_dist`` upper/lower band positions
(distance-only is provided).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.utils import safe_div, true_range, wilder_smooth

__all__ = ["feat_stretch_reversal", "rsi_series"]


def rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI series over all bars (vectorized ewm recursion).

    Bars with no losses in the smoothed window report 100.0; bars without
    enough history are NaN. Equivalent to applying ``wilder_rsi`` bar by
    bar once warmup has passed.

    Args:
        close: Close prices, oldest first.
        period: RSI lookback (e.g. 2 for Connors-style RSI(2)).

    Returns:
        RSI series in [0, 100], aligned with ``close``, NaN during warmup.
    """
    delta = close.diff()
    gain = wilder_smooth(delta.clip(lower=0.0), period)
    loss = wilder_smooth(-delta.clip(upper=0.0), period)
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    rsi = rsi.where(~(loss == 0), 100.0)   # no losses -> extreme overbought
    rsi[loss.isna()] = np.nan              # insufficient history yet
    return rsi


def feat_stretch_reversal(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all stretch/reversal features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()

    # --- z-scores vs trailing means ---------------------------------------
    for w in (5, 10, 20, 50):
        ma = c.rolling(w).mean()
        sd = c.rolling(w).std(ddof=1)
        feats[f"z_{w}"] = safe_div(c - ma, sd)

    # --- short-term returns -------------------------------------------------
    for w in (1, 3, 5, 10):
        feats[f"ret_{w}"] = c / c.shift(w) - 1.0

    # --- Wilder RSI horizons --------------------------------------------------
    for period in (2, 5, 14):
        feats[f"rsi_{period}"] = rsi_series(c, period)

    # --- position in the recent range ------------------------------------------
    hh14 = h.rolling(14).max()
    ll14 = l.rolling(14).min()
    rng14 = (hh14 - ll14)
    feats["stoch_k_14"] = 100 * safe_div(c - ll14, rng14)
    feats["williams_r_14"] = -100 * safe_div(hh14 - c, rng14)

    # --- Bollinger %B and width ---------------------------------------------------
    bb_mid = c.rolling(20).mean()
    bb_sd = c.rolling(20).std(ddof=1)
    upper = bb_mid + 2 * bb_sd
    lower = bb_mid - 2 * bb_sd
    band_w = upper - lower
    feats["bb_pctb_20"] = safe_div(c - lower, band_w)
    feats["bb_width_20"] = safe_div(band_w, bb_mid)

    # --- CCI(20): typical price distance from mean in mean-deviation units -----
    tp = (h + l + c) / 3
    tp_ma = tp.rolling(20).mean()
    md = (tp - tp_ma).abs().rolling(20).mean()
    feats["cci_20"] = safe_div(tp - tp_ma, 0.015 * md.replace(0, np.nan))

    # --- Keltner distance in ATR units ----------------------------------------------
    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    atr14 = wilder_smooth(true_range(h, l, c), 14)
    feats["keltner_dist"] = safe_div(c - ema20, atr14)

    # --- drawdowns from recent closing highs -----------------------------------------
    for w in (20, 63):
        peak = c.rolling(w).max()
        feats[f"drawdown_{w}"] = safe_div(c - peak, peak)   # <= 0

    # --- consecutive down closes ----------------------------------------------------------
    neg = rets < 0
    block_id = (~neg.fillna(True)).cumsum()
    streak = neg.groupby(block_id).cumcount().add(1).where(neg, 0.0)
    feats["down_streak"] = pd.Series(np.where(rets.isna(), np.nan, streak.to_numpy(dtype=float)), index=df.index)

    # --- overnight vs intraday decomposition -----------------------------------------------
    feats["gap_1"] = o / c.shift(1) - 1.0
    log_overnight = np.log(o / c.shift(1))
    log_intraday = np.log(c / o.replace(0, np.nan))
    feats["overnight_ret_5"] = log_overnight.rolling(5, min_periods=5).sum()
    feats["intraday_ret_5"] = log_intraday.rolling(5, min_periods=5).sum()

    # --- close location in the day's range (== IBS) --------------------------------------------
    feats["close_loc"] = safe_div(c - l, h - l)

    return pd.DataFrame(feats, index=df.index)