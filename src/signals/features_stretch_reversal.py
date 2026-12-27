"""Stretch and reversal features — checklist group 2.

Oversold/overbought stretch measures (price z-scores, short-horizon returns,
Wilder RSI at several horizons, stochastic %K / Williams %R, Bollinger %B and
width, CCI, Keltner distance), plus reversal-context features (drawdowns from
recent highs, down-close streaks, overnight vs intraday decomposition, gaps
and close location in the day's range).

Indicator math is delegated to **TA-Lib** wherever an equivalent function
exists: ``ret_*`` via ROC, ``rsi_*`` via Wilder RSI, ``z_*`` over SMA/STDDEV
series, ``stoch_k_14`` via STOCHF, ``williams_r_14`` via WILLR,
``bb_pctb_20`` / ``bb_width_20`` derived from one BBANDS call, ``cci_20`` via
CCI(20), ``keltner_dist`` over EMA(20)/ATR(14) (TA-Lib's KC bundles the
middle-band period with the channel, so the explicit EMA+ATR pair keeps this
feature's exact (close − EMA20) / ATR14 spec), ``drawdown_*`` against MAX of
Close, and ``close_loc`` via IBS — TA-Lib's IBS *is* the (C−L)/(H−L) formula
this package already called close location.

Remaining custom pieces (no TA-Lib counterpart): ``down_streak`` (consecutive
down-close counter), ``gap_1`` / ``overnight_ret_5`` / ``intraday_ret_5``
(open-vs-previous-close decomposition).

Definitional notes vs the previous hand-rolled versions: z-score denominators
use TA-Lib's population STDDEV rather than pandas' sample std (~sqrt(n/(n-1))
larger |z|); Wilder recursions seed on the SMA of the first ``period`` bars.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: ``rsi_*`` / ``stoch_k_14`` run 0..100; ``williams_r_14`` runs
-100..0 (TA-Lib convention); ``drawdown_*`` <= 0.

Deferred (needs inputs this module does not receive): ``anchored_vwap_dist``
(earnings dates as anchors) and ``keltner_dist`` upper/lower band positions
(distance-only is provided).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from src.signals.utils import safe_div, ta_in, ta_out

__all__ = ["feat_stretch_reversal", "rsi_series"]


def rsi_series(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI series over all bars via TA-Lib's RSI.

    Bars with no losses in the smoothed window report 100.0; bars without
    enough history are NaN — identical edge behavior to the previous
    hand-rolled ewm recursion, now backed by the maintained C implementation.

    Args:
        close: Close prices, oldest first.
        period: RSI lookback (e.g. 2 for Connors-style RSI(2)).

    Returns:
        RSI series in [0, 100], aligned with ``close``, NaN during warmup.
    """
    return ta_out(talib.RSI(ta_in(close), timeperiod=period), close.index)


def feat_stretch_reversal(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all stretch/reversal features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Input columns must be gap-free
            (no interior NaN); leading warmup NaNs are fine.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    idx = df.index
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    feats: dict[str, pd.Series] = {}

    # --- z-scores vs trailing means ---------------------------------------
    for w in (5, 10, 20, 50):
        ma = ta_out(talib.SMA(ta_in(c), timeperiod=w), idx)
        sd = ta_out(talib.STDDEV(ta_in(c), timeperiod=w), idx)
        feats[f"z_{w}"] = safe_div(c - ma, sd)

    # --- short-term returns -------------------------------------------------
    for w in (1, 3, 5, 10):
        feats[f"ret_{w}"] = ta_out(talib.ROC(ta_in(c), timeperiod=w), idx) / 100.0

    # --- Wilder RSI horizons --------------------------------------------------
    for period in (2, 5, 14):
        feats[f"rsi_{period}"] = rsi_series(c, period)

    # --- position in the recent range ------------------------------------------
    # STOCHF's raw fast %K is exactly 100 * (C − LLV(L,n)) / (HHV(H,n) − LLV(L,n));
    # WILLR uses the same window on High/Low and already reports -100..0.
    stoch_k = talib.STOCHF(ta_in(h), ta_in(l), ta_in(c), fastk_period=14)
    feats["stoch_k_14"] = ta_out(stoch_k, idx)
    feats["williams_r_14"] = ta_out(talib.WILLR(ta_in(h), ta_in(l), ta_in(c), timeperiod=14), idx)

    # --- Bollinger %B and width ---------------------------------------------------
    upper, mid, lower = talib.BBANDS(ta_in(c), timeperiod=20, nbdevup=2, nbdevdn=2)
    band_w = ta_out(upper, idx) - ta_out(lower, idx)
    feats["bb_pctb_20"] = safe_div(c - ta_out(lower, idx), band_w)
    feats["bb_width_20"] = safe_div(band_w, ta_out(mid, idx))

    # --- CCI(20): typical price distance from mean in mean-deviation units -----
    # TA-Lib's CCI is the identical formula (TP − SMA(TP,n)) / (0.015 · MeanDev).
    feats["cci_20"] = ta_out(talib.CCI(ta_in(h), ta_in(l), ta_in(c), timeperiod=20), idx)

    # --- Keltner distance in ATR units ----------------------------------------------
    ema20 = ta_out(talib.EMA(ta_in(c), timeperiod=20), idx)
    atr14 = ta_out(talib.ATR(ta_in(h), ta_in(l), ta_in(c), timeperiod=14), idx)
    feats["keltner_dist"] = safe_div(c - ema20, atr14)

    # --- drawdowns from recent closing highs -----------------------------------------
    for w in (20, 63):
        peak = ta_out(talib.MAX(ta_in(c), timeperiod=w), idx)
        feats[f"drawdown_{w}"] = safe_div(c - peak, peak)   # <= 0

    # --- consecutive down closes ----------------------------------------------------------
    # No TA-Lib counterpart; block-id cumulative counting keeps it vectorized.
    rets = c.pct_change()
    neg = rets < 0
    block_id = (~neg.fillna(True)).cumsum()
    streak = neg.groupby(block_id).cumcount().add(1).where(neg, 0.0)
    feats["down_streak"] = pd.Series(np.where(rets.isna(), np.nan, streak.to_numpy(dtype=float)), index=idx)

    # --- overnight vs intraday decomposition -----------------------------------------------
    # Plain open/close arithmetic; no TA-Lib function spans these pairs.
    feats["gap_1"] = o / c.shift(1) - 1.0
    log_overnight = np.log(o / c.shift(1))
    log_intraday = np.log(c / o.replace(0, np.nan))
    feats["overnight_ret_5"] = log_overnight.rolling(5, min_periods=5).sum()
    feats["intraday_ret_5"] = log_intraday.rolling(5, min_periods=5).sum()

    # --- close location in the day's range (== IBS) --------------------------------------------
    feats["close_loc"] = ta_out(talib.IBS(ta_in(h), ta_in(l), ta_in(c)), idx)

    return pd.DataFrame(feats, index=idx)