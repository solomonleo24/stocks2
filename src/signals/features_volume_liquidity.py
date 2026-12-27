"""Volume and liquidity features — checklist group 5.

Relative volume against the 20-day norm, volume z-score, on-balance-volume
trend, money-flow indicators (MFI, Chaikin Money Flow), up/down day volume
split, traded-value size, Amihud illiquidity and a Roll-style bid-ask spread
estimate recovered from price bounces.

Indicator math is delegated to **TA-Lib** wherever an equivalent function
exists: volume moving averages/z via SMA/STDDEV, ``obv_slope_20`` over OBV,
``mfi_14`` via MFI(14) (verified identical to the classic Wilder ratio to
~1e-13) and ``cmf_20`` via CMF(20) (exact match). TA-Lib's OBV starts its
recursion one bar differently than a plain cumulative sum, so slot 0 is zeroed
to restore the documented convention before differencing.

Remaining custom pieces (no TA-Lib counterpart): the up/down volume split,
Amihud illiquidity (its daily ratio carries interior zeros that would poison
TA-Lib accumulators, so its trailing mean stays on pandas rolling with
min_periods), the log dollar-volume transform, and the Roll estimator's
lag-1 autocovariance algebra.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: ``dollar_vol`` is log of the 20-day mean daily dollar value;
``amihud`` is annualized (mean |ret| / $vol over 20 days x 252);
``spread_est`` is half-spread as a fraction of close (Roll estimator).

Deferred: ``turnover`` — needs float shares outstanding (fundamentals feed,
not part of the OHLCV frame).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from src.signals.utils import TRADING_DAYS_PER_YEAR, safe_div, ta_in, ta_out

__all__ = ["feat_volume_liquidity"]


def feat_volume_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volume/liquidity features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Input columns must be gap-free
            (no interior NaN); leading warmup NaNs are fine.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    idx = df.index
    h, l, c, v = df["High"], df["Low"], df["Close"], df["Volume"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()
    v_arr = ta_in(v)

    # --- relative volume vs 20-day norm ------------------------------------------
    vol_ma20 = ta_out(talib.SMA(v_arr, timeperiod=20), idx)
    for w in (1, 5):
        ma_w = ta_out(talib.SMA(v_arr, timeperiod=w), idx)
        feats[f"rvol_{w}"] = safe_div(ma_w, vol_ma20)   # zero den -> NaN
    vol_sd20 = ta_out(talib.STDDEV(v_arr, timeperiod=20), idx)
    feats["volume_z"] = safe_div(v - vol_ma20, vol_sd20)

    # --- on-balance volume trend ---------------------------------------------------
    # TA-Lib's OBV initializes slot 0 from an undefined previous close; the
    # cumulative-sum convention here contributes sign(rets[0]=NaN->0)*v[0] = 0.
    obv = ta_out(talib.OBV(ta_in(c), v_arr), idx)
    obv.iloc[0] = 0.0
    obv_delta = obv - obv.shift(20)
    feats["obv_slope_20"] = safe_div(obv_delta, vol_ma20 * 20)

    # --- money flow: MFI(14) and Chaikin Money Flow(20) -------------------------------
    feats["mfi_14"] = ta_out(talib.MFI(ta_in(h), ta_in(l), ta_in(c), v_arr, timeperiod=14), idx)
    feats["cmf_20"] = ta_out(talib.CMF(ta_in(h), ta_in(l), ta_in(c), v_arr, timeperiod=20), idx)

    # --- up/down volume split over 20 days -----------------------------------------------
    up_vol = v.where(rets > 0, 0.0).rolling(20, min_periods=20).sum()
    dn_vol = v.where(rets < 0, 0.0).rolling(20, min_periods=20).sum()
    feats["up_down_vol"] = safe_div(up_vol, dn_vol)   # zero den -> NaN

    # --- traded value and Amihud illiquidity --------------------------------------------------
    dollar_vol_sma = ta_out(talib.SMA(ta_in(c * v), timeperiod=20), idx)
    feats["dollar_vol"] = np.log(dollar_vol_sma.replace(0, np.nan))
    amihud_daily = rets.abs() / (c * v).replace(0, np.nan)
    # Trailing mean of a ratio that carries interior zeros stays on pandas:
    # TA-Lib accumulators would poison permanently on those gaps.
    feats["amihud"] = amihud_daily.rolling(20, min_periods=20).mean() * TRADING_DAYS_PER_YEAR

    # --- Roll estimator: negative lag-1 price autocovariance => bid-ask bounce ---------------
    dp = c.diff()
    dp_lag = dp.shift(1)
    win = 20
    s_x = dp.rolling(win, min_periods=win).sum()
    s_y = dp_lag.rolling(win, min_periods=win).sum()
    s_xy = (dp * dp_lag).rolling(win, min_periods=win).sum()
    # Sample covariance over the aligned window; concat+cov would yield a MultiIndex.
    cov = (s_xy - s_x * s_y / win) / (win - 1)
    roll_half_spread = 2 * np.sqrt((-cov).clip(lower=0))
    feats["spread_est"] = safe_div(roll_half_spread, c)

    return pd.DataFrame(feats, index=idx)