"""Volume and liquidity features — checklist group 5.

Relative volume against the 20-day norm, volume z-score, on-balance-volume
trend, money-flow indicators (MFI, Chaikin Money Flow), up/down day volume
split, traded-value size, Amihud illiquidity and a Roll-style bid-ask spread
estimate recovered from price bounces.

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

from src.signals.utils import TRADING_DAYS_PER_YEAR, safe_div

__all__ = ["feat_volume_liquidity"]


def feat_volume_liquidity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volume/liquidity features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    v = df["Volume"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()

    # --- relative volume vs 20-day norm ------------------------------------------
    vol_ma20 = v.rolling(20).mean()
    for w in (1, 5):
        feats[f"rvol_{w}"] = safe_div(v.rolling(w).mean(), vol_ma20.replace(0, np.nan))
    vol_sd20 = v.rolling(20).std(ddof=1)
    feats["volume_z"] = safe_div(v - vol_ma20, vol_sd20.replace(0, np.nan))

    # --- on-balance volume trend ---------------------------------------------------
    obv = (np.sign(rets.fillna(0.0)) * v).cumsum()
    obv_delta = obv - obv.shift(20)
    feats["obv_slope_20"] = safe_div(obv_delta, (vol_ma20 * 20).replace(0, np.nan))

    # --- money flow: MFI(14) and Chaikin Money Flow(20) -------------------------------
    tp = (h + l + c) / 3
    mf = tp * v
    up_days = tp > tp.shift(1)
    down_days = tp < tp.shift(1)
    mf_pos = mf.where(up_days).fillna(0.0)
    mf_neg = mf.where(down_days).abs().fillna(0.0)   # magnitude of flow on down days
    pos_sum = mf_pos.rolling(14, min_periods=14).sum()
    neg_sum = mf_neg.rolling(14, min_periods=14).sum()
    # Classic RSI-style money-flow ratio on rolling inflow/outflow sums:
    # pure outflow -> ratio 0 -> MFI 0 (a real state, not a fake floor);
    # pure inflow handled explicitly below so it reports 100 rather than NaN.
    mfi = 100 - 100 / (1 + pos_sum / neg_sum.replace(0, np.nan))
    mfi[(pos_sum > 0) & (neg_sum == 0)] = 100.0
    feats["mfi_14"] = mfi

    day_rng = (h - l).replace(0, np.nan)
    clv = ((c - l) - (h - c)) / day_rng            # close location value, per bar
    acc = (clv * v).rolling(20, min_periods=20).sum()
    feats["cmf_20"] = safe_div(acc, v.rolling(20, min_periods=20).sum().replace(0, np.nan))

    # --- up/down volume split over 20 days -----------------------------------------------
    up_vol = v.where(rets > 0, 0.0).rolling(20, min_periods=20).sum()
    dn_vol = v.where(rets < 0, 0.0).rolling(20, min_periods=20).sum()
    feats["up_down_vol"] = safe_div(up_vol, dn_vol.replace(0, np.nan))

    # --- traded value and Amihud illiquidity --------------------------------------------------
    dollar_vol = c * v
    feats["dollar_vol"] = np.log(dollar_vol.rolling(20).mean().replace(0, np.nan))
    amihud_daily = rets.abs() / dollar_vol.replace(0, np.nan)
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

    return pd.DataFrame(feats, index=df.index)