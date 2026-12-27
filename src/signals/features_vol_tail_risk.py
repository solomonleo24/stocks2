"""Volatility and tail-risk features — checklist group 4.

Realized-vol levels at several horizons plus regime ratios and percentiles,
ATR as a price fraction, range-based estimators (Parkinson, Garman-Klass),
downside volatility, higher moments (skew, excess kurtosis), worst single day,
and market-sensitivity measures where the inputs exist.

Indicator math is delegated to **TA-Lib** wherever an equivalent function
exists: realized vols via STDDEV of daily returns, ``atr_pct`` via NATR
(which *is* ATR/close expressed in percent), ``skew_60`` / ``kurt_60`` via
SKEW/KURTOSIS, and ``max_loss_252`` against MIN of daily returns. TA-Lib's
moments are plain sample-moment formulas rather than pandas' bias-corrected
variants, and SKEW/KURTOSIS require their full window (the previous code
allowed short windows) — immaterial here because the 252-bar drift/trend
group already dominates every row's warmup.

Remaining custom pieces (no TA-Lib counterpart): Parkinson / Garman-Klass
range estimators, downside-only volatility, the vol percentile rank, and the
worst-day clip-at-zero convention.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: vols are annualized decimals (0.15 = 15%); ``max_loss_252`` is
<= 0 (worst daily simple return in the window, clipped at 0 when all were up).

Deferred (need series this module does not receive): ``beta_252`` /
``downside_beta`` / ``idio_vol`` live in the cross-sectional group once a
market index is wired in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from src.signals.utils import TRADING_DAYS_PER_YEAR, safe_div, ta_in, ta_out

__all__ = ["feat_vol_tail_risk"]


def feat_vol_tail_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volatility / tail-risk features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Input columns must be gap-free
            (no interior NaN); leading warmup NaNs are fine.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    idx = df.index
    h, l, o, c = df["High"], df["Low"], df["Open"], df["Close"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()
    rets_arr = ta_in(rets)
    ann = float(np.sqrt(TRADING_DAYS_PER_YEAR))

    # --- realized vol levels, ratio, percentile -----------------------------------
    vols = {w: ta_out(talib.STDDEV(rets_arr, timeperiod=w), idx) * ann for w in (10, 20, 60)}
    feats["vol_10"], feats["vol_20"], feats["vol_60"] = vols[10], vols[20], vols[60]
    feats["vol_ratio"] = safe_div(vols[10], vols[60])   # zero den -> NaN
    feats["vol_pct"] = vols[20].rolling(252, min_periods=252).rank(pct=True)

    # --- ATR as fraction of price -----------------------------------------------------
    # NATR is TA-Lib's normalized ATR: 100 * ATR / close.
    feats["atr_pct"] = ta_out(talib.NATR(ta_in(h), ta_in(l), ta_in(c), timeperiod=14), idx) / 100.0

    # --- range-based volatility estimators (20-bar windows, annualized) ---------------
    # No Parkinson/Garman-Klass functions in TA-Lib — squared-log-range math kept.
    log_hl = np.log(ta_in(h) / np.where(ta_in(l) == 0, np.nan, ta_in(l))) ** 2
    park_var = pd.Series(log_hl, index=idx).rolling(20).mean() / (4 * np.log(2))
    gk_term = 0.5 * log_hl - (2 * np.log(2) - 1) * np.log(
        ta_in(c) / np.where(ta_in(o) == 0, np.nan, ta_in(o))
    ) ** 2
    gk_var = pd.Series(gk_term, index=idx).rolling(20).mean()
    feats["parkinson_vol"] = np.sqrt(pd.Series(park_var.to_numpy(), index=idx).clip(lower=0)) * ann
    feats["gk_vol"] = np.sqrt(pd.Series(gk_var.to_numpy(), index=idx).clip(lower=0)) * ann

    # --- downside vol and shape statistics -----------------------------------------------
    # Downside vol from negative returns only; min_periods must sit BELOW the
    # ~half-of-days expectation (~28 in 60); at 30 it NaN'd most real windows.
    neg_rets = rets.where(rets < 0)
    feats["downside_vol_60"] = neg_rets.rolling(60, min_periods=20).std(ddof=1) * ann
    feats["skew_60"] = ta_out(talib.SKEW(rets_arr, timeperiod=60), idx)
    feats["kurt_60"] = ta_out(talib.KURTOSIS(rets_arr, timeperiod=60), idx)   # excess kurtosis
    worst = ta_out(talib.MIN(rets_arr, timeperiod=252), idx)
    feats["max_loss_252"] = worst.clip(upper=0.0)      # all-up window -> flat 0, not positive

    return pd.DataFrame(feats, index=idx)