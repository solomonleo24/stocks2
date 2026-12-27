"""Volatility and tail-risk features — checklist group 4.

Realized-vol levels at several horizons plus regime ratios and percentiles,
ATR as a price fraction, range-based estimators (Parkinson, Garman-Klass),
downside volatility, higher moments (skew, excess kurtosis), worst single day,
and market-sensitivity measures where the inputs exist.

All values at bar ``t`` use data through bar ``t`` only; warmup bars are NaN.
Conventions: vols are annualized decimals (0.15 = 15%); ``max_loss_252`` is
<= 0 (worst daily simple return in the window, clipped at 0 when all were up).

Deferred (need series this module does not receive): ``beta_252`` /
``downside_beta`` / ``idio_vol`` — require market index and sector returns;
they will be computed against SPY once the cross-sectional layer wires it in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.utils import TRADING_DAYS_PER_YEAR, safe_div, true_range, wilder_smooth

__all__ = ["feat_vol_tail_risk"]


def feat_vol_tail_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Compute volatility / tail-risk features for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    c = df["Close"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()

    # --- realized vol levels, ratio, percentile -----------------------------------
    vols = {w: rets.rolling(w).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) for w in (10, 20, 60)}
    feats["vol_10"], feats["vol_20"], feats["vol_60"] = vols[10], vols[20], vols[60]
    feats["vol_ratio"] = safe_div(vols[10], vols[60].replace(0, np.nan))
    feats["vol_pct"] = vols[20].rolling(252, min_periods=252).rank(pct=True)

    # --- ATR as fraction of price -----------------------------------------------------
    atr14 = wilder_smooth(true_range(h, l, c), 14)
    feats["atr_pct"] = safe_div(atr14, c)

    # --- range-based volatility estimators (20-bar windows, annualized) ---------------
    log_hl = np.log(h / l.replace(0, np.nan)) ** 2
    park_var = log_hl.rolling(20).mean() / (4 * np.log(2))
    gk_term = 0.5 * log_hl - (2 * np.log(2) - 1) * np.log(c / o.replace(0, np.nan)) ** 2
    gk_var = gk_term.rolling(20).mean()
    feats["parkinson_vol"] = np.sqrt(park_var.clip(lower=0)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    feats["gk_vol"] = np.sqrt(gk_var.clip(lower=0)) * np.sqrt(TRADING_DAYS_PER_YEAR)

    # --- downside vol and shape statistics -----------------------------------------------
    # Downside vol from negative returns only. min_periods must sit BELOW the
    # ~half-of-days expectation (≈28 in 60); at 30 it NaN'd most real windows.
    neg_rets = rets.where(rets < 0)
    feats["downside_vol_60"] = neg_rets.rolling(60, min_periods=20).std(ddof=1) * np.sqrt(
        TRADING_DAYS_PER_YEAR
    )
    roll60 = rets.rolling(60, min_periods=30)
    feats["skew_60"] = roll60.skew()
    feats["kurt_60"] = roll60.kurt()  # excess kurtosis
    worst = rets.rolling(252, min_periods=252).min()
    feats["max_loss_252"] = pd.Series(np.where(worst.to_numpy(dtype=float) < 0, worst.to_numpy(dtype=float), 0.0), index=df.index)
    feats["max_loss_252"][worst.isna()] = np.nan

    return pd.DataFrame(feats, index=df.index)