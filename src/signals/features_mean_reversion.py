"""Mean-reversion statistics — checklist group 3.

From a single ticker's daily returns: lag autocorrelations over a trailing
year and Lo-MacKinlay-style variance ratios (random-walk benchmark is
``w * var(daily)`` for an ``w``-bar horizon).

Deferred from this module (see ml-signals plan):
    * ``ou_halflife`` / ``ou_z`` — AR(1) fit of detrended price; next pass,
      needs a rolling-regression helper analogous to ols_log_price.
    * ``kalman_gap`` — state-space filter; heavier dependency, later pass.
    * ``past_dip_hit`` / ``past_dip_ret`` — require a store of the ticker's
      earlier closed-out signals; separate infrastructure layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["feat_mean_reversion"]


def feat_mean_reversion(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean-reversion statistics for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Only Close is used here.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    c = df["Close"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()

    # --- autocorrelation of returns over a trailing year ------------------------
    for k in (1, 5):
        feats[f"autocorr_{k}"] = rets.rolling(126, min_periods=126).corr(rets.shift(k))

    # --- variance ratios vs the random-walk benchmark ------------------------------
    var_daily = rets.rolling(252, min_periods=252).var(ddof=1)
    for w in (5, 20):
        horizon_ret = c / c.shift(w) - 1.0
        var_w = horizon_ret.rolling(252, min_periods=252).var(ddof=1)
        feats[f"var_ratio_{w}"] = _vr_safe(var_w, w * var_daily.replace(0, np.nan))

    return pd.DataFrame(feats, index=df.index)


def _vr_safe(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Variance-ratio division with zero/NaN denominators mapped to NaN."""
    from src.signals.utils import safe_div

    return safe_div(numerator, denominator)