"""Mean-reversion statistics — checklist group 3.

From a single ticker's daily returns: lag autocorrelations over a trailing
year and Lo-MacKinlay-style variance ratios (random-walk benchmark is
``w * var(daily)`` for an ``w``-bar horizon).

Plus Ornstein-Uhlenbeck timing (:func:`ar1_stats`): per-bar AR(1) fit of the
linearly detrended log close yields ``ou_halflife_{63,126}`` (bars until an
equilibrium deviation decays by half; NaN where the window does not revert)
and ``ou_z_63`` (today's residual from the fitted equilibrium in units of the
window's residual spread). The z-score uses only the short window because a
126-bar variant would duplicate ``trend_resid_z_126`` from the drift bucket
identically; the half-life horizons bracket the 40-bar trade horizon used by
the label pipeline.

Variance terms are computed with TA-Lib's VAR (population variance — the
ddof choice cancels inside each ratio, so values are unchanged from the
previous sample-variance versions); horizon returns come from ROC. The lag
autocorrelations stay on pandas' rolling ``corr`` because TA-Lib has no
arbitrary-lag autocorrelation indicator.

Deferred from this module (see ml-signals plan):
    * ``kalman_gap`` — state-space filter; heavier dependency, later pass.
    * ``past_dip_hit`` / ``past_dip_ret`` — require a store of the ticker's
      earlier closed-out signals; separate infrastructure layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from src.signals.utils import safe_div, ta_in, ta_out

__all__ = ["ar1_stats", "feat_mean_reversion"]


def feat_mean_reversion(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean-reversion statistics for one ticker's daily bars.

    Args:
        df: Normalized OHLCV frame with Open/High/Low/Close/Volume columns,
            indexed by date, oldest first. Only Close is used here. Input
            must be gap-free (no interior NaN); leading warmup NaNs are fine.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        wherever a value cannot be computed yet.
    """
    idx = df.index
    c = df["Close"]
    feats: dict[str, pd.Series] = {}
    rets = c.pct_change()
    rets_arr = ta_in(rets)

    # --- autocorrelation of returns over a trailing year ------------------------
    # No TA-Lib autocorrelation-at-lag function — rolling corr stays manual.
    for k in (1, 5):
        feats[f"autocorr_{k}"] = rets.rolling(126, min_periods=126).corr(rets.shift(k))

    # --- variance ratios vs the random-walk benchmark ------------------------------
    var_daily = ta_out(talib.VAR(rets_arr, timeperiod=252), idx)
    for w in (5, 20):
        horizon_ret = ta_out(talib.ROC(ta_in(c), timeperiod=w), idx) / 100.0
        var_w = ta_out(talib.VAR(ta_in(horizon_ret), timeperiod=252), idx)
        feats[f"var_ratio_{w}"] = safe_div(var_w, w * var_daily)   # zero den -> NaN

    # --- OU/AR(1) half-life + short-horizon residual z ------------------------
    log_c = np.log(ta_in(c))
    for w in (63, 126):
        hl, z = ar1_stats(log_c, w)
        feats[f"ou_halflife_{w}"] = pd.Series(hl, index=idx)
        if w == 63:   # ou_z at the short horizon only — a 126-bar variant
            feats["ou_z_63"] = pd.Series(z, index=idx)   # duplicates trend_resid_z_126

    return pd.DataFrame(feats, index=idx)

def ar1_stats(log_c: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling AR(1)/OU statistics of the linearly detrended log close.

    Each bar t fits ``log_close ~ slope * t + intercept`` over the trailing
    ``window`` closes ending at t (strided windows, end-aligned like
    :func:`src.signals.features_drift_trend.trend_resid_stats`), then treats
    the fit's residuals as the equilibrium-deviation series x and estimates
    the AR(1) coefficient phi from lag pairs within the window:

        phi = cov(x[k], x[k+1]) / var(x[k])        (sample moments; any ddof
                                                    choice cancels in ratio)

    Under discrete OU dynamics phi = exp(-dt/halflife_rate); the half-life is
    ``ln(2) / -ln(phi)``, reported ONLY where 0 < phi < 1 — a non-reverting
    or explosive window (phi >= 1) carries no reversion timing and yields NaN
    rather than a misleading negative/complex number. A companion z-score puts
    the current bar's residual in units of the window's residual spread.

    Small-sample correction: with only ``T = window - 1`` lag pairs per window,
    OLS phi is biased toward zero by Kendall's first-order term, E[phi_hat] ~=
    phi - (1 + 3*phi)/T; uncorrected windows at phi ~ 0.9 read ~0.85 and report
    half-lives ~35% too short. The estimate is inverted exactly before use:
    phi_adj = (phi_hat + 1/T) / (1 - 3/T) (applied only while T > 4).

    Args:
        log_c: Log-close array (leading warmup NaNs fine; windows touching
            non-finite values produce NaN rows).
        window: Detrend+AR(1) fit length in bars.

    Returns:
        Tuple ``(half_life_bars, resid_z)`` arrays aligned with ``log_c``,
        NaN over warmup, degenerate fits, and non-mean-reverting windows.
    """
    n = len(log_c)
    hl_arr = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    if n < window or window < 8:
        return hl_arr, z_arr

    arr = np.asarray(log_c, dtype=float)
    wins = np.lib.stride_tricks.sliding_window_view(arr, window)   # row k -> bars [k..k+window)
    x = np.arange(window, dtype=float)
    sx = x.sum()
    denom_x = window * (x * x).sum() - sx * sx

    sy = wins.sum(axis=1)
    sxy = wins @ x
    good = np.isfinite(wins).all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(good & (denom_x != 0), (window * sxy - sx * sy) / denom_x, np.nan)
        intercept = np.where(np.isfinite(slope), (sy - slope * sx) / window, np.nan)

    resid = wins - (intercept[:, None] + slope[:, None] * x[None, :])
    lag, cur = resid[:, :-1], resid[:, 1:]
    ml, mc = lag.mean(axis=1), cur.mean(axis=1)
    var_lag = ((lag - ml[:, None]) ** 2).mean(axis=1)
    cov_lag_cur = ((lag - ml[:, None]) * (cur - mc[:, None])).mean(axis=1)

    # EPS guard: constant (or float-roundoff-flat) windows leave ~1e-16 residuals;
    # their "correlations" are noise and must not masquerade as reversion signal.
    eps = 1e-12
    phi_raw = np.where(var_lag > eps**2,
                       cov_lag_cur / np.where(var_lag == 0, np.nan, var_lag), np.nan)
    t_pairs = float(window - 1)
    if t_pairs > 4:   # invert the Kendall downward bias E[phi_hat] = phi - (1+3phi)/T
        phi = (phi_raw + 1.0 / t_pairs) / (1.0 - 3.0 / t_pairs)
    else:
        phi = phi_raw
    reverting = np.isfinite(phi) & (phi > 0.0) & (phi < 1.0)
    half_life = np.where(reverting, np.log(2.0) / -np.log(np.where(reverting, phi, np.nan)), np.nan)

    resid_std = np.sqrt((resid ** 2).mean(axis=1))                 # population spread of the fit
    z = np.where(resid_std > eps, resid[:, -1] / np.maximum(resid_std, eps), np.nan)

    hl_arr[window - 1:] = np.where(good & np.isfinite(half_life), half_life, np.nan)
    z_arr[window - 1:] = np.where(good & np.isfinite(z), z, np.nan)
    return hl_arr, z_arr
