"""Relative and cross-sectional features — checklist group 6.

The only grouping that cannot be computed from one ticker's own bars: every
feature here needs an external reference (index returns, universe peers, or
sector membership). This module provides the machinery; callers supply inputs.

Implemented given a market close series (e.g. SPY):
    * ``corr_market_60`` — trailing correlation of daily returns with the index.
    * ``beta_252`` / ``downside_beta`` — trailing regression sensitivity;
      downside beta uses only negative-market-move days (fit through t, so
      bar-t values use returns through t exclusively).
    * ``resid_ret_{1,5,20}`` / ``resid_z`` — return beyond the fitted
      beta x market move, summed over horizons and z-scored against its own
      trailing mean/std (no lookahead: fit and prediction share information
      set as of bar t).

Deferred until data sources exist (documented, not silently skipped):
    * ``idio_vol`` — market *and* sector residualization.
    * ``sector_ret_*``, ``sector_rank_value``, ``sector_rank_quality`` — need
      sector classification + valuation/fundamentals feed.
    * ``peer_gap`` — spread against most-correlated peers once we screen peer
      sets; buildable on this module's rolling-covariance helpers later.

Universe-level rankings are produced by :func:`add_universe_ranks`, which
takes a dict of per-ticker feature frames and ranks one column across them
(latest bar only — candidate-selection context, not point-in-time training
inputs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.utils import safe_div

__all__ = [
    "feat_cross_sectional",
    "add_universe_ranks",
    "universe_percentile",
]


def _roll_mean(x: pd.Series, n: int, min_obs: int | None = None) -> pd.Series:
    """Rolling mean; requires ``min_obs`` (default ``n``) finite values."""
    return x.rolling(n, min_periods=min_obs if min_obs is not None else n).mean()


def _roll_var(x: pd.Series, n: int) -> pd.Series:
    """Sample rolling variance with the same n/(n-1) scaling as :func:`_roll_cov`.

    Keeps beta ratios exact when regressing a series on itself: cov(x,x)
    under _roll_cov equals this variance bar for bar.
    """
    mu = x.rolling(n, min_periods=n).mean()
    m2 = (x * x).rolling(n, min_periods=n).mean()
    pop_var = m2 - mu * mu
    return pop_var * n / (n - 1)


def _roll_cov(x: pd.Series, y: pd.Series, n: int, min_obs: int | None = None) -> pd.Series:
    """Sample rolling covariance via E[xy] - E[x]E[y], ddof=1.

    Rows where either series is NaN propagate as NaN inside the product;
    the window only completes once enough paired observations exist.
    """
    mp = min_obs if min_obs is not None else n
    mx = x.rolling(n, min_periods=mp).mean()
    my = y.rolling(n, min_periods=mp).mean()
    mxy = (x * y).rolling(n, min_periods=max(mp, 2)).mean()
    cov_pop = mxy - mx * my
    # Scale population moments to sample covariance: n / (n - 1).
    return cov_pop * n / (n - 1)


def _roll_cov_partial(x: pd.Series, y: pd.Series, n: int, min_obs: int) -> pd.Series:
    """Covariance over a fixed window tolerating fewer than ``min_obs`` valid pairs.

    Used for downside statistics where zero-filling keeps windows aligned but
    early bars may still have few negative-market days.
    """
    both = x.notna() & y.notna()
    xy = (x * y).where(both)
    xx = x.where(both)
    yy = y.where(both)
    cnt = both.astype(float).rolling(n, min_periods=1).sum()
    mx = xx.rolling(n, min_periods=min_obs).sum() / cnt.replace(0, np.nan)
    my = yy.rolling(n, min_periods=min_obs).sum() / cnt.replace(0, np.nan)
    mxy = xy.rolling(n, min_periods=min_obs).sum() / cnt.replace(0, np.nan)
    cov_pop = mxy - mx * my
    return cov_pop * cnt / (cnt - 1).replace(0, np.nan)


def feat_cross_sectional(df: pd.DataFrame, market_close: pd.Series | None = None) -> pd.DataFrame:
    """Compute cross-sectional features for one ticker versus the market.

    Args:
        df: Normalized OHLCV frame with Close (at minimum), indexed by date,
            oldest first.
        market_close: Market index closes (e.g. SPY); reindexed onto
            ``df.index``. When None, all-NaN placeholder columns are emitted
            so downstream consumers keep a stable schema.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        during warmup or entirely NaN when no market series was supplied.
    """
    c = df["Close"]
    cols = ["corr_market_60", "beta_252", "downside_beta",
            "resid_ret_1", "resid_ret_5", "resid_ret_20", "resid_z"]

    if market_close is None:
        return pd.DataFrame({col: np.nan for col in cols}, index=df.index)

    sret = c.pct_change()
    mret = pd.Series(market_close).reindex(c.index).ffill(limit=5).pct_change()

    # Rolling covariance against the market on aligned dates. DataFrame
    # .rolling().cov() returns MultiIndex columns; explicit moments are used
    # instead (sample covariance via the E[xy] - E[x]E[y] identity).
    joint_cov = _roll_cov(sret, mret, 60)
    m_var = _roll_var(mret, 60)
    beta60 = safe_div(joint_cov, m_var.replace(0, np.nan))
    resid = sret - beta60 * mret

    r_sd = sret.rolling(60, min_periods=60).std(ddof=1)
    m_sd = mret.rolling(60, min_periods=60).std(ddof=1)
    corr = safe_div(joint_cov, (r_sd * m_sd).replace(0, np.nan))

    # Trailing full-year beta from a dedicated 252-bar window.
    cov_252 = _roll_cov(sret, mret, 252)
    var_252 = _roll_var(mret, 252)
    beta_252 = safe_div(cov_252, var_252.replace(0, np.nan))

    # Downside beta: covariance with negative market moves over their variance.
    dn_m = mret.where(mret < 0, 0.0)          # zeros on flat/up days so windows stay aligned
    dn_cov = _roll_cov_partial(sret, dn_m, 60, min_obs=40)
    dn_var = _roll_mean(dn_m * dn_m, 60, min_obs=40)
    downside_beta = safe_div(dn_cov, dn_var.replace(0, np.nan))

    mu = resid.rolling(63, min_periods=63).mean()
    sd = resid.rolling(63, min_periods=63).std(ddof=1)

    feats = {
        "corr_market_60": corr,
        "beta_252": beta_252,
        "downside_beta": downside_beta,
        "resid_ret_1": resid,
        "resid_ret_5": resid.rolling(5, min_periods=5).sum(),
        "resid_ret_20": resid.rolling(20, min_periods=20).sum(),
        "resid_z": safe_div(resid - mu, sd),
    }
    return pd.DataFrame(feats, index=df.index)


def universe_percentile(value: float, cross_section: dict[str, float]) -> float:
    """Percentile rank of ``value`` within a cross-section mapping.

    Args:
        value: The metric to place (e.g. one ticker's mom_12_1).
        cross_section: Mapping ticker -> metric across the universe; NaN and
            non-finite entries are excluded from ranking.

    Returns:
        Percentile in [0, 1] via midrank convention; NaN when the input or
        the usable cross-section is empty.
    """
    if not np.isfinite(value):
        return float("nan")
    good = {k: v for k, v in cross_section.items() if np.isfinite(v)}
    if not good:
        return float("nan")
    below = sum(1 for v in good.values() if v < value)
    equal = sum(1 for v in good.values() if v == value)
    return (below + 0.5 * equal) / len(good)


def add_universe_ranks(frames: dict[str, pd.DataFrame], columns: tuple[str, ...] = ("mom_12_1", "ret_5")) -> dict[str, dict[str, float]]:
    """Rank columns across a universe of per-ticker feature frames.

    Ranks use the latest bar only — intended as candidate-selection context,
    not point-in-time training inputs (a history version needs one
    cross-section per date).

    Args:
        frames: Mapping ticker -> feature frame from any group module that
            contains the ranked columns.
        columns: Feature names to rank (defaults to momentum and reversal).

    Returns:
        Mapping ``{"rank_<col>": {ticker: percentile}}``; tickers missing the
        column or with NaN at the last bar receive NaN.
    """
    out: dict[str, dict[str, float]] = {}
    for col in columns:
        snap: dict[str, float] = {}
        for tk, fr in frames.items():
            vals = fr[col].to_numpy(dtype=float) if col in fr.columns else np.array([np.nan])
            snap[tk] = float(vals[-1]) if len(vals) else float("nan")
        ranks = {tk: universe_percentile(val, snap) for tk, val in snap.items()}
        out[f"rank_{col}"] = ranks
    return out