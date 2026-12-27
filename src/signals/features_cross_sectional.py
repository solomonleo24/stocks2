"""Relative and cross-sectional features — checklist group 6.

The only grouping that cannot be computed from one ticker's own bars: every
feature here needs an external reference (index returns, universe peers, or
sector membership). This module provides the machinery; callers supply inputs.

Implemented given a market close series (e.g. SPY):
    * ``corr_market_60`` — trailing correlation of daily returns with the
      index, via TA-Lib CORREL.
    * ``beta_252`` / ``downside_beta`` — trailing regression sensitivity via
      TA-Lib BETA; downside beta uses only negative-market-move days and
      stays on manual partial-covariance algebra because zero-filled windows
      have no TA-Lib counterpart (fit through t, so bar-t values use returns
      through t exclusively).
    * ``resid_ret_{1,5,20}`` / ``resid_z`` — return beyond the fitted
      beta x market move (the 60-bar beta itself comes from TA-Lib BETA),
      aggregated over horizons and z-scored against its own trailing
      mean/std (no lookahead: fit and prediction share information set as of
      bar t).

TA-Lib safety note: CORREL/BETA silently emit zeros (and the moment-based
accumulators poison permanently) when a window contains an interior NaN
pair, which market reindexing can create when the index gaps more than the
ffill limit. Every two-series call here therefore masks its output to
pairwise-clean windows first, restoring the package's "NaN when undefined"
contract exactly. The residual aggregations then run on pandas rolling with
min_periods for the same reason — the masked residual series may carry holes
that TA-Lib accumulators would not survive.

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
import talib

from src.signals.utils import safe_div, ta_out

__all__ = [
    "add_universe_ranks",
    "feat_cross_sectional",
    "universe_percentile",
]


def _pair_clean_mask(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    """Boolean mask: True where the trailing ``window`` has no NaN/inf pair.

    TA-Lib's CORREL/BETA do not degrade gracefully on gap-containing windows
    (silent zeros / poisoned accumulators), so outputs are masked with this
    to reproduce strict pairwise-complete-sample semantics. Windows with too
    few observations mask out too — they are warmup NaNs anyway.
    """
    bad = (~np.isfinite(x.to_numpy(dtype=float))) | (~np.isfinite(y.to_numpy(dtype=float)))
    bad_count = pd.Series(bad.astype(float), index=x.index).rolling(window, min_periods=window).sum()
    return bad_count.fillna(1.0) == 0.0


def _ta_pair(func_name: str, x: np.ndarray, y: np.ndarray, window: int, index: pd.Index) -> pd.Series:
    """Run a two-series TA-Lib function and NaN-mask every non-clean window."""
    raw = getattr(talib, func_name)(x, y, timeperiod=window)
    out = ta_out(raw, index)
    xs, ys = pd.Series(x, index=index), pd.Series(y, index=index)
    out[~_pair_clean_mask(xs, ys, window)] = np.nan
    return out


def feat_cross_sectional(df: pd.DataFrame, market_close: pd.Series | None = None) -> pd.DataFrame:
    """Compute cross-sectional features for one ticker versus the market.

    Args:
        df: Normalized OHLCV frame with Close (at minimum), indexed by date,
            oldest first. Input must be gap-free; leading warmup NaNs are fine.
        market_close: Market index closes (e.g. SPY); reindexed onto
            ``df.index``. When None, all-NaN placeholder columns are emitted
            so downstream consumers keep a stable schema.

    Returns:
        Feature DataFrame aligned with ``df`` (same length and index); NaN
        during warmup or entirely NaN when no market series was supplied.
    """
    idx = df.index
    c = df["Close"]
    cols = ["corr_market_60", "beta_252", "downside_beta",
            "resid_ret_1", "resid_ret_5", "resid_ret_20", "resid_z"]

    if market_close is None:
        return pd.DataFrame({col: np.nan for col in cols}, index=idx)

    sret = c.pct_change()
    mret = pd.Series(market_close).reindex(c.index).ffill(limit=5).pct_change()

    # TA-Lib CORREL/BETA on aligned daily returns; masked to pairwise-clean
    # windows so market gaps surface as NaN instead of silent zeros.
    corr = _ta_pair("CORREL", sret.to_numpy(dtype=float), mret.to_numpy(dtype=float), 60, idx)
    beta_252 = _ta_pair("BETA", sret.to_numpy(dtype=float), mret.to_numpy(dtype=float), 252, idx)
    beta60 = _ta_pair("BETA", sret.to_numpy(dtype=float), mret.to_numpy(dtype=float), 60, idx)

    resid = sret - beta60 * mret          # NaN wherever the beta window wasn't clean

    # Downside beta: covariance with negative market moves over their variance.
    # Zero-filled windows keep alignment but may hold few valid pairs early —
    # partial-sample covariance has no TA-Lib counterpart, stays manual.
    dn_m = mret.where(mret < 0, 0.0)      # zeros on flat/up days
    dn_cov = _roll_cov_partial(sret, dn_m, 60, min_obs=40)
    dn_var = dn_m.pow(2).rolling(60, min_periods=40).mean()
    downside_beta = safe_div(dn_cov, dn_var)   # zero den -> NaN

    feats = {
        "corr_market_60": corr,
        "beta_252": beta_252,
        "downside_beta": downside_beta,
        "resid_ret_1": resid,
        # Residual aggregations run on pandas rolling (min_periods semantics):
        # the masked residual can carry mid-series holes that TA-Lib
        # accumulators would not survive.
        "resid_ret_5": resid.rolling(5, min_periods=5).sum(),
        "resid_ret_20": resid.rolling(20, min_periods=20).sum(),
        "resid_z": safe_div(resid - resid.rolling(63, min_periods=63).mean(),
                            resid.rolling(63, min_periods=63).std(ddof=1)),
    }
    return pd.DataFrame(feats, index=idx)


def _roll_cov_partial(x: pd.Series, y: pd.Series, n: int, min_obs: int) -> pd.Series:
    """Covariance over a fixed window tolerating fewer than ``min_obs`` valid pairs.

    Used for downside statistics where zero-filling keeps windows aligned but
    early bars may still have few negative-market days. No TA-Lib equivalent —
    partial-sample covariance is not an indicator in the library.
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