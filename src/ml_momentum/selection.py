"""Momentum-continuation signal-day selection — mirror of the dip rule.

The dip track (``src.signals.labels.select_signal_rows``) fires when a deep
stretch BELOW equilibrium happened recently AND price reclaims above the prior
day's high; the bet is mean reversion back toward trend.

This module fires the MIRROR: an overextended stretch ABOVE equilibrium within
the lookback (z_20 > +threshold — a "dislocation slightly above" the running
mean), CONFIRMED by a fresh continuation bar closing above the prior day's
high. The reclaim trigger is kept identical on purpose — in both tracks it is
the confirmation that buyers/sellers have taken the next leg — but its meaning
inverts: for dips it was a RECLAMATION from below, here it is a BREAKOUT
extension from above. Both conditions are price-only so they can be evaluated
at close of t with no lookahead; labels look forward by design downstream.

Frozen starting point (pre-registered in .agents/notes/ml_phase9_momentum.md):
threshold magnitude +1.5 mirrors the dip rule's -1.5 exactly ("slightly above"
= same distance band above equilibrium as below); 5-bar lookback and the H=40
trade geometry are inherited unchanged so cross-track comparisons stay honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.signals.features_stretch_reversal import feat_stretch_reversal

__all__ = ["select_momentum_rows", "MOMENTUM_Z_THRESHOLD"]

#: Frozen mirror of the dip rule's z_threshold=-1.5 (same distance band, other side).
MOMENTUM_Z_THRESHOLD = 1.5


def select_momentum_rows(
    ohlcv: pd.DataFrame,
    stretch_col: str = "z_20",
    stretch_threshold: float = MOMENTUM_Z_THRESHOLD,
    stretch_lookback: int = 5,
) -> pd.DatetimeIndex:
    """Momentum-continuation candidate signal days using price-only conditions.

      1. dislocation-above: ``stretch_col`` was ABOVE ``+stretch_threshold`` at
         some bar within the last ``stretch_lookback`` days (an overextension
         upward happened recently — the run stretched away from its mean);
      2. continuation trigger: close of t is above the PRIOR day's high (a fresh
         breakout bar extending the move; mirror of the dip rule's reclaim bar).

    Args:
        ohlcv: Daily bars with Open/High/Low/Close columns (any casing).
        stretch_col: Feature column holding the z-score (default ``z_20``).
        stretch_threshold: Positive cutoff for the overextension condition;
            default +1.5 mirrors the frozen pre-registration.
        stretch_lookback: Days during which the overextension must have fired.

    Returns:
        DatetimeIndex of signal-day timestamps satisfying both conditions. Bars
        where either condition cannot be evaluated are excluded.

    Raises:
        KeyError: If ``stretch_col`` is not produced by the feature builder.
    """
    df = _normalize(ohlcv)
    feats = feat_stretch_reversal(df)
    if stretch_col not in feats.columns:
        raise KeyError(f"feature frame has no {stretch_col!r}; got {list(feats.columns)[:8]}...")

    # Mirror of select_signal_rows with the inequality flipped to the upper side.
    was_overextended = (feats[stretch_col] > stretch_threshold).astype(float)
    rolled = was_overextended.rolling(stretch_lookback, min_periods=stretch_lookback).max()
    extended = rolled.fillna(0.0) > 0
    trigger = pd.Series(
        np.nan_to_num(df["Close"].to_numpy() > df["High"].shift(1).to_numpy(), nan=False),
        index=df.index,
    )
    return df.index[extended & trigger]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary-cased column names to canonical OHLCV and sort ascending."""
    lower = {str(c).lower(): c for c in df.columns}
    renames = {}
    for want in ("open", "high", "low", "close"):
        if want not in lower:
            raise KeyError(f"missing required column {want!r}; got {list(df.columns)}")
        renames[lower[want]] = want.capitalize()
    canonical_cols = [renames[lower[w]] for w in ("open", "high", "low", "close")]
    out = df.rename(columns=renames)[canonical_cols].copy()
    out.index = pd.DatetimeIndex(out.index)
    return out.sort_index()
