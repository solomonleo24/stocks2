"""Momentum-continuation ML track — SEPARATE from the dip (mean-reversion) model.

This package is the mirror-image candidate-trade program to ``src.signals`` /
``experiments``' dip hunt (.agents/notes/ml_phase9_momentum.md):

* DIP track    — signal fires on a stretch BELOW equilibrium (z_20 < -1.5 within
  the last 5 bars) plus a reclaim trigger; bet is reversion back toward trend.
* MOMENTUM track (this one) — signal fires on a dislocation slightly ABOVE
  equilibrium (z_20 > +threshold within the lookback) plus a fresh continuation
  breakout bar (close above prior day's high); bet is that an overextended run
  CONTINUES rather than snaps back.

Isolation contract: NOTHING here imports mutably from the dip track and nothing
here patches it. Reused read-only pieces (identical by design, so results stay
comparable across tracks):

* ``src.signals.feature_frame``            — same X construction per bar.
* ``src.signals.labels.build_labels``      — SAME barrier geometry (profit target
  above entry, stop below, vol-scaled units, H=40, next-open fill). The label
  machinery is direction-agnostic: entry at t+1 open, U/L barriers around E.
* ``src.signals.dataset.Dataset``          — same cleaned-frame dataclass shape.

What differs is ONLY row selection (:mod:`src.ml_momentum.selection`) — which
signal days become candidate trades — everything downstream of "a candidate
exists" is shared code paths called without modification.

Public API::

    from src.ml_momentum import select_momentum_rows, build_momentum_dataset

    ds = build_momentum_dataset("SPY")     # -> Dataset with momentum-selected rows
"""
from __future__ import annotations

from .dataset import build_momentum_dataset
from .selection import MOMENTUM_Z_THRESHOLD, select_momentum_rows

__all__ = [
    "MOMENTUM_Z_THRESHOLD",
    "build_momentum_dataset",
    "select_momentum_rows",
]
