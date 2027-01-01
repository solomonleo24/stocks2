"""The classifier's output type and the regime enum.

Kept in its own module so both the classifier and the router can import
it without a cycle (``read`` imports nothing from this package).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.sandbox.regime.features import RegimeFeatures


class Regime(str, Enum):
    """Four market regimes derived from daily closes.

    Precedence order is enforced by the classifier, not the enum.
    """

    BEAR = "bear"
    PULLBACK = "pullback"
    DRIFT_UP = "drift_up"
    SIDEWAYS = "sideways"


@dataclass(frozen=True)
class RegimeRead:
    """One classified read for one ticker/day.

    Attributes:
        ticker: Symbol being classified.
        regime: Winning classification.
        features: The feature snapshot that produced ``regime`` (audit).
    """

    ticker: str
    regime: Regime
    features: RegimeFeatures