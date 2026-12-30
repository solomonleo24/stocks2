"""Thresholds for the daily-close regime classifier.

Every number used by :class:`RegimeClassifier` lives here — nothing is
hardcoded inline in the rule table (plan decision #1).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RegimeConfig(BaseModel):
    """Tunable thresholds and windows for regime classification.

    Attributes:
        sma_period: Simple moving average window for the trend line
            (default 200 trading days).
        trend_window: Lookback (trading days) for the "3-month" trend
            measure (default 63 ≈ one quarter).
        trend_min_pct: Minimum fractional gain over ``trend_window`` to
            count as a "clearly positive" drift-up trend (default +5%).
        pullback_drop_pct: Maximum deviation below the 1-month high (as a
            negative fraction; default -10%) that flags a sharp drop /
            pullback.
        bear_drawdown_pct: Drawdown from the rolling peak at or above
            which price is classified bear regardless of other signals
            (default 15%).
        min_bars: Refuse-to-classify floor — fewer than this many bars
            means the SMA200 itself would be undefined (default =
            sma_period, enforced by the caller).
    """

    sma_period: int = Field(default=200, ge=2)
    trend_window: int = Field(default=63, ge=1)
    trend_min_pct: float = Field(default=0.05, description="Positive-trend threshold, fractional.")
    pullback_drop_pct: float = Field(
        default=-0.10, lt=0.0, description="Sharp-drop threshold off the 1m high; negative."
    )
    bear_drawdown_pct: float = Field(default=0.15, gt=0.0, description="Bear drawdown trigger.")

    @property
    def min_bars(self) -> int:
        """Smallest bar count for which every feature is defined."""
        return self.sma_period