"""Regime engine: 5y log-regression fit and regime classification.

The regime z-score is the standardized log-distance between the current
price and the fitted long-range regression line, in units of the
**regression residual sigma** — deliberately NOT implied or realized
volatility (design decision, ``.agents/plans/etf_regime_plan.md`` #1).
IV and RV feed option pricing and strike selection downstream; the
regime classification itself is purely price-history based.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as date_type
from datetime import datetime, timedelta
from enum import Enum

import numpy as np

# Minimum observations for a meaningful regression fit.
MIN_OBSERVATIONS = 30


class Regime(str, Enum):
    """Market regimes keyed to the residual-sigma z-score.

    Boundaries (defaults, tunable on :class:`RegimeEngine`):
        EXTENDED:             z >= +1.5
        NORMAL:               -1.0 < z < +1.5
        TIER1_DIP:            -2.0 < z <= -1.5
        EXTREME_DISLOCATION:  z <= -2.0
    """

    EXTENDED = "extended"
    NORMAL = "normal"
    TIER1_DIP = "tier1_dip"
    EXTREME_DISLOCATION = "extreme_dislocation"


@dataclass
class RegimeState:
    """Immutable snapshot of the fitted regime at one price.

    Attributes:
        price: Price evaluated against the fitted bands.
        z: Standardized log-distance from the regression line
           (``(log(price) - log_line) / sigma``).
        regime: Classified :class:`Regime`.
        line: Regression line value (price space) at the latest date.
        sigma: Residual std of log prices (scale-free, daily units).
        slope: Daily log growth rate of the fitted line.
        bands: Price-space band levels keyed by sigma multiple,
           e.g. ``{"+1.5": …, "-1.5": …, "-2.0": …, "-2.5": …}``.
    """

    price: float
    z: float
    regime: Regime
    line: float
    sigma: float
    slope: float
    bands: dict[str, float]


class RegimeEngine:
    """Log-price regression channel + regime classifier.

    Fits OLS to ``log(close)`` over a calendar window (default 5 years),
    with sigma the sample std (ddof=1) of the log residuals. Band levels
    convert back to price space via ``exp(line + k·sigma)``.

    Args:
        window_years: Regression window length in calendar years.
        extended_z: z threshold for the EXTENDED regime (upper).
        normal_lo_z: Lower bound of the NORMAL regime.
        tier1_z: z threshold separating TIER1_DIP from
            EXTREME_DISLOCATION.
    """

    def __init__(
        self,
        window_years: float = 5.0,
        extended_z: float = 1.5,
        normal_lo_z: float = -1.0,
        tier1_z: float = -2.0,
    ) -> None:
        self.window_years = window_years
        self.extended_z = extended_z
        self.normal_lo_z = normal_lo_z
        self.tier1_z = tier1_z

        self._fitted = False
        self.dates: np.ndarray | None = None
        self.slope: float = 0.0
        self.intercept: float = 0.0
        self.sigma: float = 0.0
        self._log_line_last: float = 0.0

    def fit(self, dates: np.ndarray, close: np.ndarray) -> None:
        """Fit the log-price regression on a calendar window.

        Args:
            dates: Date strings (YYYY-MM-DD), aligned with ``close``.
            close: Close prices, strictly positive.

        Raises:
            ValueError: If dates/close are missing or mismatched, the
                window holds fewer than MIN_OBSERVATIONS observations,
                or any price is non-positive.
        """
        if close is None or len(close) == 0 or dates is None or len(dates) == 0:
            raise ValueError("RegimeEngine.fit requires dates and close data")
        dates = np.asarray(dates)
        close = np.asarray(close, dtype=float)
        if len(close) != len(dates):
            raise ValueError("Mismatched dates/close lengths")

        latest = _parse_date(str(dates[-1]))
        cutoff = latest - timedelta(days=365.25 * self.window_years)
        mask = np.array([_parse_date(str(d)) >= cutoff for d in dates])
        dates_w = dates[mask]
        close_w = close[mask]

        if len(close_w) < MIN_OBSERVATIONS:
            raise ValueError(
                f"Insufficient data for regime fit: {len(close_w)} observations "
                f"in {self.window_years}-year window (need >= {MIN_OBSERVATIONS})"
            )
        if np.any(close_w <= 0):
            raise ValueError("Log regression requires strictly positive prices")

        y = np.log(close_w)
        t = np.arange(len(close_w), dtype=float)
        slope, intercept = np.polyfit(t, y, deg=1)
        residuals = y - (slope * t + intercept)

        self.dates = dates_w
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.sigma = float(np.std(residuals, ddof=1))
        self._log_line_last = float(slope * t[-1] + intercept)
        self._fitted = True

    # --- Fitted state ---------------------------------------------------

    def _require_fitted(self) -> None:
        """Raise RuntimeError if not fitted.

        Raises:
            RuntimeError: If :meth:`fit` has not been called.
        """
        if not self._fitted:
            raise RuntimeError("RegimeEngine.fit() must be called first")

    @property
    def line_value(self) -> float:
        """Regression line value (price space) at the latest window date.

        Returns:
            ``exp(log_line_at_latest_date)`` as float.
        """
        self._require_fitted()
        return float(np.exp(self._log_line_last))

    def band_level(self, sigma_multiple: float) -> float:
        """Price-space band level ``exp(log_line + k·sigma)``.

        Args:
            sigma_multiple: Multiple of sigma from the regression line
                (negative below the line).

        Returns:
            Band level as float.
        """
        self._require_fitted()
        return float(np.exp(self._log_line_last + sigma_multiple * self.sigma))

    def z(self, price: float) -> float:
        """Standardized log-distance of ``price`` from the fitted line.

        Args:
            price: Price to evaluate (strictly positive).

        Returns:
            z-score in residual-sigma units.

        Raises:
            ValueError: If price is non-positive.
        """
        self._require_fitted()
        if price <= 0:
            raise ValueError("price must be strictly positive")
        if self.sigma <= 0:
            raise RuntimeError("Fitted sigma is degenerate (<= 0)")
        return (float(np.log(price)) - self._log_line_last) / self.sigma

    def classify(self, z: float) -> Regime:
        """Map a z-score to a :class:`Regime`.

        Args:
            z: Residual-sigma z-score.

        Returns:
            The regime whose interval contains z.
        """
        if z >= self.extended_z:
            return Regime.EXTENDED
        if z <= self.tier1_z:
            return Regime.EXTREME_DISLOCATION
        if z > self.normal_lo_z:
            return Regime.NORMAL
        return Regime.TIER1_DIP

    def state(self, price: float) -> RegimeState:
        """Full fitted regime state at ``price``.

        Args:
            price: Price to evaluate.

        Returns:
            :class:`RegimeState` with z, regime, line, sigma, slope,
            and price-space bands at +1.5/-1.5/-2.0/-2.5 sigma.
        """
        z = self.z(price)
        return RegimeState(
            price=float(price),
            z=float(z),
            regime=self.classify(z),
            line=self.line_value,
            sigma=self.sigma,
            slope=self.slope,
            bands={
                "+1.5": self.band_level(1.5),
                "-1.5": self.band_level(-1.5),
                "-2.0": self.band_level(-2.0),
                "-2.5": self.band_level(-2.5),
            },
        )


def _parse_date(value: str) -> date_type:
    """Parse a YYYY-MM-DD date string.

    Args:
        value: Date string.

    Returns:
        A datetime.date.
    """
    return datetime.strptime(value, "%Y-%m-%d").date()