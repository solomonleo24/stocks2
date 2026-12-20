"""Regression bands strategy.

Fits a linear regression to 10 years of close prices and builds a
standard-deviation channel around it. The signal logic treats the
channel as a valuation gauge: prices far below the line are considered
undervalued (BUY), prices far above it overvalued (SELL).

Band definition (matches the Pine Script "Standard Deviation Channel"
indicator):
    - sigma is the std of **regression residuals** (dispersion of closes
      around the fitted trend line), computed with a ``length - 1``
      denominator (sample std, ddof=1), mirroring the Pine implementation's
      ``stdDev = sqrt(stdDevAcc / (length - 1))``.
    - No lookahead: bands fitted on data through the prior period are
      applied to the current period only.
    - Bands: line − 3σ, line − 2σ, line + 1.5σ, line + 2σ.
    - Execution rules (this version):
        price ≤ line − 2σ  → BUY
        price ≥ line + 1.5σ → SELL
        otherwise           → HOLD
    - The −3σ and +2σ bands are computed and stored but are plot-only;
      no execution rules are attached to them yet.
"""

from __future__ import annotations

from datetime import date as date_type
from datetime import datetime, timedelta

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.technical.dataclass import Technical

# Minimum number of observations required to fit meaningfully.
MIN_OBSERVATIONS = 30


class RegressionBandsStrategy(BaseStrategy):
    """Linear-regression channel strategy for large, established stocks.

    Args:
        window_years: Length of the regression window in calendar years.
        buy_below_sigma: Buy when price is at or below line − N·σ.
        sell_above_sigma: Sell when price is at or above line + N·σ.
        sell_fraction: Fraction of the position to sell on a SELL signal.
            The backtester reads this as its sizing hint; the strategy
            itself only emits signals.
    """

    def __init__(
        self,
        window_years: float = 10.0,
        buy_below_sigma: float = 2.0,
        sell_above_sigma: float = 1.5,
        sell_fraction: float = 0.25,
    ) -> None:
        self.window_years = window_years
        self.buy_below_sigma = buy_below_sigma
        self.sell_above_sigma = sell_above_sigma
        self.sell_fraction = sell_fraction

        # Fitted state (populated by fit())
        self._fitted = False
        self.dates: np.ndarray | None = None
        self.close: np.ndarray | None = None
        self.slope: float = 0.0
        self.intercept: float = 0.0
        self.sigma: float = 0.0
        self.line: np.ndarray | None = None  # regression line over the window

    @property
    def strategy_id(self) -> str:
        """Return the strategy identifier.

        Returns:
            ``"regression_bands"``.
        """
        return "regression_bands"

    def fit(self, technical: Technical) -> None:
        """Fit the regression line and std channel to windowed closes.

        Uses the last ``window_years`` of daily closes (calendar-based
        cutoff from the latest date). Stores the line, sigma, and band
        levels evaluated at the latest date in the window.

        Args:
            technical: Technical snapshot with raw close prices and dates.

        Raises:
            ValueError: If close/dates are missing or the window contains
                fewer than MIN_OBSERVATIONS observations.
        """
        raw = technical.raw
        if raw.close is None or raw.dates is None or len(raw.close) == 0:
            raise ValueError("Technical snapshot has no close price data")

        dates = np.asarray(raw.dates)
        close = np.asarray(raw.close, dtype=float)
        if len(close) != len(dates):
            raise ValueError("Mismatched dates/close lengths in Technical snapshot")

        # Calendar-based window cutoff from the latest date.
        latest = self._parse_date(str(dates[-1]))
        cutoff = latest - timedelta(days=365.25 * self.window_years)
        mask = np.array([self._parse_date(str(d)) >= cutoff for d in dates])
        dates = dates[mask]
        close = close[mask]

        if len(close) < MIN_OBSERVATIONS:
            raise ValueError(
                f"Insufficient data for fit: {len(close)} observations "
                f"in {self.window_years}-year window (need ≥ {MIN_OBSERVATIONS})"
            )

        # Linear regression: y = slope * t + intercept, t = day index in window.
        t = np.arange(len(close), dtype=float)
        slope, intercept = np.polyfit(t, close, deg=1)

        # Std of regression residuals with a (n - 1) denominator
        # (sample std, ddof=1) — mirrors the Pine Script Std Dev Channel's
        # `sqrt(stdDevAcc / (length - 1))`.
        residuals = close - (slope * t + intercept)
        sigma = float(np.sqrt(np.sum(residuals**2) / (len(residuals) - 1)))

        # Band levels evaluated at the latest point of the window.
        latest_line = float(slope * t[-1] + intercept)

        self.dates = dates
        self.close = close
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.sigma = sigma
        self.line = slope * t + intercept
        self._latest_line = latest_line
        self._fitted = True

    def predict(self, price: float) -> Action:
        """Map a price to an action using the fitted channel.

        Args:
            price: Current close price to evaluate.

        Returns:
            :class:`Action.BUY` if price ≤ line − buy_below_sigma·σ,
            :class:`Action.SELL` if price ≥ line + sell_above_sigma·σ,
            otherwise :class:`Action.HOLD`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        if not self._fitted:
            raise RuntimeError("RegressionBandsStrategy.fit() must be called before predict()")

        if price <= self.lower_2s:
            return Action.BUY
        if price >= self.upper_15s:
            return Action.SELL
        return Action.HOLD

    # --- Fitted band levels (properties guard against unfitted use) ---

    @property
    def line_value(self) -> float:
        """Regression line value at the latest date in the fitted window.

        Returns:
            Line value as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return self._latest_line

    @property
    def lower_3s(self) -> float:
        """Lower band at −3σ below the line (plot-only, no execution rule).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return self._latest_line - 3.0 * self.sigma

    @property
    def lower_2s(self) -> float:
        """Lower band at −2σ below the line (BUY threshold).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return self._latest_line - self.buy_below_sigma * self.sigma

    @property
    def upper_15s(self) -> float:
        """Upper band at +1.5σ above the line (SELL threshold).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return self._latest_line + self.sell_above_sigma * self.sigma

    @property
    def upper_2s(self) -> float:
        """Upper band at +2σ above the line (plot-only, no execution rule).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return self._latest_line + 2.0 * self.sigma

    def bands_snapshot(self) -> dict[str, float]:
        """Return fitted band levels as a flat dict.

        Returns:
            Dict with keys: line, sigma, lower_3s, lower_2s,
            upper_15s, upper_2s. Empty if not fitted.
        """
        if not self._fitted:
            return {}
        return {
            "line": self.line_value,
            "sigma": self.sigma,
            "lower_3s": self.lower_3s,
            "lower_2s": self.lower_2s,
            "upper_15s": self.upper_15s,
            "upper_2s": self.upper_2s,
        }

    # --- Internals ---

    def _require_fitted(self) -> None:
        """Raise if the strategy has not been fitted.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if not self._fitted:
            raise RuntimeError(
                "RegressionBandsStrategy.fit() must be called before accessing fitted state"
            )

    @staticmethod
    def _parse_date(value: str) -> date_type:
        """Parse a YYYY-MM-DD date string.

        Args:
            value: Date string.

        Returns:
            A datetime.date.
        """
        return datetime.strptime(value, "%Y-%m-%d").date()