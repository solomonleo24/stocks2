"""Log-price regression bands strategy with a trend gate.

Revision of :class:`~src.signals.regression_bands.RegressionBandsStrategy`
(targeting large/mega-cap stocks with strong balance sheets and a general
upward drift):

Model changes vs v1:
    - **Log-space regression.** OLS is fitted to ``log(close)`` instead of
      raw prices. The slope is the daily growth rate and the residual σ is
      scale-free, so band widths are stable across eras and comparable
      across tickers. Band levels are converted back to price space via
      ``exp(log_line ± k·σ)``.
    - **Trend gate.** If the fitted slope is negative, the stock is in
      structural decline — a below-band price is a falling knife, not a
      dislocation. With ``trend_gate=True`` (default):

        slope < 0            → SELL (blocks entry; forces full exit)
        price ≤ line − k1·σ  → BUY (if EMA gate passes)
        price ≥ line + k2·σ  → SELL
        otherwise            → HOLD

    - **EMA reclaim gate (v3).** With ``require_ema_reclaim=True``
      (default), a BUY additionally requires ``close > EMA(span)``, where
      the EMA is computed on window closes **through the prior bar only**
      (no lookahead). Rationale: buy statistical cheapness only after the
      acute crash has paused — the price must reclaim its short-term mean.

    - No lookahead: bands fitted on data through the prior period are
      applied to the current period only (same contract as v1).

This class is intentionally standalone (v1 is kept as the A/B control);
it does not subclass v1 because nearly every method changes.
"""

from __future__ import annotations

import math
from datetime import date as date_type
from datetime import datetime, timedelta

import numpy as np

from src.signals.base import Action, BaseStrategy, SetupSnapshot
from src.technical.dataclass import Technical

# Minimum number of observations required to fit meaningfully.
MIN_OBSERVATIONS = 30


class LogRegressionBandsStrategy(BaseStrategy):
    """Log-price standard-deviation channel with a slope trend gate.

    Args:
        window_years: Length of the regression window in calendar years.
        buy_below_sigma: BUY when price is at or below line − N·σ.
        sell_above_sigma: SELL when price is at or above line + N·σ.
        trend_gate: If True (default), a negative fitted slope emits SELL
            regardless of price (no entry + forced exit). Disable to
            reproduce v1-style band-only behavior.
        require_ema_reclaim: If True (default), BUY additionally requires
            the current price to be above the fitted EMA (crash-pause
            confirmation). Disable to reproduce v2 behavior.
        ema_span: EMA span for the reclaim gate (fixed at 10 by design;
            not a tuning knob).
        stop_below_sigma: Dynamic stop loss — when set (e.g. 4.0), a
            price at or below ``line − stop_below_sigma·σ`` emits
            ``Action.SELL_ALL`` (hard exit of the full position), taking
            precedence over every other signal. The stop is dynamic:
            the level moves with the refitted trendline and σ. Default
            ``None`` = no stop.
    """

    def __init__(
        self,
        window_years: float = 10.0,
        buy_below_sigma: float = 2.0,
        sell_above_sigma: float = 1.5,
        trend_gate: bool = True,
        require_ema_reclaim: bool = True,
        ema_span: int = 10,
        stop_below_sigma: float | None = None,
    ) -> None:
        self.window_years = window_years
        self.buy_below_sigma = buy_below_sigma
        self.sell_above_sigma = sell_above_sigma
        self.trend_gate = trend_gate
        self.require_ema_reclaim = require_ema_reclaim
        self.ema_span = ema_span
        self.stop_below_sigma = stop_below_sigma

        # Fitted state (populated by fit()).
        self._fitted = False
        self.dates: np.ndarray | None = None
        self.close: np.ndarray | None = None
        self.slope: float = 0.0          # daily log growth rate
        self.intercept: float = 0.0      # log-space intercept
        self.sigma: float = 0.0          # std of log residuals (scale-free)
        self.line: np.ndarray | None = None  # log-space regression line
        self.ema_latest: float = 0.0     # EMA of window closes at latest bar

    @property
    def strategy_id(self) -> str:
        """Return the strategy identifier.

        Returns:
            ``"log_regression_bands"``.
        """
        return "log_regression_bands"

    @property
    def required_lookback_years(self) -> float | None:
        """Calendar years of history needed before the first fit.

        The regression window is ``window_years`` of daily closes (the EMA
        gate needs only ``ema_span`` bars, far fewer). Returns ``None``
        when the window is unset.

        Returns:
            The regression window length in years.
        """
        return self.window_years or None

    def fit(self, technical: Technical) -> None:
        """Fit a log-price regression line and σ channel to windowed closes.

        Uses the last ``window_years`` of daily closes (calendar-based
        cutoff from the latest date). σ is the sample standard deviation
        (ddof=1) of the log-space residuals.

        Args:
            technical: Technical snapshot with raw close prices and dates.

        Raises:
            ValueError: If close/dates are missing, non-positive prices
                exist in the window, or the window holds fewer than
                MIN_OBSERVATIONS observations.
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
        if np.any(close <= 0):
            raise ValueError("Log regression requires strictly positive prices")

        # OLS on log prices: log(close) = slope * t + intercept.
        y = np.log(close)
        t = np.arange(len(close), dtype=float)
        slope, intercept = np.polyfit(t, y, deg=1)

        # Sample std of log residuals (ddof=1), matching v1 convention.
        residuals = y - (slope * t + intercept)
        sigma = float(np.std(residuals, ddof=1))

        self.dates = dates
        self.close = close
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.sigma = sigma
        self.line = slope * t + intercept  # log-space line
        self.ema_latest = self._ema(close)
        self._fitted = True

    def predict(self, price: float) -> Action:
        """Map a price to an action using the fitted channel and trend gate.

        Evaluation order:
            1. Dynamic stop: price ≤ line − stop_below_sigma·σ →
               SELL_ALL (hard exit; overrides everything, including the
               trend gate).
            2. Trend gate: negative slope → SELL (blocks entry, forces exit).
            3. price ≤ line − buy_below_sigma·σ → BUY, provided the EMA
               reclaim gate passes (price > EMA, when enabled); a blocked
               BUY degrades to HOLD (never SELL — cheapness is not danger).
            4. price ≥ line + sell_above_sigma·σ → SELL.
            5. Otherwise HOLD.

        Args:
            price: Current close price to evaluate.

        Returns:
            The recommended :class:`Action`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        self._require_fitted()

        if self.stop_below_sigma is not None and price <= self.stop_level:
            return Action.SELL_ALL
        if self.trend_gate and self.slope < 0:
            return Action.SELL
        if price <= self.lower_buy:
            if not self.require_ema_reclaim or price > self.ema_latest:
                return Action.BUY
            return Action.HOLD
        if price >= self.upper_sell:
            return Action.SELL
        return Action.HOLD

    # --- Fitted band levels (price space; properties guard unfitted use) ---

    @property
    def line_value(self) -> float:
        """Regression line value (price space) at the latest window date.

        Returns:
            ``exp(log_line_at_latest_date)`` as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return float(np.exp(self.line[-1]))

    @property
    def lower_buy(self) -> float:
        """BUY threshold: line − buy_below_sigma·σ (price space).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return float(np.exp(self.line[-1] - self.buy_below_sigma * self.sigma))

    @property
    def stop_level(self) -> float:
        """Stop threshold: line − stop_below_sigma·σ (price space).

        Returns:
            Stop level as float.

        Raises:
            RuntimeError: If not fitted or no stop is configured.
        """
        self._require_fitted()
        if self.stop_below_sigma is None:
            raise RuntimeError("No stop configured (stop_below_sigma is None)")
        return float(np.exp(self.line[-1] - self.stop_below_sigma * self.sigma))

    @property
    def upper_sell(self) -> float:
        """SELL threshold: line + sell_above_sigma·σ (price space).

        Returns:
            Band level as float.

        Raises:
            RuntimeError: If not fitted.
        """
        self._require_fitted()
        return float(np.exp(self.line[-1] + self.sell_above_sigma * self.sigma))

    def bands_snapshot(self) -> dict[str, float]:
        """Return fitted band levels as a flat dict.

        Band levels are in price space; ``sigma`` and ``slope`` are
        log-space (scale-free) quantities.

        Returns:
            Dict with keys: line, sigma, slope, lower_buy, upper_sell,
            ema. Empty if not fitted.
        """
        if not self._fitted:
            return {}
        return {
            "line": self.line_value,
            "sigma": self.sigma,
            "slope": self.slope,
            "lower_buy": self.lower_buy,
            "upper_sell": self.upper_sell,
            "ema": self.ema_latest,
        }

    def band_level(self, sigma_multiple: float) -> float | None:
        """Return the price level ``sigma_multiple``·σ above the line.

        Converts from the strategy's log space: ``exp(log_line + k·σ)``.

        Args:
            sigma_multiple: Multiple of σ above the regression line.

        Returns:
            Price level as float, or ``None`` if not yet fitted.
        """
        if not self._fitted:
            return None
        return float(np.exp(self.line[-1] + sigma_multiple * self.sigma))

    def snapshot(self, ticker: str, as_of_date: str, price: float) -> SetupSnapshot:
        """Quantify the fitted state at ``price`` for trade desk consumption.

        Reuses the already-fitted channel (no refit): z-score is the
        standardized distance from the regression line in σ units, EMA
        state compares ``price`` to the fitted EMA of window closes, and
        targets are +1σ/+2σ band levels above the line.

        Args:
            ticker: Stock ticker symbol.
            as_of_date: Evaluation date (YYYY-MM-DD).
            price: Current price to evaluate against fitted levels.

        Returns:
            :class:`SetupSnapshot` with action, z-score, σ, slope, EMA
            state, band levels, targets, and distance-to-trigger.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet, or the
                fit produced a degenerate σ (≤ 0).
        """
        self._require_fitted()
        if self.sigma <= 0:
            raise RuntimeError("Fitted σ is degenerate (≤ 0); cannot snapshot")
        if price <= 0:
            raise ValueError("snapshot price must be strictly positive")

        log_line = float(self.line[-1])
        z = (math.log(price) - log_line) / self.sigma
        ema_state = "above" if price > self.ema_latest else "below"
        targets = {
            "+1σ": float(np.exp(log_line + 1.0 * self.sigma)),
            "+2σ": float(np.exp(log_line + 2.0 * self.sigma)),
        }

        return SetupSnapshot(
            sensor_id=self.strategy_id,
            ticker=ticker.upper(),
            as_of_date=as_of_date,
            price=float(price),
            action=self.predict(price),
            z_score=float(z),
            sigma=self.sigma,
            slope=self.slope,
            ema_state=ema_state,
            line=self.line_value,
            lower_buy=self.lower_buy,
            upper_sell=self.upper_sell,
            targets=targets,
            distance_to_trigger_pct=float((price - self.lower_buy) / price),
        )

    # --- Internals ---

    @staticmethod
    def _ema(close: np.ndarray, span: int = 10) -> float:
        """Return the latest EMA value of a close-price series.

        Standard recursive EMA seeded with the first close
        (``alpha = 2 / (span + 1)``). Uses only the supplied series, so
        callers control the no-lookahead boundary.

        Args:
            close: Close prices (window closes through the prior bar).
            span: EMA span.

        Returns:
            The EMA value at the final observation.
        """
        if span <= 0 or len(close) == 0:
            return float(close[-1]) if len(close) else 0.0
        alpha = 2.0 / (span + 1)
        ema = float(close[0])
        for c in close[1:]:
            ema = alpha * float(c) + (1.0 - alpha) * ema
        return ema

    def _require_fitted(self) -> None:
        """Raise if the strategy has not been fitted.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if not self._fitted:
            raise RuntimeError(
                "LogRegressionBandsStrategy.fit() must be called before "
                "predicting or accessing fitted state"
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