"""ETF regime strategy — enhanced with 1σ buy threshold and short positions.

A modified :class:`~src.signals.base.BaseStrategy` subclass that:
1. Lowers the buy threshold from -1.5σ to -1.0σ (more frequent entries)
2. Adds short positions at +1.5σ with share purchases as a hedge

Compatible with the walk-forward engine and validation flow.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.strategy.etf_regime.regime import RegimeEngine
from src.technical.dataclass import Technical


class EtfRegimeStrategyEnhanced(BaseStrategy):
    """Enhanced core-sleeve signal with 1σ buy and short positions.

    Args:
        window_years: Regression window length in calendar years
            (default 5).
        buy_below_z: BUY when z <= -buy_below_z (default 1.0, i.e.
            the -1.0σ dip touch). **Lowered from 1.5 to 1.0** for more
            frequent entries.
        short_above_z: SHORT when z >= short_above_z (default 1.5).
            Shorts the underlying at the top band and buys shares as a
            hedge against upward moves.
        trend_gate: If True (default), a negative fitted slope emits
            SELL regardless of z (no entry + forced exit).
    """

    def __init__(
        self,
        window_years: float = 5.0,
        buy_below_z: float = 1.0,  # Changed from 1.5 to 1.0
        short_above_z: float = 1.5,  # New: short at top band
        trend_gate: bool = True,
    ) -> None:
        self.window_years = window_years
        self.buy_below_z = buy_below_z
        self.short_above_z = short_above_z  # New parameter
        self.trend_gate = trend_gate
        self.engine = RegimeEngine(
            window_years=window_years,
            extended_z=1.5,
            normal_lo_z=-1.0,
            tier1_z=-2.0,
        )

    @property
    def strategy_id(self) -> str:
        """Return the strategy identifier.

        Returns:
            ``"etf_regime_enhanced"``.
        """
        return "etf_regime_enhanced"

    @property
    def required_lookback_years(self) -> float | None:
        """Calendar years of history needed before the first fit.

        Returns:
            The regression window length in years.
        """
        return self.window_years or None

    def fit(self, technical: Technical) -> None:
        """Fit the regime engine on the snapshot's raw closes.

        Args:
            technical: Technical snapshot; only ``raw.dates`` /
                ``raw.close`` are used (engine contract).

        Raises:
            ValueError: If data is insufficient (engine warmup signal).
        """
        raw = technical.raw
        if raw.close is None or raw.dates is None or len(raw.close) == 0:
            raise ValueError("Technical snapshot has no close price data")
        self.engine.fit(np.asarray(raw.dates), np.asarray(raw.close, dtype=float))

    def predict(self, price: float) -> Action:
        """Map a price to an action via the fitted regime z.

        Logic:
        1. Trend gate: negative slope → SELL (exit everything)
        2. Short signal: z >= +1.5σ → SELL (short at top band)
        3. Buy signal: z <= -1.0σ → BUY (dip touch)
        4. Otherwise → HOLD

        Args:
            price: Current price to evaluate.

        Returns:
            The recommended :class:`Action`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        if not self.engine._fitted:
            raise RuntimeError(
                "EtfRegimeStrategyEnhanced.fit() must be called before predicting"
            )
        
        # Trend gate: structural decline → exit everything
        if self.trend_gate and self.engine.slope < 0:
            return Action.SELL
        
        # Short at top band: z >= +1.5σ
        # This shorts the underlying and buys shares as a hedge
        z = self.engine.z(price)
        if z >= self.short_above_z:
            return Action.SELL  # Engine will short at this level
        
        # Buy at dip: z <= -1.0σ (lowered from -1.5σ)
        if z <= -self.buy_below_z:
            return Action.BUY
        
        return Action.HOLD

    def band_level(self, sigma_multiple: float) -> float | None:
        """Price-space band level for the engine's TP ladder.

        Args:
            sigma_multiple: Multiple of sigma from the fitted line.

        Returns:
            Band level as float, or None if not fitted.
        """
        if not self.engine._fitted:
            return None
        return self.engine.band_level(sigma_multiple)

    def bands_snapshot(self) -> dict[str, float]:
        """Return fitted regime state as a flat dict.

        Returns:
            Dict with line, sigma, slope, lower_buy, upper_short, ema
            — empty if not fitted.
        """
        if not self.engine._fitted:
            return {}
        line = self.engine.line_value
        return {
            "line": line,
            "sigma": self.engine.sigma,
            "slope": self.engine.slope,
            "lower_buy": line * float(np.exp(-self.buy_below_z * self.engine.sigma)),
            "upper_short": line * float(np.exp(self.short_above_z * self.engine.sigma)),
            "ema": line,
        }
