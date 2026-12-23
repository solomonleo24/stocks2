"""ETF regime strategy — the core equity sleeve signal.

A :class:`~src.signals.base.BaseStrategy` subclass compatible with the
walk-forward engine (:func:`src.backtest.engine.run_backtest`) and the
step1–step4 validation flow. Emits:

    slope < 0 (trend gate)          → SELL  (structural decline)
    z <= -buy_below_z (-1.5σ default) → BUY   (dip touch; the engine's
                                                add-on merge + sizing
                                                produces the staged
                                                deployment)
    otherwise                       → HOLD

Per the regime table (``.agents/plans/etf_regime_plan.md``), the core
share sleeve is held through every regime — SELL fires only on the
trend gate. IBS-exhaustion gating and the 30/70 dip-cash staging live
one layer up (the options backtester and the live planner), because
``predict()`` sees only a price and the equity engine's ``Technical``
carries no High/Low.
"""

from __future__ import annotations

import numpy as np

from src.signals.base import Action, BaseStrategy
from src.strategy.etf_regime.regime import RegimeEngine
from src.technical.dataclass import Technical


class EtfRegimeStrategy(BaseStrategy):
    """Core-sleeve signal driven by the residual-sigma regime z.

    Args:
        window_years: Regression window length in calendar years
            (default 5).
        buy_below_z: BUY when z <= -buy_below_z (default 1.5, i.e.
            the -1.5σ dip touch).
        trend_gate: If True (default), a negative fitted slope emits
            SELL regardless of z (no entry + forced exit).
    """

    def __init__(
        self,
        window_years: float = 5.0,
        buy_below_z: float = 1.5,
        trend_gate: bool = True,
    ) -> None:
        self.window_years = window_years
        self.buy_below_z = buy_below_z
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
            ``"etf_regime"``.
        """
        return "etf_regime"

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

        Args:
            price: Current price to evaluate.

        Returns:
            The recommended :class:`Action`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """
        if not self.engine._fitted:
            raise RuntimeError(
                "EtfRegimeStrategy.fit() must be called before predicting"
            )
        if self.trend_gate and self.engine.slope < 0:
            return Action.SELL
        if self.engine.z(price) <= -self.buy_below_z:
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
            Dict with line, sigma, slope, lower_buy, upper_sell, ema
            (ema = line; no EMA gate in this strategy) — empty if not
            fitted.
        """
        if not self.engine._fitted:
            return {}
        line = self.engine.line_value
        return {
            "line": line,
            "sigma": self.engine.sigma,
            "slope": self.engine.slope,
            "lower_buy": line * float(np.exp(-self.buy_below_z * self.engine.sigma)),
            "upper_sell": line * float(np.exp(1.5 * self.engine.sigma)),
            "ema": line,
        }