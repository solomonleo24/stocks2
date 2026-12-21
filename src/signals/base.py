"""Base abstractions for trading signal strategies.

Defines the shared action vocabulary (:class:`Action`) and the
:class:`BaseStrategy` interface that every signal strategy implements.
Strategies split into two parts:

- **fit** — compute indicator state from a :class:`Technical` snapshot
  (e.g. regression line + std channel for regression bands).
- **predict** — map a price to an :class:`Action` using fitted state.

Position sizing / execution rules live in the backtester or agent layer,
not in strategies — strategies are pure signal generators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Protocol, runtime_checkable

from src.technical.dataclass import Technical


class Action(IntEnum):
    """Trading action vocabulary, encoded as signed integers.

    The signed encoding lets signals from multiple strategies be
    combined numerically (e.g. averaged, thresholded at zero) and
    serializes cleanly to JSON/SQLite.

    ``SELL_ALL`` (-2) is a hard exit: the execution layer closes the
    entire position at market, bypassing any partial take-profit ladder
    (used for stop-loss breaches, where holding even half is wrong).
    """

    BUY = 1
    HOLD = 0
    SELL = -1
    SELL_ALL = -2


@dataclass
class Signal:
    """A single strategy signal at one point in time.

    Attributes:
        ticker: Stock ticker symbol.
        date: Date of the signal (YYYY-MM-DD).
        price: Close price at signal time.
        action: The recommended action.
        bands: Snapshot of fitted band levels at signal time
            (strategy-specific keys, e.g. ``{"line": ..., "sigma": ...}``).
    """

    ticker: str
    date: str
    price: float
    action: Action
    bands: dict[str, float] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Abstract base class for trading signal strategies.

    Concrete strategies implement :meth:`fit` to compute indicator state
    from a :class:`Technical` snapshot (stored on ``self``) and
    :meth:`predict` to map a price to an :class:`Action`.
    """

    @property
    @abstractmethod
    def strategy_id(self) -> str:
        """Unique identifier for this strategy (e.g. ``"regression_bands"``).

        Returns:
            Strategy identifier string.
        """

    @property
    def required_lookback_years(self) -> float | None:
        """Minimum calendar years of history needed before the first fit.

        Validation harnesses use this to size the warmup that precedes a
        test window's day 0, so the strategy can fit from day 0 onward.
        Subclasses with a windowed indicator should override to return
        their window length; ``None`` (default) means "no declared
        requirement" and callers should fall back to their own default.

        Returns:
            Required lookback in calendar years, or None if undeclared.
        """
        return None

    @abstractmethod
    def fit(self, technical: Technical) -> None:
        """Compute indicator state from technical data.

        Stores fitted state on the instance (e.g. regression line,
        sigma, band levels) for use by :meth:`predict`.

        Args:
            technical: Technical snapshot whose raw data the strategy
                fits against.

        Raises:
            ValueError: If there is insufficient data to fit.
        """

    @abstractmethod
    def predict(self, price: float) -> Action:
        """Map a price to a trading action using fitted state.

        Args:
            price: Current price to evaluate against fitted levels.

        Returns:
            The recommended :class:`Action`.

        Raises:
            RuntimeError: If :meth:`fit` has not been called yet.
        """

    def bands_snapshot(self) -> dict[str, float]:
        """Return fitted band levels as a flat dict for logging/signals.

        Subclasses should override to expose their fitted levels.

        Returns:
            Dict of band-level name to value (empty by default).
        """
        return {}

    def band_level(self, sigma_multiple: float) -> float | None:
        """Return the price level N·σ above the fitted line, if known.

        Used by the backtest execution layer to place partial take-profit
        ladders without knowing the strategy's internal space (log vs
        price). Subclasses with a fitted line + σ should override.

        Args:
            sigma_multiple: Multiple of σ above the line (e.g. 1.5).

        Returns:
            Price level as float, or ``None`` if the strategy has no
            fitted line/σ (or has not been fitted yet).
        """
        return None

    def snapshot(self, ticker: str, as_of_date: str, price: float) -> "SetupSnapshot":
        """Return a quantified snapshot of the fitted sensor state.

        Unlike :meth:`predict` (which emits only an :class:`Action`), the
        snapshot carries the full fitted context the trade desk's quant
        node needs. Not abstract on :class:`BaseStrategy` so existing
        strategies keep working; sensors registered with the trade desk
        registry must override this.

        Args:
            ticker: Stock ticker symbol.
            as_of_date: Evaluation date (YYYY-MM-DD).
            price: Current price to evaluate against fitted levels.

        Returns:
            A :class:`SetupSnapshot` describing the fitted state.

        Raises:
            NotImplementedError: In this base class — subclasses that
                support trade desk consumption must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement snapshot(); "
            "it cannot be registered as a trade desk sensor."
        )


# ====================================================================
# Setup snapshots — quantified sensor state for the trade desk
# ====================================================================

@dataclass
class SetupSnapshot:
    """Quantified snapshot of a fitted sensor's state at one point in time.

    The verdict-quantification layer needs state, not just an IntEnum
    (see ``.agents/plans/trade_desk_agent_plan.md``, unit op #4). All
    levels are in price space; ``sigma`` and ``slope`` are the strategy's
    native (log-space) scale-free quantities.

    Attributes:
        sensor_id: Identifier of the sensor that produced this snapshot.
        ticker: Stock ticker symbol.
        as_of_date: Evaluation date (YYYY-MM-DD).
        price: Price evaluated against the fitted levels.
        action: The sensor's :class:`Action` for this price.
        z_score: Standardized distance from the fitted line, in σ units
            (``(log(price) − log_line) / sigma`` for log-space sensors).
        sigma: Residual standard deviation of the fitted channel.
        slope: Fitted trend slope (daily log growth for log-space sensors).
        ema_state: ``"above"`` or ``"below"`` — price vs the fitted EMA.
        line: Fitted regression line value (price space) at the latest date.
        lower_buy: BUY threshold band level (price space).
        upper_sell: SELL threshold band level (price space).
        targets: Upside target levels, e.g. ``{"+1σ": …, "+2σ": …}``.
        distance_to_trigger_pct: ``(price − lower_buy) / price`` — how far
            the price sits above (positive) or below (negative) the BUY
            trigger.
    """

    sensor_id: str
    ticker: str
    as_of_date: str
    price: float
    action: Action
    z_score: float
    sigma: float
    slope: float
    ema_state: str
    line: float
    lower_buy: float
    upper_sell: float
    targets: dict[str, float] = field(default_factory=dict)
    distance_to_trigger_pct: float = 0.0


@runtime_checkable
class SensorProtocol(Protocol):
    """Structural interface a sensor must satisfy for the trade desk.

    :class:`~src.signals.base.BaseStrategy` subclasses qualify once they
    implement a ``snapshot`` method. The registry in
    :mod:`src.signals.sensors` hands these to the workflow, so new
    indicators plug in without workflow changes.
    """

    @property
    def strategy_id(self) -> str: ...

    def fit(self, technical: Technical) -> None: ...

    def predict(self, price: float) -> Action: ...

    def snapshot(self, ticker: str, as_of_date: str, price: float) -> SetupSnapshot: ...


# ====================================================================
# Base rates — empirical probability inputs for the quant node
# ====================================================================

@dataclass
class BaseRateStats:
    """Empirical outcome statistics for a class of historical setups.

    Mined from the setup library (``setup_events`` in SQLite); never an
    LLM guess. When the sample is too small, ``status`` is
    ``"insufficient_data"`` and the numeric fields stay ``None`` — the
    quant node then emits ``ev=None`` with a caveat instead of
    fabricating confidence.

    Attributes:
        status: ``"ok"`` when the lookup has enough samples, else
            ``"insufficient_data"``.
        n: Number of matched historical setup events.
        p_target: P(target reached within horizon), 0-1.
        horizon_days: Outcome-scoring horizon the stats were measured at.
        median_mfe_pct: Median max favorable excursion (%).
        median_mae_pct: Median max adverse excursion (%).
    """

    status: str
    n: int = 0
    p_target: Optional[float] = None
    horizon_days: Optional[int] = None
    median_mfe_pct: Optional[float] = None
    median_mae_pct: Optional[float] = None


class BaseRateProvider(Protocol):
    """Lookup interface for empirical base rates over setup features.

    v1 ships :class:`StaticPriorsProvider` (always ``insufficient_data``)
    until the setup library is mined; the mining-backed provider drops in
    here with zero workflow changes.
    """

    def query(self, features: dict) -> BaseRateStats:
        """Look up base rates for a snapshot's feature vector.

        Args:
            features: Feature dict describing the setup (e.g. z-score
                bucket, slope sign, realized vol).

        Returns:
            :class:`BaseRateStats` for the matched setup class.
        """
        ...


class StaticPriorsProvider:
    """Placeholder provider: always reports ``insufficient_data``.

    The setup library (``setup_events``) has not been mined yet, so no
    empirical base rates exist. Per the trade desk plan, base rates are
    never an LLM guess and optimistic priors would fabricate confidence —
    this provider honestly reports that quantification is unavailable.
    """

    def query(self, features: dict) -> BaseRateStats:
        """Return an ``insufficient_data`` result.

        Args:
            features: Feature dict (ignored by this placeholder).

        Returns:
            :class:`BaseRateStats` with ``status="insufficient_data"``.
        """
        return BaseRateStats(status="insufficient_data", n=0)