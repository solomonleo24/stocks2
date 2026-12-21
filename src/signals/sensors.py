"""Sensor registry for the trade desk workflow.

Maps sensor id strings to strategy factories so the workflow can enable
N sensors by id without importing them directly. v1 registers
``log_regression_bands`` at the frozen v5 config; future indicators
(RSI, Bollinger, momentum) register here and the workflow is unchanged.

The frozen v5 config mirrors ``FROZEN_SPEC`` in ``scripts/step_common.py``
(see ``.agents/plans/backtest_strategy_findings.md`` §2). Keep the two in
sync; a shared frozen-config module is a planned cleanup.
"""

from __future__ import annotations

from typing import Callable

from src.signals.base import BaseStrategy
from src.signals.log_regression_bands import LogRegressionBandsStrategy

# Registry: sensor id → zero-arg factory (a fresh instance per get()).
_SENSORS: dict[str, Callable[[], BaseStrategy]] = {}


def register(sensor_id: str) -> Callable[[Callable[[], BaseStrategy]], Callable[[], BaseStrategy]]:
    """Decorator that registers a strategy factory under a sensor id.

    Args:
        sensor_id: Unique sensor identifier (e.g. ``"log_regression_bands"``).

    Returns:
        The decorated factory function (registered for later lookup).

    Raises:
        ValueError: If the sensor id is already registered.
    """

    def deco(factory: Callable[[], BaseStrategy]) -> Callable[[], BaseStrategy]:
        if sensor_id in _SENSORS:
            raise ValueError(f"Sensor id already registered: {sensor_id!r}")
        _SENSORS[sensor_id] = factory
        return factory

    return deco


@register("log_regression_bands")
def _bands_v5() -> BaseStrategy:
    """Build the log regression bands sensor at the frozen v5 config.

    Mirrors ``FROZEN_SPEC`` in ``scripts/step_common.py`` — do not tune
    here; the flow only tests these values.

    Returns:
        A fresh :class:`LogRegressionBandsStrategy` instance (unfitted).
    """
    return LogRegressionBandsStrategy(
        window_years=5.0,
        buy_below_sigma=2.5,
        sell_above_sigma=2.0,
        require_ema_reclaim=True,
        stop_below_sigma=None,
    )


# Sensors enabled by default for a trade desk run.
DEFAULT_SENSORS: list[str] = ["log_regression_bands"]


def get(sensor_id: str) -> BaseStrategy:
    """Return a fresh, unfitted instance of the named sensor.

    Args:
        sensor_id: Registered sensor identifier.

    Returns:
        A new strategy instance.

    Raises:
        KeyError: If the sensor id is not registered.
    """
    if sensor_id not in _SENSORS:
        raise KeyError(
            f"Unknown sensor {sensor_id!r}; registered: {sorted(_SENSORS)}"
        )
    return _SENSORS[sensor_id]()


def list_ids() -> list[str]:
    """Return all registered sensor ids, sorted.

    Returns:
        Sorted list of sensor id strings.
    """
    return sorted(_SENSORS)