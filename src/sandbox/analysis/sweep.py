"""Parameter sweeps: tune on one period, test on a held-out one, stress.

Workflow per the acceptance spec:

1. Split the date range into a tune period and a held-out period.
2. Run the parameter grid on the tune period; pick the best by a chosen
   metric (default Sharpe).
3. Run the winner on the held-out period.
4. Stress: rerun the winner with higher and lower volatility and wider
   spreads to check the result isn't an artifact of the vol premium or
   the spread model.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date as date_type
from typing import Any, Callable, Sequence

from src.sandbox.analysis.metrics import Metrics, compute_metrics
from src.sandbox.engine.harness import Result, SandboxConfig, run_sandbox
from src.sandbox.pricing.vol import RealizedVolModel, VixModel

# Factory: params dict -> strategy instance.
StrategyFactory = Callable[[dict[str, Any]], Any]
# Config factory: (start, end) -> SandboxConfig.
ConfigFactory = Callable[[date_type, date_type], SandboxConfig]


@dataclass
class SweepRow:
    """One grid point's outcome.

    Attributes:
        params: The parameter combination.
        period: ``"tune"`` or ``"holdout"`` or a stress label.
        metrics: Computed metrics (or None when the run failed).
        error: Failure message when the run raised.
    """

    params: dict[str, Any]
    period: str
    metrics: Metrics | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        """Serializable snapshot."""
        return {
            "params": self.params,
            "period": self.period,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "error": self.error,
        }


@dataclass
class SweepResult:
    """Full sweep outcome.

    Attributes:
        rows: Every grid-point / period row.
        best_params: Winning tune-period parameters.
        best_metric: The tune metric used to pick the winner.
    """

    rows: list[SweepRow] = field(default_factory=list)
    best_params: dict[str, Any] | None = None
    best_metric: float | None = None

    def to_dict(self) -> dict:
        """Serializable snapshot."""
        return {
            "best_params": self.best_params,
            "best_metric": self.best_metric,
            "rows": [r.to_dict() for r in self.rows],
        }


def _split_period(start: date_type, end: date_type, tune_fraction: float) -> tuple[tuple[date_type, date_type], tuple[date_type, date_type]]:
    """Split ``[start, end]`` into tune and holdout sub-ranges."""
    span = (end - start).days
    split = start.fromordinal(start.toordinal() + int(span * tune_fraction))
    return (start, split), (split, end)


def _metric_value(metrics: Metrics | None, key: str) -> float:
    """Extract a sortable metric value (0.0 when missing)."""
    if metrics is None:
        return float("-inf")
    return getattr(metrics, key, 0.0)


def run_sweep(
    strategy_factory: StrategyFactory,
    config_factory: ConfigFactory,
    param_grid: dict[str, Sequence[Any]],
    start: date_type,
    end: date_type,
    *,
    tune_fraction: float = 0.6,
    rank_by: str = "sharpe",
    stress: bool = True,
) -> SweepResult:
    """Run the tune/hold-out sweep with optional stress reruns.

    Args:
        strategy_factory: Builds a strategy from a params dict.
        config_factory: Builds a SandboxConfig for a date range (the
            caller closes over symbol and cash).
        param_grid: Parameter name → values (cartesian product).
        start: First date of the full range.
        end: Last date of the full range.
        tune_fraction: Fraction of the range used for tuning.
        rank_by: Metric name used to rank tune runs.
        stress: When True, rerun the winner with vol premium ×0.75/×1.25
            and spread multiplier 2.0 on the tune period.

    Returns:
        A :class:`SweepResult`.
    """
    sweep = SweepResult()
    keys = list(param_grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*(param_grid[k] for k in keys))]

    (tune_start, tune_end), (hold_start, hold_end) = _split_period(start, end, tune_fraction)

    # 1-2. Tune period grid.
    best: SweepRow | None = None
    for params in combos:
        config = config_factory(tune_start, tune_end)
        try:
            result = run_sandbox(config, strategy_factory(params))
            metrics = compute_metrics(result, _market_of(config), config.initial_cash)
        except Exception as exc:  # noqa: BLE001 — sweeps record failures
            metrics = None
            sweep.rows.append(SweepRow(params, "tune", error=str(exc)))
            continue
        row = SweepRow(params, "tune", metrics=metrics)
        sweep.rows.append(row)
        if best is None or _metric_value(metrics, rank_by) > _metric_value(best.metrics, rank_by):
            best = row
    if best is None:
        return sweep
    sweep.best_params = best.params
    sweep.best_metric = _metric_value(best.metrics, rank_by)

    # 3. Held-out period.
    hold_config = config_factory(hold_start, hold_end)
    try:
        result = run_sandbox(hold_config, strategy_factory(best.params))
        sweep.rows.append(
            SweepRow(best.params, "holdout", metrics=compute_metrics(result, _market_of(hold_config), hold_config.initial_cash))
        )
    except Exception as exc:  # noqa: BLE001
        sweep.rows.append(SweepRow(best.params, "holdout", error=str(exc)))

    # 4. Stress reruns on the tune period.
    if stress:
        stress_configs = {
            "vol_low": lambda c: _with_vol(c, 0.75),
            "vol_high": lambda c: _with_vol(c, 1.25),
            "wide_spread": lambda c: _with_spread(c, 2.0),
        }
        for label, transform in stress_configs.items():
            config = transform(config_factory(tune_start, tune_end))
            try:
                result = run_sandbox(config, strategy_factory(best.params))
                sweep.rows.append(
                    SweepRow(best.params, label, metrics=compute_metrics(result, _market_of(config), config.initial_cash))
                )
            except Exception as exc:  # noqa: BLE001
                sweep.rows.append(SweepRow(best.params, label, error=str(exc)))
    return sweep


def _market_of(config: SandboxConfig):
    """Return the config's market data, loading (cached) when absent."""
    if config.market is not None:
        return config.market
    from src.sandbox.data.market import MarketData

    return MarketData.load(config.symbol, config.start, config.end)


def _with_vol(config: SandboxConfig, factor: float) -> SandboxConfig:
    """Return a config whose vol model premium is scaled by ``factor``."""
    import copy

    new = copy.copy(config)
    vol = config.vol_model
    if vol is None:
        vol = RealizedVolModel()
    if isinstance(vol, (RealizedVolModel, VixModel)):
        vol = copy.copy(vol)
        vol.premium *= factor
    new.vol_model = vol
    return new


def _with_spread(config: SandboxConfig, multiplier: float) -> SandboxConfig:
    """Return a config with a wider spread model."""
    import copy

    new = copy.copy(config)
    new.spread_multiplier = multiplier
    return new