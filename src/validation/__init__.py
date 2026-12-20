"""Strategy validation — permutation testing and out-of-sample generalization.

Public surface:

- :mod:`src.validation.permutation` — block-bootstrap nulls, synthetic
  OHLC, profit-factor metrics, parallel null batches, permutation p-values.
- :mod:`src.validation.annual` — window permutation protocol (real warmup
  into day 0 + bootstrap window), general window and calendar-year APIs.
- :mod:`src.validation.forward` — frozen-config out-of-sample validation
  run and the pre-registered generalization verdict.
- :mod:`src.validation.report` — CSV/console artifact assembly.

See ``.agents/plans/strategy_validation_plan.md`` for the design.
"""

from src.validation.annual import (
    LOOKBACK_YEARS,
    AnnualPermutationResult,
    WindowPermutationResult,
    WindowPathResult,
    YearMetrics,
    build_permutation_frame,
    observed_frame,
    observed_window_frame,
    pool_returns,
    pool_returns_before,
    resolve_lookback_years,
    run_annual_permutation,
    run_observed_window,
    run_observed_year,
    run_window_permutation,
    warmup_frame,
    warmup_window,
    window_bounds,
    window_metrics,
    year_bounds,
    year_metrics,
)
from src.validation.forward import (
    DEFAULT_EVAL_START,
    GeneralizationVerdict,
    PooledValidation,
    ValidationReport,
    generalization_verdict,
    validation_run,
)
from src.validation.permutation import (
    PF_CAP,
    NullDistribution,
    NullPathResult,
    ObservedMetrics,
    StrategySpec,
    TradeMetrics,
    aggregate_null,
    block_bootstrap_paths,
    log_returns,
    permutation_pvalue,
    prices_from_returns,
    profit_factor,
    run_null_batch,
    run_observed,
    synthesize_ohlcv,
    trade_metrics,
)
from src.validation.report import (
    null_rows,
    observed_rows,
    print_verdict,
    validation_rows,
    verdict_rows,
    write_results,
)

__all__ = [
    "LOOKBACK_YEARS",
    "DEFAULT_EVAL_START",
    "AnnualPermutationResult",
    "WindowPermutationResult",
    "WindowPathResult",
    "YearMetrics",
    "build_permutation_frame",
    "observed_frame",
    "observed_window_frame",
    "pool_returns",
    "pool_returns_before",
    "resolve_lookback_years",
    "run_annual_permutation",
    "run_observed_window",
    "run_observed_year",
    "run_window_permutation",
    "warmup_frame",
    "warmup_window",
    "window_bounds",
    "window_metrics",
    "year_bounds",
    "year_metrics",
    "GeneralizationVerdict",
    "NullDistribution",
    "NullPathResult",
    "ObservedMetrics",
    "PF_CAP",
    "PooledValidation",
    "StrategySpec",
    "TradeMetrics",
    "ValidationReport",
    "aggregate_null",
    "block_bootstrap_paths",
    "generalization_verdict",
    "log_returns",
    "null_rows",
    "observed_rows",
    "permutation_pvalue",
    "prices_from_returns",
    "print_verdict",
    "profit_factor",
    "run_null_batch",
    "run_observed",
    "synthesize_ohlcv",
    "trade_metrics",
    "validation_run",
    "validation_rows",
    "verdict_rows",
    "write_results",
]