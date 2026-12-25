"""Turtle Breakout Hybrid — Displacement-Oscillator Options Strategy.

Promoted from the sandbox notebook
``src/strategy/notebooks/turtle_rev_exploration.ipynb`` (validated
permutation test, v4 config; burst sleeve removed 2026-06-26). This
package provides:

- :mod:`src.strategy.turtle_rev.features` — vectorized oscillator feature
  builder (y, v, yo, σ_yo, breakout, ADX).
- :mod:`src.strategy.turtle_rev.backtest` — ``run_osc_backtest``, the
  MOC-managed options backtester walking 5m bars with breakout /
  hedge sleeves.

The notebook remains the research record; this package is the
productionization for live/paper-trading and validation.

Live-trading rule (AGENTS.md): any option pricing shown to the human for
a live decision must come from live Robinhood chain quotes via MCP — the
BS numbers here are backtest-internal only. No trade without explicit
per-trade approval.
"""

from src.strategy.turtle_rev.backtest import run_osc_backtest
from src.strategy.turtle_rev.features import (
    compute_adx,
    compute_oscillator_features,
)

__all__ = [
    "run_osc_backtest",
    "compute_adx",
    "compute_oscillator_features",
]
