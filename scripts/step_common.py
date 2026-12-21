#!/usr/bin/env python
"""Shared config + helpers for the 4-step validation flow.

The flow (one script per step, human check-in between steps):

1. ``step1_train_backtest.py``    — observed backtest, 2007–2024 train era.
2. ``step2_annual_permutation.py`` — permutation test of a target year
   (real warmup into day 0 + block-bootstrap year).
3. ``step3_oos_validation.py``    — frozen-config out-of-sample run,
   2025 → present, with the pre-registered generalization verdict.
4. ``step4_oos_permutation.py``   — same permutation protocol as step 2
   applied to the 2025 → present window.

This module holds the frozen config (locked — scripts only *test* it),
data loading, and CSV artifact helpers. Import via ``import step_common``
(scripts are run directly: ``.venv/bin/python scripts/step1_...py``).
"""

from __future__ import annotations

import glob
import math
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from src.backtest.data import load_raw, to_ohlcv_frame
from src.signals.ensemble import EnsembleStrategy
from src.signals.high52 import High52ProximityStrategy
from src.signals.log_regression_bands import LogRegressionBandsStrategy
from src.signals.rsi2_pullback import Rsi2PullbackStrategy
from src.signals.turtle import TurtleLongOnlyStrategy
from src.signals.turtle_trend import TurtleTrendGateStrategy
from src.validation.permutation import (
    ObservedMetrics,
    StrategySpec,
    TradeMetrics,
)

# ---------------------------------------------------------------------------
# FROZEN CONFIG — do not tune here; the flow only tests these values.
#
# ACTIVE FROZEN CONFIG: bands v5 — the last config to pass the
# pre-registered validation flow (see
# .agents/plans/backtest_strategy_findings.md).
#
# Sandbox cycle 2026-12-20/21 (workflow-dev branch): two ensemble
# freezes were tested and BOTH FAILED the step-3 generalization gate
# on the 2025→present window:
#   1. ens(h52×2 + turtle + rsi2, quorum 0.5): OOS PF 1.73 but worst
#      trade -27.5% breached the train-era guard (-26.9%).
#   2. ens(h52×2 + turtle-trendgate + rsi2, quorum 0.75, 20% stop):
#      OOS PF 0.83 < 1.0.
# The 2025→2026 window is a declining/choppy tape for these names —
# exactly the regime the 2022 permutation year flagged. Per the
# validation plan we do NOT re-tune against the same OOS window;
# the ensemble family stays in the sandbox (src/signals/) until a
# market-level regime overlay or a fresh OOS window is available.
# Full write-up: docs/strategy_sandbox_findings.md
# ---------------------------------------------------------------------------

FROZEN_SPEC = StrategySpec(
    cls=LogRegressionBandsStrategy,
    params=dict(
        window_years=5.0,
        buy_below_sigma=2.5,
        sell_above_sigma=2.0,
        require_ema_reclaim=True,
        stop_below_sigma=None,
    ),
)
# Execution config:
# - Fixed stop: exit everything 30% below average entry.
# - Take profit: cross from below to above the fitted trendline → take
#   50%; the remainder rides (no σ-ladder).
FROZEN_ENGINE = dict(
    tp_half_sigma=None,
    tp_full_sigma=None,
    target_vol=0.15,
    stop_loss_pct=0.30,
    tp_line_cross=0.5,
)

# Reference: sandbox ensemble freezes (failed OOS — kept for the record;
# see docs/strategy_sandbox_findings.md).
_H52 = (High52ProximityStrategy,
        dict(window=252, buy_ratio=0.90, exit_ratio=0.75), 2.0)
_TURTLE = (TurtleLongOnlyStrategy, dict(entry_window=20, exit_window=10))
_TURTLE_TG = (TurtleTrendGateStrategy,
              dict(entry_window=20, exit_window=10, slope_lookback=252))
_RSI2 = (Rsi2PullbackStrategy,
         dict(buy_rsi=10.0, exit_rsi=65.0, trend_sma=200))

FROZEN_SPEC_ENSEMBLE_V1 = StrategySpec(
    cls=EnsembleStrategy,
    params=dict(
        members=[_H52, _TURTLE, _RSI2],
        buy_threshold=0.5,
        sell_threshold=-0.5,
    ),
)
FROZEN_ENGINE_ENSEMBLE_V1 = dict(
    tp_half_sigma=None,
    tp_full_sigma=None,
    target_vol=0.15,
    stop_loss_pct=None,
    tp_line_cross=None,
)

FROZEN_SPEC_ENSEMBLE_V2 = StrategySpec(
    cls=EnsembleStrategy,
    params=dict(
        members=[_H52, _TURTLE_TG, _RSI2],
        buy_threshold=0.75,
        sell_threshold=-0.5,
    ),
)
FROZEN_ENGINE_ENSEMBLE_V2 = dict(
    tp_half_sigma=None,
    tp_full_sigma=None,
    target_vol=0.15,
    stop_loss_pct=0.20,
    tp_line_cross=None,
)

DEFAULT_UNIVERSE = ["AAPL", "GOOGL", "NVDA", "MSFT", "AMZN", "AMD", "MCD", "ADBE"]

# Data loads from 2007 so bootstrap pools span the 2008/2020 crashes.
DATA_START = "2007-01-01"
TRAIN_END = "2024-12-31"
OOS_START = "2025-01-01"


def load_frames(
    tickers: list[str],
    start: str,
    end: str | None = None,
    db: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load OHLCV frames per ticker, optionally clipped to an end date.

    Args:
        tickers: Ticker symbols.
        start: First date (YYYY-MM-DD).
        end: Optional last date (inclusive); None = no clip.
        db: Optional SQLite path (None = default data/stocks.db).

    Returns:
        Ticker → OHLCV DataFrame.

    Raises:
        SystemExit: If a ticker has no data (fail loudly, not silently).
    """
    frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        raw = load_raw(ticker, db_path=db, start_date=start)
        frame = to_ohlcv_frame(raw)
        if end is not None:
            frame = frame[frame.index <= pd.Timestamp(end)]
        if len(frame) == 0:
            raise SystemExit(f"No data for {ticker} in [{start}, {end}]")
        frames[ticker] = frame
    return frames


def fmt_pf(pf: float) -> str:
    """Format a possibly-NaN profit factor for display.

    Args:
        pf: Profit factor (may be NaN).

    Returns:
        Display string.
    """
    return "nan" if pf != pf else f"{pf:.2f}"


def save_step_csv(rows: list[dict], name: str) -> Path:
    """Write flow rows to ``results/<name>_<timestamp>.csv``.

    Args:
        rows: Flat row dicts.
        name: Artifact name (e.g. ``"step1_train"``).

    Returns:
        Path to the written file.
    """
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def train_metrics_rows(observed: ObservedMetrics) -> list[dict]:
    """Build flat CSV rows for observed train-era metrics (step 1 output).

    The POOLED row carries universe-aggregate stats; per-ticker rows carry
    each ticker's TradeMetrics. Step 3 reconstructs ``ObservedMetrics``
    from this shape via :func:`load_observed_from_csv`.

    Args:
        observed: Pooled observed metrics from ``run_observed``.

    Returns:
        One POOLED row plus one row per ticker.
    """
    rows = [
        {
            "ticker": "POOLED",
            "n_trades": observed.n_trades,
            "profit_factor": observed.pooled_profit_factor,
            "expectancy": observed.pooled_expectancy,
            "max_drawdown_pct": observed.max_drawdown_pct,
            "worst_trade_pl_pct": observed.worst_trade_pl_pct,
        }
    ]
    for ticker, tm in observed.per_ticker.items():
        rows.append(
            {
                "ticker": ticker,
                "n_trades": tm.n_trades,
                "profit_factor": tm.profit_factor,
                "expectancy": tm.expectancy,
                "max_drawdown_pct": tm.max_drawdown_pct,
                "worst_trade_pl_pct": tm.worst_trade_pl_pct,
            }
        )
    return rows


def load_observed_from_csv(path: str | Path) -> ObservedMetrics:
    """Reconstruct ObservedMetrics from a step-1 CSV.

    Args:
        path: Path to ``results/step1_train_*.csv``.

    Returns:
        ObservedMetrics with per-ticker metrics and pooled aggregates.

    Raises:
        ValueError: If the CSV has no POOLED row.
    """
    df = pd.read_csv(path)
    pooled_rows = df[df["ticker"] == "POOLED"]
    if not len(pooled_rows):
        raise ValueError(f"No POOLED row in {path}")
    pooled = pooled_rows.iloc[0]

    per_ticker: dict[str, TradeMetrics] = {}
    for _, row in df[df["ticker"] != "POOLED"].iterrows():
        per_ticker[str(row["ticker"])] = TradeMetrics(
            n_trades=int(row["n_trades"]),
            profit_factor=float(row["profit_factor"]),
            expectancy=float(row["expectancy"]),
            max_drawdown_pct=float(row["max_drawdown_pct"]),
            worst_trade_pl_pct=float(row["worst_trade_pl_pct"]),
        )
    return ObservedMetrics(
        per_ticker=per_ticker,
        pooled_profit_factor=float(pooled["profit_factor"]),
        pooled_expectancy=float(pooled["expectancy"]),
        worst_trade_pl_pct=float(pooled["worst_trade_pl_pct"]),
        max_drawdown_pct=float(pooled["max_drawdown_pct"]),
        n_trades=int(pooled["n_trades"]),
    )


def latest_step1_csv() -> Path | None:
    """Find the most recent step-1 artifact, if any.

    Returns:
        Path to the latest ``results/step1_train_*.csv``, or None.
    """
    matches = sorted(glob.glob(str(REPO_ROOT / "results" / "step1_train_*.csv")))
    return Path(matches[-1]) if matches else None


def portfolio_rows(portfolio) -> list[dict]:
    """Build CSV rows for a PortfolioResult (step 1 portfolio artifact).

    Args:
        portfolio: PortfolioResult from ``run_portfolio``.

    Returns:
        One PORTFOLIO row plus one row per ticker.
    """
    rows = [
        {
            "scope": "portfolio",
            "ticker": "PORTFOLIO",
            "return_pct": portfolio.stats["return_pct"],
            "benchmark_return_pct": portfolio.benchmark_return_pct,
            "annualized_return_pct": portfolio.stats["annualized_return_pct"],
            "sharpe": portfolio.stats["sharpe"],
            "max_drawdown_pct": portfolio.stats["max_drawdown_pct"],
            "exposure_pct": portfolio.stats["exposure_pct"],
            "n_trades": portfolio.stats["n_trades"],
            "win_rate_pct": portfolio.stats["win_rate_pct"],
            "equity_final": portfolio.stats["equity_final"],
        }
    ]
    for ticker, result in portfolio.per_ticker.items():
        rows.append(
            {
                "scope": "ticker",
                "ticker": ticker,
                "return_pct": result.stats["return_pct"],
                "benchmark_return_pct": result.benchmark_return_pct,
                "annualized_return_pct": result.stats["annualized_return_pct"],
                "sharpe": result.stats["sharpe"],
                "max_drawdown_pct": result.stats["max_drawdown_pct"],
                "exposure_pct": result.stats["exposure_pct"],
                "n_trades": result.stats["n_trades"],
                "win_rate_pct": result.stats["win_rate_pct"],
                "equity_final": result.stats["equity_final"],
            }
        )
    return rows


def is_nan(value: float) -> bool:
    """Return True for NaN (float-only NaN check).

    Args:
        value: Candidate value.

    Returns:
        True when the value is NaN.
    """
    return isinstance(value, float) and math.isnan(value)