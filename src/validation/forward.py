"""Out-of-sample validation for frozen strategy configs (workstream B).

Implements the 2025→present generalization test from
``.agents/plans/strategy_validation_plan.md``:

- The strategy config (σ thresholds, gates) is **frozen** — it was tuned on
  the training era. The walk-forward refit (regression/σ/EMA on data ≤ t−1)
  continues per bar, per the engine's existing contract.
- The backtest runs on the full history (2007→present) so regression windows
  have warmup, but only trades **entered on or after ``eval_start``** count
  toward validation metrics.
- Every validation trade is reported individually (forensics) — a ~1-year
  window will likely yield 0–3 trades, so this is a sanity check, never
  confirmation. Zero trades = INCONCLUSIVE, not PASS.

The generalization verdict uses **pre-registered criteria** (decided before
results were seen):

- **PASS**: validation PF ≥ ``min_pf`` AND no validation trade worse than
  the training-era worst trade AND validation max DD within
  ``dd_tolerance`` × training max DD.
- **INCONCLUSIVE**: zero validation trades.
- **FAIL**: PF < ``min_pf`` or a DD breach.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.validation.permutation import (
    ObservedMetrics,
    StrategySpec,
    TradeMetrics,
    max_drawdown_pct,
    profit_factor,
)

# Default out-of-sample eval start (end of the 2007–2024 tuning era).
DEFAULT_EVAL_START = "2025-01-01"

# Verdict statuses.
PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class ValidationReport:
    """Out-of-sample validation outcome for one ticker.

    Attributes:
        ticker: Stock ticker symbol.
        trades: Validation-window trade log (entered on/after eval_start),
            with entry_time, exit_time, size, entry_price, exit_price,
            pl, pl_pct columns.
        metrics: TradeMetrics computed over the validation trades only.
        max_drawdown_pct: Max drawdown of the full-run equity curve
            (context — the position may have been opened pre-eval-start).
        eval_start: Eval window start date (YYYY-MM-DD).
    """

    ticker: str
    trades: pd.DataFrame
    metrics: TradeMetrics
    max_drawdown_pct: float
    eval_start: str


@dataclass
class PooledValidation:
    """Universe-pooled validation metrics.

    Attributes:
        per_ticker: Ticker → ValidationReport.
        profit_factor: PF over all validation trades pooled.
        expectancy: Mean P&L per validation trade.
        worst_trade_pl_pct: Worst validation trade return (NaN if none).
        max_drawdown_pct: Worst per-ticker max drawdown.
        n_trades: Total validation trades.
    """

    per_ticker: dict[str, ValidationReport]
    profit_factor: float
    expectancy: float
    worst_trade_pl_pct: float
    max_drawdown_pct: float
    n_trades: int


@dataclass
class GeneralizationVerdict:
    """Pre-registered generalization verdict for the frozen config.

    Attributes:
        status: ``"PASS"``, ``"FAIL"``, or ``"INCONCLUSIVE"``.
        reasons: Human-readable list of check outcomes.
        checks: Named check results (True = passed).
    """

    status: str
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)


def validation_run(
    spec: StrategySpec,
    frames: dict[str, pd.DataFrame],
    engine_kwargs: dict,
    eval_start: str = DEFAULT_EVAL_START,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
) -> PooledValidation:
    """Run the frozen config walk-forward and score the eval window only.

    Runs the full-history backtest per ticker (warmup included), then
    filters the trade log to entries on/after ``eval_start``.

    Args:
        spec: Frozen strategy specification.
        frames: Ticker → full-history OHLCV frame (2007→present).
        engine_kwargs: Engine execution kwargs (identical to training).
        eval_start: Eval window start (YYYY-MM-DD); trades entered before
            this date are excluded from validation metrics.
        cash: Initial paper capital per ticker.
        risk_free_rate: Risk-free rate passthrough.

    Returns:
        PooledValidation with per-ticker reports and pooled metrics.
    """
    eval_ts = pd.Timestamp(eval_start)
    per_ticker: dict[str, ValidationReport] = {}

    for ticker, frame in frames.items():
        result = run_backtest(
            spec.build(),
            frame,
            ticker=ticker,
            cash=cash,
            risk_free_rate=risk_free_rate,
            **engine_kwargs,
        )
        trades = result.trades
        if len(trades):
            val_trades = trades[trades["entry_time"] >= eval_ts].reset_index(drop=True)
        else:
            val_trades = trades.copy()

        pls = val_trades["pl"].to_numpy(dtype=float) if len(val_trades) else np.array([])
        pl_pcts = (
            val_trades["pl_pct"].to_numpy(dtype=float)
            if len(val_trades)
            else np.array([])
        )
        metrics = TradeMetrics(
            n_trades=int(len(val_trades)),
            profit_factor=profit_factor(pls),
            expectancy=float(pls.mean()) if len(pls) else 0.0,
            max_drawdown_pct=0.0,  # filled below from the full-run equity
            worst_trade_pl_pct=float(pl_pcts.min()) if len(pl_pcts) else math.nan,
        )
        per_ticker[ticker] = ValidationReport(
            ticker=ticker,
            trades=val_trades,
            metrics=metrics,
            max_drawdown_pct=max_drawdown_pct(result.equity_curve),
            eval_start=eval_start,
        )

    all_pls = np.array(
        [
            pl
            for report in per_ticker.values()
            for pl in (report.trades["pl"].tolist() if len(report.trades) else [])
        ]
    )
    worst = min(
        (
            r.metrics.worst_trade_pl_pct
            for r in per_ticker.values()
            if not math.isnan(r.metrics.worst_trade_pl_pct)
        ),
        default=math.nan,
    )
    return PooledValidation(
        per_ticker=per_ticker,
        profit_factor=profit_factor(all_pls),
        expectancy=float(all_pls.mean()) if len(all_pls) else 0.0,
        worst_trade_pl_pct=worst,
        max_drawdown_pct=min(r.max_drawdown_pct for r in per_ticker.values()),
        n_trades=int(sum(r.metrics.n_trades for r in per_ticker.values())),
    )


def generalization_verdict(
    train: ObservedMetrics,
    validation: PooledValidation,
    min_pf: float = 1.0,
    dd_tolerance: float = 1.2,
) -> GeneralizationVerdict:
    """Apply the pre-registered generalization criteria.

    Criteria (see module docstring): PASS requires validation PF ≥
    ``min_pf``, no validation trade worse than the training-era worst
    trade, and validation max DD within ``dd_tolerance`` × training max DD.
    Zero validation trades is INCONCLUSIVE; PF or DD breaches are FAIL.

    Args:
        train: Observed training-era metrics (2007–2024).
        validation: Pooled validation metrics (eval window).
        min_pf: Minimum acceptable validation profit factor.
        dd_tolerance: Max allowed validation DD as a multiple of training
            max DD (both negative percents; 1.2 means −36% passes when
            training was −30%).

    Returns:
        GeneralizationVerdict with status, per-check results, and reasons.
    """
    checks: dict[str, bool] = {}
    reasons: list[str] = []

    if validation.n_trades == 0:
        return GeneralizationVerdict(
            status=INCONCLUSIVE,
            reasons=["No trades entered in the validation window — "
                     "sanity check only, not a pass."],
            checks={"has_trades": False},
        )

    checks["has_trades"] = True

    pf_ok = (not math.isnan(validation.profit_factor)) and validation.profit_factor >= min_pf
    checks["profit_factor"] = bool(pf_ok)
    reasons.append(
        f"validation PF {validation.profit_factor:.2f} "
        f"{'≥' if pf_ok else '<'} threshold {min_pf:.2f} "
        f"(training PF {train.pooled_profit_factor:.2f})"
    )

    if math.isnan(validation.worst_trade_pl_pct) or math.isnan(train.worst_trade_pl_pct):
        mae_ok = True
        mae_note = "MAE check skipped (missing worst-trade data)"
    else:
        mae_ok = validation.worst_trade_pl_pct >= train.worst_trade_pl_pct
        mae_note = (
            f"validation worst trade {validation.worst_trade_pl_pct:+.1f}% "
            f"{'≥' if mae_ok else '<'} training worst {train.worst_trade_pl_pct:+.1f}%"
        )
    checks["no_worse_mae"] = bool(mae_ok)
    reasons.append(mae_note)

    dd_threshold = dd_tolerance * train.max_drawdown_pct
    dd_ok = validation.max_drawdown_pct >= dd_threshold
    checks["drawdown"] = bool(dd_ok)
    reasons.append(
        f"validation max DD {validation.max_drawdown_pct:.1f}% "
        f"{'≥' if dd_ok else '<'} threshold {dd_threshold:.1f}% "
        f"({dd_tolerance:.1f}× training {train.max_drawdown_pct:.1f}%)"
    )

    status = PASS if all(checks.values()) else FAIL
    return GeneralizationVerdict(status=status, reasons=reasons, checks=checks)