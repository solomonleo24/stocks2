"""Permutation testing: shuffle daily returns, rebuild a synthetic walk.

Null hypothesis: the strategy's edge comes from *when* returns arrive
(regime timing), not from the return distribution itself. Each
permutation shuffles the log returns of the loaded OHLCV frame, rebuilds
a price walk from the original starting price (OHLC rescaled by the
new/old close ratio, volume and dividend schedule unchanged), and
re-runs the strategy on that walk. If the real run does not beat the
permuted distribution, the timing edge is not distinguishable from
chance given the same returns.

Note: the whole loaded frame (warmup + trading window) is permuted, so
the regime regression sees a synthetic history too — the null is a
fully shuffled path, not just a shuffled test window. The endpoint is
therefore not preserved; only the starting price and the multiset of
daily log returns are.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date as date_type
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.sandbox.analysis.metrics import Metrics, compute_metrics
from src.sandbox.data.market import MarketData
from src.sandbox.engine.harness import SandboxConfig, run_sandbox

# Factory: params dict -> strategy instance.
StrategyFactory = Callable[[dict[str, Any]], Any]
# Config factory: (start, end) -> SandboxConfig.
ConfigFactory = Callable[[date_type, date_type], SandboxConfig]


def shuffle_returns(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Rebuild ``frame`` with its daily log returns randomly permuted.

    Args:
        frame: OHLCV frame with a Close column, oldest first.
        rng: Random generator (seeded by the caller for reproducibility).

    Returns:
        A new frame on the same index/dates: first close unchanged,
        subsequent closes are the cumulative product of the shuffled
        log returns, Open/High/Low rescaled by new/old close, Volume
        and Dividends carried over unchanged.
    """
    if len(frame) < 2:
        return frame.copy()
    closes = frame["Close"].to_numpy(dtype=float)
    log_rets = np.log(closes[1:] / closes[:-1])
    permuted = rng.permutation(log_rets)
    new_closes = np.empty_like(closes)
    new_closes[0] = closes[0]
    new_closes[1:] = closes[0] * np.exp(np.cumsum(permuted))
    scale = new_closes / closes
    out = frame.copy()
    for col in ("Open", "High", "Low", "Close"):
        if col in out.columns:
            out[col] = out[col].to_numpy(dtype=float) * scale
    return out


def shuffled_market(base: MarketData, rng: np.random.Generator) -> MarketData:
    """A :class:`MarketData` identical to ``base`` but on a shuffled walk."""
    return MarketData(
        base.symbol,
        shuffle_returns(base._ohlcv, rng),
        base._risk_free,
        base._vix,
        base.start,
        base.end,
    )


@dataclass
class PermutationRow:
    """One permutation's metrics (or failure)."""

    seed: int
    metrics: Metrics | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        """Serializable snapshot."""
        return {
            "seed": self.seed,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "error": self.error,
        }


@dataclass
class PermutationResult:
    """Baseline vs. permuted-run distribution.

    Attributes:
        baseline: Metrics of the real (unshuffled) run.
        rows: One row per permutation.
        rank_by: Metric the p-value was computed on.
        p_value: Fraction of permutations with rank_by >= baseline
            (one-sided; lower is stronger evidence of timing edge).
        n: Number of permutations attempted.
    """

    baseline: Metrics
    rows: list[PermutationRow] = field(default_factory=list)
    rank_by: str = "sharpe"
    p_value: float = 0.0
    n: int = 0

    def to_dict(self) -> dict:
        """Serializable snapshot."""
        return {
            "baseline": self.baseline.to_dict(),
            "rank_by": self.rank_by,
            "p_value": round(self.p_value, 6),
            "n": self.n,
            "rows": [r.to_dict() for r in self.rows],
        }


def run_permutation_test(
    strategy_factory: StrategyFactory,
    config_factory: ConfigFactory,
    start: date_type,
    end: date_type,
    *,
    n: int = 20,
    seed: int = 42,
    rank_by: str = "sharpe",
    market: MarketData | None = None,
) -> PermutationResult:
    """Run the strategy on the real data, then on ``n`` shuffled walks.

    Args:
        strategy_factory: Builds a fresh strategy from a params dict.
        config_factory: Builds a SandboxConfig for the window (closed
            over symbol/cash/broker/vol model by the caller).
        start: First trading date.
        end: Last trading date.
        n: Number of permutations.
        seed: Seed for the permutation RNG (each permutation gets a
            distinct child seed derived from this).
        rank_by: Metric for the p-value (default Sharpe).
        market: Pre-loaded market data (test seam; loads from cache
            via :meth:`MarketData.load` when omitted).

    Returns:
        A :class:`PermutationResult` with the baseline, per-permutation
        metrics, and the one-sided p-value.
    """
    base_config = config_factory(start, end)
    if market is None:
        market = MarketData.load(
            base_config.symbol, start, end, warmup_years=base_config.warmup_years
        )

    def _run(mkt: MarketData) -> Metrics:
        cfg = replace(base_config, market=mkt)
        result = run_sandbox(cfg, strategy_factory({}))
        return compute_metrics(result, mkt, cfg.initial_cash)

    baseline = _run(market)
    rng = np.random.default_rng(seed)
    rows: list[PermutationRow] = []
    for i in range(n):
        child = int(rng.integers(0, 2**31 - 1))
        try:
            metrics = _run(shuffled_market(market, np.random.default_rng(child)))
            rows.append(PermutationRow(seed=child, metrics=metrics))
        except Exception as exc:  # noqa: BLE001 - record, keep going
            rows.append(PermutationRow(seed=child, error=str(exc)))

    baseline_value = getattr(baseline, rank_by, 0.0)
    scored = [r.metrics for r in rows if r.metrics is not None]
    p_value = (
        sum(1 for m in scored if getattr(m, rank_by, 0.0) >= baseline_value) / len(scored)
        if scored
        else 1.0
    )
    return PermutationResult(baseline=baseline, rows=rows, rank_by=rank_by, p_value=p_value, n=n)
