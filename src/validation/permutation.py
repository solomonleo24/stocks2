"""Permutation testing for signal strategies (training-era noise gate).

Implements the harness described in
``.agents/plans/strategy_validation_plan.md`` (workstream A):

- **Block bootstrap nulls.** Daily log returns are resampled in fixed-size
  blocks (preserving vol-clustering and short-term autocorrelation) to build
  synthetic price paths. Two drift modes:

  - ``"preserve"`` — resample returns as-is; tests whether the strategy
    beats random paths that keep the ticker's historical drift.
  - ``"zero"`` — mean-subtracted returns; the honest null testing timing /
    selection skill beyond riding the drift everyone gets from buy-&-hold.

- **Synthetic OHLC.** Fills use the next day's open, so paths are expanded
  to OHLC with ``Open = prev close`` (no gap) and High/Low bracketing the
  close — a sloppy synthesis would leak fake edge.

- **Metrics.** Profit factor is the primary statistic (exposure-invariant;
  reads as dollars-back-per-dollar-lost). Paths with trades but no losses
  report a capped PF (``PF_CAP``); paths with no trades report NaN and are
  excluded from PF aggregation.

The engine (``src.backtest.engine.run_backtest``) and strategies are
consumed untouched — the harness only injects synthetic frames.
"""

from __future__ import annotations

import math
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.signals.base import BaseStrategy

# Trading days used for 1-year segments.
TRADING_DAYS_PER_YEAR = 252

# Profit-factor cap for paths with winning trades but zero losses.
PF_CAP = 999.0

# Valid drift modes for the bootstrap.
DRIFT_MODES = ("preserve", "zero")


# ======================================================================
# Bootstrap
# ======================================================================


def log_returns(close: np.ndarray) -> np.ndarray:
    """Compute daily log returns from a close-price series.

    Args:
        close: Close prices (length ≥ 2).

    Returns:
        Array of length ``len(close) - 1`` of ``log(c[i] / c[i-1])``.

    Raises:
        ValueError: If fewer than 2 prices or any non-positive price.
    """
    close = np.asarray(close, dtype=float)
    if len(close) < 2:
        raise ValueError("Need at least 2 closes for log returns")
    if np.any(close <= 0):
        raise ValueError("Log returns require strictly positive prices")
    return np.diff(np.log(close))


def block_bootstrap_paths(
    returns: np.ndarray,
    n_paths: int,
    block_size: int = 20,
    seed: Optional[int] = None,
    drift_mode: str = "preserve",
) -> list[np.ndarray]:
    """Resample daily log returns in blocks to build null return paths.

    Blocks are drawn uniformly from valid start positions and concatenated
    until the target length is reached (the final block is truncated). The
    resample pool therefore includes whatever regimes the input history
    contains — the caller is responsible for supplying a pool that spans
    crash eras (2008, 2020).

    Args:
        returns: Daily log returns to resample from.
        n_paths: Number of synthetic return paths to generate.
        block_size: Block length in trading days (default 20).
        seed: RNG seed for reproducibility (required for verdict runs).
        drift_mode: ``"preserve"`` resamples returns as-is; ``"zero"``
            subtracts the sample mean first (zero-drift null).

    Returns:
        List of ``n_paths`` arrays, each of length ``len(returns)``.

    Raises:
        ValueError: On invalid drift mode, block size, or empty input.
    """
    returns = np.asarray(returns, dtype=float)
    if drift_mode not in DRIFT_MODES:
        raise ValueError(f"drift_mode must be one of {DRIFT_MODES}, got {drift_mode!r}")
    n = len(returns)
    if n == 0:
        raise ValueError("Empty returns array")
    if block_size <= 0 or block_size > n:
        raise ValueError(f"block_size must be in [1, {n}], got {block_size}")
    if n_paths <= 0:
        raise ValueError(f"n_paths must be positive, got {n_paths}")

    if drift_mode == "zero":
        returns = returns - returns.mean()

    rng = np.random.default_rng(seed)
    max_start = n - block_size
    n_blocks = int(math.ceil(n / block_size))

    paths: list[np.ndarray] = []
    for _ in range(n_paths):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sampled = np.concatenate([returns[s : s + block_size] for s in starts])[:n]
        paths.append(sampled)
    return paths


def prices_from_returns(returns: np.ndarray, start_price: float) -> np.ndarray:
    """Convert a daily log-return path into close prices.

    Args:
        returns: Daily log returns.
        start_price: Price level the path starts from (the first close is
            ``start_price * exp(r[0])``).

    Returns:
        Array of close prices, same length as ``returns``.
    """
    returns = np.asarray(returns, dtype=float)
    return float(start_price) * np.exp(np.cumsum(returns))


# ======================================================================
# Synthetic OHLC
# ======================================================================


def synthesize_ohlcv(
    closes: np.ndarray,
    index: pd.DatetimeIndex,
    daily_sigma: float,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Expand a synthetic close path into an OHLC frame for the engine.

    Conventions (fill realism — backtesting.py fills entries at the next
    day's open):

    - ``Open[i] = Close[i-1]`` (no overnight gaps); ``Open[0] = Close[0]``.
    - ``High = max(Open, Close) * (1 + |noise|)``,
      ``Low = min(Open, Close) * (1 - |noise|)`` with
      ``noise ~ N(0, daily_sigma / 2)`` — a half-day intraday range.
    - ``Volume = 0`` (unused by the engine).

    Args:
        closes: Synthetic close prices.
        index: DatetimeIndex (trading calendar reused from the real frame).
        daily_sigma: Daily return sigma used to scale the intraday range.
        seed: RNG seed for the High/Low noise.

    Returns:
        DataFrame with Open/High/Low/Close/Volume columns.

    Raises:
        ValueError: On length mismatch between closes and index.
    """
    closes = np.asarray(closes, dtype=float)
    if len(closes) != len(index):
        raise ValueError(
            f"Length mismatch: {len(closes)} closes vs {len(index)} index entries"
        )
    rng = np.random.default_rng(seed)
    n = len(closes)

    open_ = np.empty(n)
    open_[0] = closes[0]
    open_[1:] = closes[:-1]

    half_sigma = max(float(daily_sigma), 0.0) / 2.0
    hi_noise = np.abs(rng.normal(0.0, half_sigma, n))
    lo_noise = np.abs(rng.normal(0.0, half_sigma, n))

    high = np.maximum(open_, closes) * (1.0 + hi_noise)
    low = np.minimum(open_, closes) * (1.0 - lo_noise)

    frame = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": closes,
            "Volume": np.zeros(n),
        },
        index=index,
    )
    return frame


def daily_vol(frame: pd.DataFrame) -> float:
    """Annualized-scale daily return sigma of a real OHLCV frame.

    Args:
        frame: Real OHLCV frame (Close column required).

    Returns:
        Daily std of simple returns (ddof=1).

    Raises:
        ValueError: If fewer than 2 bars.
    """
    closes = frame["Close"].to_numpy(dtype=float)
    if len(closes) < 2:
        raise ValueError("Need at least 2 bars for daily vol")
    return float(np.std(np.diff(closes) / closes[:-1], ddof=1))


def synthetic_frame(returns: np.ndarray, frame: pd.DataFrame, seed: Optional[int] = None) -> pd.DataFrame:
    """Build a synthetic OHLC frame from a bootstrap return path.

    The path is anchored at the real frame's first close: the synthetic
    close series is ``[close_0, close_0·exp(cumsum(returns))]`` so the
    output frame has exactly ``len(frame)`` bars matching ``frame.index``.

    Args:
        returns: Bootstrap return path (length ``len(frame) - 1``).
        frame: Real OHLCV frame (calendar, start price, vol source).
        seed: RNG seed for the High/Low noise.

    Returns:
        Synthetic OHLCV frame aligned to ``frame.index``.
    """
    start_price = float(frame["Close"].iloc[0])
    closes = np.concatenate(
        [[start_price], prices_from_returns(returns, start_price)]
    )
    return synthesize_ohlcv(closes, frame.index, daily_vol(frame), seed=seed)


# ======================================================================
# Metrics
# ======================================================================


@dataclass
class TradeMetrics:
    """Per-ticker (or per-path) performance metrics.

    Attributes:
        n_trades: Number of closed trades.
        profit_factor: ``gross profit / gross |loss|``; ``PF_CAP`` when
            there are winning trades but no losses; NaN when no trades.
        expectancy: Mean P&L per trade in USD (0.0 when no trades).
        max_drawdown_pct: Max drawdown of the equity curve in percent
            (negative; 0.0 when no equity movement).
        worst_trade_pl_pct: Worst single trade return in percent
            (NaN when no trades).
    """

    n_trades: int
    profit_factor: float
    expectancy: float
    max_drawdown_pct: float
    worst_trade_pl_pct: float


def profit_factor(pls: np.ndarray) -> float:
    """Compute the profit factor from an array of trade P&L values.

    Args:
        pls: Per-trade P&L (USD). Empty or all-zero arrays yield NaN.

    Returns:
        ``sum(wins) / sum(|losses|)``; ``PF_CAP`` when there are wins but
        no losses; NaN when there are neither wins nor losses.
    """
    pls = np.asarray(pls, dtype=float)
    gains = float(pls[pls > 0].sum())
    losses = float(-pls[pls < 0].sum())
    if gains > 0.0 and losses == 0.0:
        return PF_CAP
    if gains + losses == 0.0:
        return math.nan
    return gains / losses


def max_drawdown_pct(equity: pd.Series) -> float:
    """Compute the maximum drawdown of an equity curve.

    Args:
        equity: Equity values indexed by date.

    Returns:
        Max drawdown in percent (negative; 0.0 for a flat curve).
    """
    if len(equity) == 0:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min() * 100.0)


def trade_metrics(result) -> TradeMetrics:
    """Extract TradeMetrics from a BacktestResult.

    Args:
        result: ``src.backtest.report.BacktestResult``.

    Returns:
        TradeMetrics computed from the result's trade log and equity.
    """
    trades = result.trades
    pls = trades["pl"].to_numpy(dtype=float) if len(trades) else np.array([])
    pl_pcts = (
        trades["pl_pct"].to_numpy(dtype=float) if len(trades) else np.array([])
    )
    return TradeMetrics(
        n_trades=int(len(trades)),
        profit_factor=profit_factor(pls),
        expectancy=float(pls.mean()) if len(pls) else 0.0,
        max_drawdown_pct=max_drawdown_pct(result.equity_curve),
        worst_trade_pl_pct=float(pl_pcts.min()) if len(pl_pcts) else math.nan,
    )


@dataclass
class ObservedMetrics:
    """Aggregated observed (real-data) performance across the universe.

    Attributes:
        per_ticker: Ticker → TradeMetrics from the real backtest.
        pooled_profit_factor: PF over all tickers' trades concatenated.
        pooled_expectancy: Mean P&L per trade across all trades.
        worst_trade_pl_pct: Worst single trade return across the universe.
        max_drawdown_pct: Worst (most negative) per-ticker max drawdown.
        n_trades: Total closed trades across the universe.
    """

    per_ticker: dict[str, TradeMetrics]
    pooled_profit_factor: float
    pooled_expectancy: float
    worst_trade_pl_pct: float
    max_drawdown_pct: float
    n_trades: int


def run_observed(
    strategy_factory,
    frames: dict[str, pd.DataFrame],
    engine_kwargs: dict,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
) -> tuple[ObservedMetrics, dict[str, list[float]]]:
    """Run the real-data backtest per ticker and aggregate observed stats.

    Args:
        strategy_factory: Zero-arg callable returning a fresh strategy
            instance (one instance per ticker — strategies hold fit state).
        frames: Ticker → OHLCV DataFrame (real data).
        engine_kwargs: Engine execution kwargs (tp_half_sigma, target_vol,
            ...).
        cash: Initial paper capital per ticker.
        risk_free_rate: Annual risk-free rate for the rf-adj Sharpe.

    Returns:
        (ObservedMetrics, per-ticker trade P&L arrays). The P&L arrays let
        callers pool trade-level data (e.g. forensics or verdict checks).
    """
    per_ticker: dict[str, TradeMetrics] = {}
    pls_by_ticker: dict[str, list[float]] = {}
    for ticker, frame in frames.items():
        result = run_backtest(
            strategy_factory(),
            frame,
            ticker=ticker,
            cash=cash,
            risk_free_rate=risk_free_rate,
            **engine_kwargs,
        )
        per_ticker[ticker] = trade_metrics(result)
        pls_by_ticker[ticker] = (
            result.trades["pl"].tolist() if len(result.trades) else []
        )

    all_pls = np.array([pl for pls in pls_by_ticker.values() for pl in pls])
    worst = min(
        (tm.worst_trade_pl_pct for tm in per_ticker.values() if not math.isnan(tm.worst_trade_pl_pct)),
        default=math.nan,
    )
    observed = ObservedMetrics(
        per_ticker=per_ticker,
        pooled_profit_factor=profit_factor(all_pls),
        pooled_expectancy=float(all_pls.mean()) if len(all_pls) else 0.0,
        worst_trade_pl_pct=worst,
        max_drawdown_pct=min(tm.max_drawdown_pct for tm in per_ticker.values()),
        n_trades=int(sum(tm.n_trades for tm in per_ticker.values())),
    )
    return observed, pls_by_ticker


# ======================================================================
# Null batches (multiprocessing)
# ======================================================================


@dataclass
class StrategySpec:
    """Picklable strategy specification for parallel null runs.

    Attributes:
        cls: Strategy class (pickled by reference).
        params: Constructor kwargs (frozen config).
    """

    cls: type
    params: dict

    def build(self) -> BaseStrategy:
        """Construct a fresh strategy instance.

        Returns:
            A new strategy with the configured parameters.
        """
        return self.cls(**self.params)


@dataclass
class NullPathResult:
    """Metrics for one synthetic path on one ticker.

    Attributes:
        path_idx: Index of the path within the batch.
        ticker: Ticker the path was run on.
        pls: Per-trade P&L values (USD).
        max_drawdown_pct: Max drawdown of the path's equity curve.
        segment_profit_factor: PF over a random 1-year trade segment
            (NaN when the segment holds no trades); None when segment
            scoring was not requested.
    """

    path_idx: int
    ticker: str
    pls: list[float]
    max_drawdown_pct: float
    segment_profit_factor: Optional[float] = None


def _null_path_worker(task: tuple) -> NullPathResult:
    """Run one synthetic path through the engine (multiprocessing worker).

    Module-level for pickling. Rebuilds the path, synthesizes OHLC, runs
    the untouched backtest engine, and extracts metrics.

    Args:
        task: Tuple of (spec, engine_kwargs, cash, risk_free_rate, ticker,
            returns, index, start_price, daily_sigma, seed, segment_days,
            path_idx). ``returns`` is the pre-bootstrapped return path;
            ``segment_days`` > 0 enables random 1-year segment PF scoring.

    Returns:
        NullPathResult for the task.
    """
    (
        spec,
        engine_kwargs,
        cash,
        risk_free_rate,
        ticker,
        returns,
        index,
        start_price,
        daily_sigma,
        seed,
        segment_days,
        path_idx,
    ) = task

    closes = np.concatenate([[start_price], prices_from_returns(returns, start_price)])
    frame = synthesize_ohlcv(closes, index, daily_sigma, seed=seed)
    result = run_backtest(
        spec.build(),
        frame,
        ticker=ticker,
        cash=cash,
        risk_free_rate=risk_free_rate,
        **engine_kwargs,
    )
    tm = trade_metrics(result)
    pls = result.trades["pl"].tolist() if len(result.trades) else []

    segment_pf: Optional[float] = None
    if segment_days and segment_days > 0 and len(result.trades):
        segment_pf = _segment_profit_factor(result.trades, index, segment_days, seed)

    return NullPathResult(
        path_idx=path_idx,
        ticker=ticker,
        pls=pls,
        max_drawdown_pct=tm.max_drawdown_pct,
        segment_profit_factor=segment_pf,
    )


def _segment_profit_factor(
    trades: pd.DataFrame, index: pd.DatetimeIndex, segment_days: int, seed: Optional[int]
) -> float:
    """Compute PF over trades entered within a random 1-year segment.

    Args:
        trades: Trade log (entry_time/exit_time/pl columns).
        index: The synthetic frame's DatetimeIndex.
        segment_days: Segment length in trading days.
        seed: RNG seed (segment start is random per call).

    Returns:
        Segment PF; NaN when the segment holds no trades.
    """
    n = len(index)
    if segment_days >= n:
        segment_days = max(n - 1, 1)
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, n - segment_days + 1))
    end = start + segment_days
    start_ts, end_ts = index[start], index[end - 1]

    mask = (trades["entry_time"] >= start_ts) & (trades["entry_time"] <= end_ts)
    seg_pls = trades.loc[mask, "pl"].to_numpy(dtype=float)
    if len(seg_pls) == 0:
        return math.nan
    return profit_factor(seg_pls)


def run_null_batch(
    paths: list[np.ndarray],
    spec: StrategySpec,
    frames: dict[str, pd.DataFrame],
    engine_kwargs: dict,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
    segment_days: int = 0,
    seed: Optional[int] = None,
    max_workers: Optional[int] = None,
) -> list[NullPathResult]:
    """Run N bootstrap paths × tickers through the engine in parallel.

    Args:
        paths: Synthetic return paths (from :func:`block_bootstrap_paths`).
        spec: Frozen strategy specification.
        frames: Ticker → real OHLCV frame (used for the trading calendar,
            start price, and daily sigma only — prices are synthetic).
        engine_kwargs: Engine execution kwargs (identical to observed).
        cash: Initial paper capital per path/ticker.
        risk_free_rate: Risk-free rate passthrough.
        segment_days: When > 0, also score a random 1-year segment PF per
            path (validation-window permutation).
        seed: Base RNG seed (per-task seeds are derived deterministically).
        max_workers: Process pool size (default: CPU count).

    Returns:
        List of NullPathResult, one per (path, ticker) pair.
    """
    tasks: list[tuple] = []
    for path_idx, returns in enumerate(paths):
        for ticker, frame in frames.items():
            start_price = float(frame["Close"].iloc[0])
            daily_sigma = daily_vol(frame)
            # Deterministic per-ticker offset: Python's builtin hash() is
            # randomized per process (PYTHONHASHSEED), which would break
            # seed reproducibility across runs — use CRC32 instead.
            ticker_offset = zlib.crc32(ticker.encode()) % 10_000
            task_seed = (
                None
                if seed is None
                else seed * 1_000_003 + path_idx * 97 + ticker_offset
            )
            tasks.append(
                (
                    spec,
                    engine_kwargs,
                    cash,
                    risk_free_rate,
                    ticker,
                    returns,
                    frame.index,
                    start_price,
                    daily_sigma,
                    task_seed,
                    segment_days,
                    path_idx,
                )
            )

    if not tasks:
        return []

    results: list[NullPathResult] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for result in pool.map(_null_path_worker, tasks, chunksize=1):
            results.append(result)
    return results


@dataclass
class NullDistribution:
    """Aggregated null distributions across paths (pooled over tickers).

    Attributes:
        profit_factors: Per-path pooled PF (paths with no trades excluded).
        expectancies: Per-path pooled mean trade P&L.
        drawdowns: Per-path worst (most negative) ticker max drawdown.
        segment_profit_factors: Per-path 1-year segment PFs (NaN-heavy);
            empty when segment scoring was off.
        n_paths: Number of paths in the batch.
    """

    profit_factors: np.ndarray
    expectancies: np.ndarray
    drawdowns: np.ndarray
    segment_profit_factors: np.ndarray = field(default_factory=lambda: np.array([]))
    n_paths: int = 0


def aggregate_null(results: list[NullPathResult]) -> NullDistribution:
    """Aggregate per-path per-ticker results into pooled null distributions.

    Args:
        results: NullPathResult list from :func:`run_null_batch`.

    Returns:
        NullDistribution with per-path pooled PF / expectancy / drawdown.
    """
    by_path: dict[int, list[NullPathResult]] = {}
    for r in results:
        by_path.setdefault(r.path_idx, []).append(r)

    pfs, exps, dds, segs = [], [], [], []
    for path_idx in sorted(by_path):
        items = by_path[path_idx]
        all_pls = np.array([pl for item in items for pl in item.pls])
        pf = profit_factor(all_pls)
        if not math.isnan(pf):
            pfs.append(pf)
            exps.append(float(all_pls.mean()) if len(all_pls) else 0.0)
            dds.append(min(item.max_drawdown_pct for item in items))
        seg_vals = [
            item.segment_profit_factor
            for item in items
            if item.segment_profit_factor is not None
            and not math.isnan(item.segment_profit_factor)
        ]
        if seg_vals:
            segs.append(float(np.mean(seg_vals)))

    return NullDistribution(
        profit_factors=np.array(pfs),
        expectancies=np.array(exps),
        drawdowns=np.array(dds),
        segment_profit_factors=np.array(segs),
        n_paths=len(by_path),
    )


# ======================================================================
# P-values
# ======================================================================


def permutation_pvalue(observed: float, null_values: np.ndarray) -> float:
    """One-sided permutation p-value with the Phipson–Smyth correction.

    Tests whether the observed statistic is extreme relative to the null:
    ``p = (1 + #{null >= observed}) / (1 + N)``.

    Args:
        observed: Observed statistic (e.g. pooled profit factor).
        null_values: Null distribution values (NaNs excluded).

    Returns:
        p-value in (0, 1]; 1.0 when the null is empty or the observed is
        NaN.
    """
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[~np.isnan(null_values)]
    if len(null_values) == 0 or math.isnan(observed):
        return 1.0
    count = int((null_values >= observed).sum())
    return (1 + count) / (1 + len(null_values))