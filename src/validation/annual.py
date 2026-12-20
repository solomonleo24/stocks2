"""Window permutation testing — locked-config walk-forward vs. randomized windows.

Protocol (per design discussion, 2026-12; generalized from calendar years to
arbitrary windows in the 4-step validation flow):

1. **Fit (once):** run the frozen strategy config walk-forward on real data
   with a fresh account: a ``lookback_years`` real warmup ending at day 0 of
   the chosen test window, then the real window. This yields the observed
   window metrics (profit factor primary).
2. **Permutation (N paths):** each permutation keeps the *real* warmup into
   day 0 — so the band state and account history at day 0 match the observed
   run — then appends a block-bootstrap random-walk window (on the real
   window's trading calendar) and continues the walk-forward as normal. Band
   *parameters* stay locked (frozen config); execution (gates, add-ons, TP
   ladder) proceeds identically.
3. **Compare:** one-sided permutation p-value of the window profit factor,
   observed vs. the null distribution.

Matched structure (same warmup, same fresh capital, same window length and
calendar) is what makes the comparison honest: the only difference between
observed and null is the price path of the test window itself.

The window core (:func:`run_window_permutation` and friends) works on any
``[start, end)`` interval; the calendar-year API (:func:`run_annual_permutation`
and friends) is a thin wrapper kept for the annual test protocol.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.validation.permutation import (
    StrategySpec,
    block_bootstrap_paths,
    daily_vol,
    log_returns,
    max_drawdown_pct,
    permutation_pvalue,
    profit_factor,
    synthesize_ohlcv,
)

# Default warmup before the test window's day 0 (used when neither an
# override nor a strategy-declared ``required_lookback_years`` is given).
LOOKBACK_YEARS = 10


# ======================================================================
# Lookback resolution
# ======================================================================


def resolve_lookback_years(spec: StrategySpec, override: Optional[int] = None) -> int:
    """Pick the warmup length: explicit override, else strategy-declared, else default.

    Args:
        spec: Strategy specification (its instance declares requirements
            via ``required_lookback_years``).
        override: Explicit lookback in years; wins when given.

    Returns:
        Warmup length in calendar years.
    """
    if override is not None:
        return int(override)
    strategy = spec.build()
    declared = getattr(strategy, "required_lookback_years", None)
    if declared:
        return int(declared)
    return LOOKBACK_YEARS


# ======================================================================
# Window bounds
# ======================================================================


def year_bounds(test_year: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return [start, end) timestamps for a calendar test year.

    Args:
        test_year: Calendar year (e.g. 2025).

    Returns:
        (Jan 1 of test_year, Jan 1 of test_year + 1).
    """
    return (
        pd.Timestamp(year=test_year, month=1, day=1),
        pd.Timestamp(year=test_year + 1, month=1, day=1),
    )


def window_bounds(
    start: str | pd.Timestamp, end: str | pd.Timestamp | None = None
) -> tuple[pd.Timestamp, Optional[pd.Timestamp]]:
    """Parse a window into [start, end) timestamps.

    Args:
        start: Window start (day 0), inclusive.
        end: Window end, exclusive. ``None`` = open-ended (resolve with the
            frame's last bar, e.g. for "start → present" windows).

    Returns:
        (day0, day1) with ``day1`` possibly None.

    Raises:
        ValueError: If start >= end.
    """
    day0 = pd.Timestamp(start)
    day1 = pd.Timestamp(end) if end is not None else None
    if day1 is not None and day1 <= day0:
        raise ValueError(f"Window end {day1} must be after start {day0}")
    return day0, day1


# ======================================================================
# Frame construction
# ======================================================================


def warmup_window(
    frame: pd.DataFrame, day0: pd.Timestamp, lookback_years: int = LOOKBACK_YEARS
) -> pd.DataFrame:
    """Slice the real warmup: ``lookback_years`` ending just before day 0.

    Args:
        frame: Full real OHLCV frame.
        day0: Window start (day 0).
        lookback_years: Warmup length in calendar years.

    Returns:
        Real frame restricted to [day0 − lookback_years, day0).
    """
    cutoff = day0 - pd.DateOffset(years=lookback_years)
    return frame[(frame.index >= cutoff) & (frame.index < day0)]


def warmup_frame(
    frame: pd.DataFrame, test_year: int, lookback_years: int = LOOKBACK_YEARS
) -> pd.DataFrame:
    """Calendar-year wrapper around :func:`warmup_window`.

    Args:
        frame: Full real OHLCV frame.
        test_year: Test year whose January 1st is day 0.
        lookback_years: Warmup length in calendar years.

    Returns:
        Real warmup slice for the test year.
    """
    day0, _ = year_bounds(test_year)
    return warmup_window(frame, day0, lookback_years)


def pool_returns_before(frame: pd.DataFrame, day0: pd.Timestamp) -> np.ndarray:
    """Return the pre-day-0 daily log returns used as the bootstrap pool.

    The pool spans the full loaded history before day 0 (including crash
    eras like 2008/2020); it excludes the test window itself.

    Args:
        frame: Full real OHLCV frame.
        day0: Window start (day 0).

    Returns:
        Daily log returns before day 0.
    """
    pre = frame[frame.index < day0]
    return log_returns(pre["Close"].to_numpy(dtype=float))


def pool_returns(frame: pd.DataFrame, test_year: int) -> np.ndarray:
    """Calendar-year wrapper around :func:`pool_returns_before`.

    Args:
        frame: Full real OHLCV frame.
        test_year: Test year.

    Returns:
        Daily log returns before the test year's day 0.
    """
    day0, _ = year_bounds(test_year)
    return pool_returns_before(frame, day0)


def observed_window_frame(
    frame: pd.DataFrame,
    day0: pd.Timestamp,
    day1: pd.Timestamp,
    lookback_years: int = LOOKBACK_YEARS,
) -> pd.DataFrame:
    """Build the observed run frame: real warmup + real window.

    Args:
        frame: Full real OHLCV frame.
        day0: Window start (day 0), inclusive.
        day1: Window end, exclusive.
        lookback_years: Warmup length in calendar years.

    Returns:
        Real frame restricted to [day0 − lookback_years, day1).
    """
    cutoff = day0 - pd.DateOffset(years=lookback_years)
    return frame[(frame.index >= cutoff) & (frame.index < day1)]


def observed_frame(
    frame: pd.DataFrame, test_year: int, lookback_years: int = LOOKBACK_YEARS
) -> pd.DataFrame:
    """Calendar-year wrapper around :func:`observed_window_frame`.

    Args:
        frame: Full real OHLCV frame.
        test_year: Test year.
        lookback_years: Warmup length in calendar years.

    Returns:
        Real frame for warmup + test year.
    """
    day0, day1 = year_bounds(test_year)
    return observed_window_frame(frame, day0, day1, lookback_years)


def build_permutation_frame(
    warm: pd.DataFrame,
    pool: np.ndarray,
    day0: int | pd.Timestamp,
    n_window_bars: int,
    block_size: int = 20,
    seed: Optional[int] = None,
    index: Optional[pd.DatetimeIndex] = None,
    drift_mode: str = "preserve",
) -> pd.DataFrame:
    """Build a hybrid frame: real warmup + block-bootstrap random-walk window.

    The synthetic window starts from the last real warmup close (no
    artificial gap) and carries the same bar count as the real window for
    matched comparison. Dates come from ``index`` when supplied (the real
    window's trading calendar — preferred); otherwise business days
    continuing from day 0 are synthesized.

    Args:
        warm: Real warmup frame (ends just before day 0).
        pool: Pre-day-0 daily log returns to resample from.
        day0: Window start — a calendar year (int, legacy) or a Timestamp.
        n_window_bars: Number of bars in the synthetic window (match the
            real window's bar count).
        block_size: Bootstrap block length.
        seed: RNG seed.
        index: Optional real trading calendar for the synthetic window.
        drift_mode: ``"preserve"`` or ``"zero"`` bootstrap drift mode.

    Returns:
        Concatenated real-warmup + synthetic-window OHLCV frame.
    """
    if isinstance(day0, (int, np.integer)):
        day0, _ = year_bounds(int(day0))
    start_price = float(warm["Close"].iloc[-1])

    paths = block_bootstrap_paths(
        pool, 1, block_size=block_size, seed=seed, drift_mode=drift_mode
    )
    returns = paths[0][:n_window_bars]
    closes = start_price * np.exp(np.cumsum(returns))

    if index is None:
        index = pd.bdate_range(day0, periods=n_window_bars)
    synth = synthesize_ohlcv(closes, index, daily_vol(warm), seed=seed)

    return pd.concat([warm, synth])


# ======================================================================
# Window metrics
# ======================================================================


@dataclass
class YearMetrics:
    """Test-window performance from one backtest run.

    Attributes:
        n_trades: Trades entered within the window.
        profit_factor: PF over those trades (PF_CAP / NaN semantics as
            :func:`src.validation.permutation.profit_factor`).
        expectancy: Mean P&L per window trade (USD).
        max_drawdown_pct: Max drawdown of the window-segment equity curve.
        trades: The window's trade log.
    """

    n_trades: int
    profit_factor: float
    expectancy: float
    max_drawdown_pct: float
    trades: pd.DataFrame
    strategy_return_pct: float = 0.0
    buy_hold_return_pct: float = math.nan
    excess_return_pct: float = math.nan


def window_equity_return_pct(result, day0: pd.Timestamp, day1: pd.Timestamp) -> float:
    """Strategy return over the window, from the equity curve (percent).

    Anchored at the first equity value on/after day 0 — the account state
    the warmup left behind — so observed and permutation runs compare like
    for like. Flat (cash-only) windows return 0.0, which keeps the
    statistic defined even when the window holds zero trades.

    Args:
        result: BacktestResult from a run on a warmup+window frame.
        day0: Window start (day 0), inclusive.
        day1: Window end, exclusive.

    Returns:
        Window equity return in percent.
    """
    segment = result.equity_curve.loc[day0 : day1 - pd.Timedelta(days=1)]
    if len(segment) < 2:
        return 0.0
    first = float(segment.iloc[0])
    last = float(segment.iloc[-1])
    if first <= 0.0:
        return 0.0
    return (last / first - 1.0) * 100.0


def window_buy_hold_return_pct(
    frame: pd.DataFrame, day0: pd.Timestamp, day1: pd.Timestamp
) -> float:
    """Buy-&-hold return over the window, from first close to last close.

    Defined on whatever frame is supplied — real prices for the observed
    run, synthetic closes for a permutation path — so the excess return
    (strategy − buy & hold) compares matched price paths.

    Args:
        frame: OHLCV frame containing the window.
        day0: Window start (day 0), inclusive.
        day1: Window end, exclusive.

    Returns:
        Window buy-&-hold return in percent (0.0 when < 2 bars).
    """
    window = frame[(frame.index >= day0) & (frame.index < day1)]
    if len(window) < 2:
        return 0.0
    first = float(window["Close"].iloc[0])
    last = float(window["Close"].iloc[-1])
    if first <= 0.0:
        return 0.0
    return (last / first - 1.0) * 100.0


def window_metrics(
    result, day0: pd.Timestamp, day1: pd.Timestamp, frame: pd.DataFrame | None = None
) -> YearMetrics:
    """Extract window metrics (trades entered within [day0, day1)).

    Args:
        result: BacktestResult from a run on a matched frame.
        day0: Window start (day 0), inclusive.
        day1: Window end, exclusive.

    Returns:
        YearMetrics for trades entered within the window.
    """
    trades = result.trades
    if len(trades):
        mask = (trades["entry_time"] >= day0) & (trades["entry_time"] < day1)
        window_trades = trades[mask].reset_index(drop=True)
    else:
        window_trades = trades.copy()

    pls = (
        window_trades["pl"].to_numpy(dtype=float)
        if len(window_trades)
        else np.array([])
    )
    segment = result.equity_curve.loc[day0 : day1 - pd.Timedelta(days=1)]
    strategy_ret = window_equity_return_pct(result, day0, day1)
    buy_hold_ret = (
        window_buy_hold_return_pct(frame, day0, day1) if frame is not None else math.nan
    )
    excess_ret = (
        strategy_ret - buy_hold_ret if not math.isnan(buy_hold_ret) else math.nan
    )
    return YearMetrics(
        n_trades=int(len(window_trades)),
        profit_factor=profit_factor(pls),
        expectancy=float(pls.mean()) if len(pls) else 0.0,
        # DD scoped to the window segment (warmup drawdowns from earlier
        # trades are not this window's risk).
        max_drawdown_pct=max_drawdown_pct(segment) if len(segment) else 0.0,
        trades=window_trades,
        strategy_return_pct=strategy_ret,
        buy_hold_return_pct=buy_hold_ret,
        excess_return_pct=excess_ret,
    )


def year_metrics(result, test_year: int) -> YearMetrics:
    """Calendar-year wrapper around :func:`window_metrics`.

    Args:
        result: BacktestResult from a run on a matched frame.
        test_year: Test year.

    Returns:
        YearMetrics for the test year.
    """
    day0, day1 = year_bounds(test_year)
    return window_metrics(result, day0, day1)


# ======================================================================
# Permutation runs
# ======================================================================


@dataclass
class WindowPathResult:
    """One permutation path's test-window outcome.

    Attributes:
        path_idx: Path index within the batch.
        ticker: Ticker symbol.
        n_trades: Window trade count.
        profit_factor: Window PF (NaN when no trades).
        expectancy: Mean P&L per window trade.
    """

    path_idx: int
    ticker: str
    n_trades: int
    profit_factor: float
    expectancy: float
    strategy_return_pct: float = 0.0
    buy_hold_return_pct: float = 0.0
    excess_return_pct: float = 0.0


# Backwards-compatible alias (the annual protocol predates the window API).
AnnualPathResult = WindowPathResult


def _window_worker(task: tuple) -> WindowPathResult:
    """Run one permutation path (multiprocessing worker).

    Module-level for pickling.

    Args:
        task: (spec, engine_kwargs, cash, risk_free_rate, ticker, warm,
            pool, block_size, seed, n_window_bars, day0, day1, index,
            drift_mode, path_idx).

    Returns:
        WindowPathResult for the path.
    """
    (
        spec,
        engine_kwargs,
        cash,
        risk_free_rate,
        ticker,
        warm,
        pool,
        block_size,
        seed,
        n_window_bars,
        day0,
        day1,
        index,
        drift_mode,
        path_idx,
    ) = task

    frame = build_permutation_frame(
        warm, pool, day0, n_window_bars, block_size, seed=seed,
        index=index, drift_mode=drift_mode,
    )
    result = run_backtest(
        spec.build(), frame, ticker=ticker, cash=cash,
        risk_free_rate=risk_free_rate, **engine_kwargs,
    )
    ym = window_metrics(result, day0, day1, frame=frame)
    return WindowPathResult(
        path_idx=path_idx,
        ticker=ticker,
        n_trades=ym.n_trades,
        profit_factor=ym.profit_factor,
        expectancy=ym.expectancy,
        strategy_return_pct=ym.strategy_return_pct,
        buy_hold_return_pct=ym.buy_hold_return_pct,
        excess_return_pct=ym.excess_return_pct,
    )


@dataclass
class WindowPermutationResult:
    """Observed-vs-null comparison for one ticker's test window.

    Attributes:
        ticker: Ticker symbol.
        window_start: Window start date (day 0, YYYY-MM-DD).
        window_end: Window end date (exclusive, YYYY-MM-DD).
        observed: YearMetrics from the single real-data run.
        null_pfs: Per-path window profit factors (no-trade paths dropped).
        null_expectancies: Per-path window expectancies.
        p_value: One-sided permutation p-value (observed PF vs. null).
        n_paths: Number of permutation paths run.
    """

    ticker: str
    window_start: str
    window_end: str
    observed: YearMetrics
    null_pfs: np.ndarray = field(default_factory=lambda: np.array([]))
    null_expectancies: np.ndarray = field(default_factory=lambda: np.array([]))
    p_value: float = 1.0
    n_paths: int = 0
    null_excess_returns: np.ndarray = field(default_factory=lambda: np.array([]))
    p_value_excess: float = 1.0


@dataclass
class AnnualPermutationResult:
    """Observed-vs-null comparison for one ticker's test year.

    Calendar-year convenience wrapper over :class:`WindowPermutationResult`.

    Attributes:
        ticker: Ticker symbol.
        test_year: Test year.
        observed: YearMetrics from the single real-data run.
        null_pfs: Per-path test-year profit factors (no-trade paths dropped).
        null_expectancies: Per-path test-year expectancies.
        p_value: One-sided permutation p-value (observed PF vs. null).
        n_paths: Number of permutation paths run.
    """

    ticker: str
    test_year: int
    observed: YearMetrics
    null_pfs: np.ndarray = field(default_factory=lambda: np.array([]))
    null_expectancies: np.ndarray = field(default_factory=lambda: np.array([]))
    p_value: float = 1.0
    n_paths: int = 0
    null_excess_returns: np.ndarray = field(default_factory=lambda: np.array([]))
    p_value_excess: float = 1.0


def run_observed_window(
    spec: StrategySpec,
    frame: pd.DataFrame,
    engine_kwargs: dict,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    lookback_years: int = LOOKBACK_YEARS,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
) -> YearMetrics:
    """Run the single real-data backtest and extract window metrics.

    Args:
        spec: Frozen strategy specification.
        frame: Full real OHLCV frame.
        engine_kwargs: Engine execution kwargs.
        start: Window start (day 0), inclusive.
        end: Window end (exclusive); None = through the frame's last bar.
        lookback_years: Warmup length before day 0.
        cash: Fresh paper capital.
        risk_free_rate: Risk-free rate passthrough.

    Returns:
        YearMetrics for the window on the matched warmup+window frame.
    """
    day0, day1 = window_bounds(start, end)
    if day1 is None:
        day1 = frame.index.max() + pd.Timedelta(days=1)
    obs_frame = observed_window_frame(frame, day0, day1, lookback_years)
    result = run_backtest(
        spec.build(), obs_frame, ticker="", cash=cash,
        risk_free_rate=risk_free_rate, **engine_kwargs,
    )
    return window_metrics(result, day0, day1, frame=obs_frame)


def run_observed_year(
    spec: StrategySpec,
    frame: pd.DataFrame,
    engine_kwargs: dict,
    test_year: int,
    lookback_years: int = LOOKBACK_YEARS,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
) -> YearMetrics:
    """Calendar-year wrapper around :func:`run_observed_window`.

    Args:
        spec: Frozen strategy specification.
        frame: Full real OHLCV frame.
        engine_kwargs: Engine execution kwargs.
        test_year: Test year.
        lookback_years: Warmup length before day 0.
        cash: Fresh paper capital.
        risk_free_rate: Risk-free rate passthrough.

    Returns:
        YearMetrics for the test year.
    """
    return run_observed_window(
        spec, frame, engine_kwargs, *year_bounds(test_year),
        lookback_years=lookback_years, cash=cash, risk_free_rate=risk_free_rate,
    )


def run_window_permutation(
    spec: StrategySpec,
    frame: pd.DataFrame,
    engine_kwargs: dict,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    n_paths: int = 300,
    lookback_years: int = LOOKBACK_YEARS,
    block_size: int = 20,
    seed: Optional[int] = 42,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
    max_workers: Optional[int] = None,
    drift_mode: str = "preserve",
) -> WindowPermutationResult:
    """Run the full window permutation test for one ticker.

    Runs the observed backtest once, then N permutation paths (real warmup +
    bootstrap window on the real window's trading calendar), and compares
    window profit factors.

    Args:
        spec: Frozen strategy specification.
        frame: Full real OHLCV frame (loaded from well before the warmup so
            the bootstrap pool spans crash eras).
        engine_kwargs: Engine execution kwargs (identical observed/null).
        start: Window start (day 0), inclusive.
        end: Window end (exclusive); None = through the frame's last bar.
        n_paths: Number of permutation paths.
        lookback_years: Real warmup length before day 0.
        block_size: Bootstrap block length.
        seed: RNG seed.
        cash: Fresh paper capital per run.
        risk_free_rate: Risk-free rate passthrough.
        max_workers: Process pool size.
        drift_mode: Bootstrap drift mode (``"preserve"`` / ``"zero"``).

    Returns:
        WindowPermutationResult with observed metrics, null distribution,
        and p-value.

    Raises:
        ValueError: If the window holds no real bars.
    """
    ticker = str(frame.name or "").upper()
    day0, day1 = window_bounds(start, end)
    if day1 is None:
        day1 = frame.index.max() + pd.Timedelta(days=1)
    warm = warmup_window(frame, day0, lookback_years)
    pool = pool_returns_before(frame, day0)
    real_window = frame[(frame.index >= day0) & (frame.index < day1)]
    n_window_bars = len(real_window)
    if n_window_bars == 0:
        raise ValueError(f"No bars in window [{start}, {end})")

    # Step 1: the single observed run (the "fit" reference).
    observed = run_observed_window(
        spec, frame, engine_kwargs, day0, day1,
        lookback_years, cash, risk_free_rate,
    )

    # Step 2: N permutation paths.
    tasks = [
        (
            spec,
            engine_kwargs,
            cash,
            risk_free_rate,
            ticker,
            warm,
            pool,
            block_size,
            None if seed is None else seed * 1_000_003 + i,
            n_window_bars,
            day0,
            day1,
            real_window.index,
            drift_mode,
            i,
        )
        for i in range(n_paths)
    ]

    path_results: list[WindowPathResult] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=max_workers) as pool_exec:
            for r in pool_exec.map(_window_worker, tasks, chunksize=1):
                path_results.append(r)

    null_pfs = np.array(
        [r.profit_factor for r in path_results if not math.isnan(r.profit_factor)]
    )
    null_exps = np.array([r.expectancy for r in path_results])
    null_excess = np.array([r.excess_return_pct for r in path_results])

    # Step 3: comparison — PF (primary, per the validation plan) and the
    # excess return over same-window buy & hold (defined even at zero
    # trades, where PF is undefined).
    p_value = permutation_pvalue(observed.profit_factor, null_pfs)
    p_value_excess = permutation_pvalue(observed.excess_return_pct, null_excess)
    return WindowPermutationResult(
        ticker=ticker,
        window_start=str(day0.date()),
        window_end=str(day1.date()),
        observed=observed,
        null_pfs=null_pfs,
        null_expectancies=null_exps,
        p_value=p_value,
        n_paths=n_paths,
        null_excess_returns=null_excess,
        p_value_excess=p_value_excess,
    )


def run_annual_permutation(
    spec: StrategySpec,
    frame: pd.DataFrame,
    engine_kwargs: dict,
    test_year: int,
    n_paths: int = 300,
    lookback_years: int = LOOKBACK_YEARS,
    block_size: int = 20,
    seed: Optional[int] = 42,
    cash: float = 10_000.0,
    risk_free_rate: float = 0.02,
    max_workers: Optional[int] = None,
) -> AnnualPermutationResult:
    """Run the full annual permutation test for one ticker.

    Calendar-year wrapper around :func:`run_window_permutation`.

    Args:
        spec: Frozen strategy specification.
        frame: Full real OHLCV frame (loaded from well before the warmup so
            the bootstrap pool spans crash eras).
        engine_kwargs: Engine execution kwargs (identical observed/null).
        test_year: Test year to permutation-test.
        n_paths: Number of permutation paths.
        lookback_years: Real warmup length before day 0.
        block_size: Bootstrap block length.
        seed: RNG seed.
        cash: Fresh paper capital per run.
        risk_free_rate: Risk-free rate passthrough.
        max_workers: Process pool size.

    Returns:
        AnnualPermutationResult with observed metrics, null distribution,
        and p-value.
    """
    day0, day1 = year_bounds(test_year)
    result = run_window_permutation(
        spec, frame, engine_kwargs, day0, day1,
        n_paths=n_paths, lookback_years=lookback_years,
        block_size=block_size, seed=seed, cash=cash,
        risk_free_rate=risk_free_rate, max_workers=max_workers,
    )
    return AnnualPermutationResult(
        ticker=result.ticker,
        test_year=test_year,
        observed=result.observed,
        null_pfs=result.null_pfs,
        null_expectancies=result.null_expectancies,
        p_value=result.p_value,
        n_paths=result.n_paths,
        null_excess_returns=result.null_excess_returns,
        p_value_excess=result.p_value_excess,
    )