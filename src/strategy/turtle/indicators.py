"""Indicators for the Turtle advisory planner.

Close-based Donchian channels (matching the backtested signals and the
no-lookahead discipline), Wilder ATR on true range (the CLI has full
OHLCV rows — the engine's close-only constraint does not apply here),
and the log-regression slope used by the optional trend gate.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def donchian_channels(
    closes: np.ndarray, entry_window: int, exit_window: int
) -> tuple[float, float]:
    """Donchian entry/exit levels from closes strictly before the last bar.

    The last element of ``closes`` is the evaluated bar (today's close in
    the daily read); the channels are computed on the ``entry_window`` /
    ``exit_window`` closes *before* it, so a signal never sees the
    evaluated bar's own information.

    Args:
        closes: Close prices, oldest first. Must contain at least
            ``max(entry_window, exit_window) + 1`` values.
        entry_window: Lookback for the entry (high) channel.
        exit_window: Lookback for the exit (low) channel.

    Returns:
        (entry_high, exit_low) — the levels the evaluated close is
        compared against.

    Raises:
        ValueError: If the series is too short or windows are < 1.
    """
    if entry_window < 1 or exit_window < 1:
        raise ValueError("windows must be >= 1")
    need = max(entry_window, exit_window) + 1
    if len(closes) < need:
        raise ValueError(f"need {need} closes, have {len(closes)}")
    seq = closes[:-1]
    return (
        float(np.max(seq[-entry_window:])),
        float(np.min(seq[-exit_window:])),
    )


def wilder_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    window: int = 20,
) -> float:
    """Wilder-smoothed Average True Range (the classic Turtle ``N``).

    True range per bar is ``max(high - low, |high - prev_close|,
    |low - prev_close|)``, smoothed with Wilder's recursion
    (EMA with alpha = 1/window), seeded with the simple average of the
    first ``window`` true ranges.

    Args:
        highs: Bar highs, oldest first.
        lows: Bar lows, oldest first.
        closes: Bar closes, oldest first.
        window: ATR lookback (default 20, the classic N).

    Returns:
        The current ATR value.

    Raises:
        ValueError: If inputs are misaligned or too short (need
            ``window + 1`` bars: the first true range needs a
            previous close).
    """
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs/lows/closes must be aligned")
    if len(closes) < window + 1:
        raise ValueError(f"need {window + 1} bars for ATR({window}), have {len(closes)}")
    if window < 1:
        raise ValueError("window must be >= 1")

    h = np.asarray(highs, dtype=float)
    lo = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)

    prev_close = c[:-1]
    tr = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - prev_close), np.abs(lo[1:] - prev_close)))

    if window == 1:
        return float(tr[-1])
    atr = float(np.mean(tr[:window]))
    for value in tr[window:]:
        atr = (atr * (window - 1) + float(value)) / window
    return atr


def _wilder_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Wilder's smoothing recursion, SMA-seeded.

    ``out[window - 1]`` is the mean of ``values[:window]``; thereafter
    ``out[t] = (out[t−1]·(window−1) + values[t]) / window``. Entries
    before the seed are NaN.

    Args:
        values: Per-bar series to smooth (e.g. true range).
        window: Smoothing window.

    Returns:
        Smoothed array aligned with ``values``.
    """
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    out[window - 1] = float(np.mean(values[:window]))
    for t in range(window, len(values)):
        out[t] = (out[t - 1] * (window - 1) + values[t]) / window
    return out


def adx_series(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    window: int = 14,
) -> np.ndarray:
    """Wilder's Average Directional Index (ADX) per bar.

    Standard construction: true range, +DM/−DM, Wilder-smoothed
    +DI/−DI (SMA-seeded), DX = 100·|+DI − −DI| / (+DI + −DI), and ADX
    as the Wilder smoothing of DX. Bars before the ADX seed
    (index ``2·window``) are NaN — the caller treats warmup bars as
    regime-less (no entries).

    Args:
        highs: Bar highs, oldest first.
        lows: Bar lows, oldest first.
        closes: Bar closes, oldest first.
        window: ADX lookback (default 14, the classic).

    Returns:
        ADX array aligned with the bars (NaN during warmup).

    Raises:
        ValueError: If inputs are misaligned, too short, or window < 2.
    """
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs/lows/closes must be aligned")
    if window < 2:
        raise ValueError("window must be >= 2")
    if len(closes) < 2 * window + 1:
        raise ValueError(
            f"need {2 * window + 1} bars for ADX({window}), have {len(closes)}"
        )

    h = np.asarray(highs, dtype=float)
    lo = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)

    prev_close = c[:-1]
    prev_high = h[:-1]
    prev_low = lo[:-1]

    tr = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - prev_close), np.abs(lo[1:] - prev_close)))
    up_move = h[1:] - prev_high
    down_move = prev_low - lo[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_s = _wilder_smooth(tr, window)
    plus_s = _wilder_smooth(plus_dm, window)
    minus_s = _wilder_smooth(minus_dm, window)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * plus_s / tr_s
        minus_di = 100.0 * minus_s / tr_s
        di_sum = plus_di + minus_di
        dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)

    # dx[j] (dense, j = 0..n-2) is the DX of bar j+1, defined for
    # j >= window-1. Slice to the defined tail, smooth again (second
    # Wilder seed; _wilder_smooth keeps full length with a NaN warmup,
    # so skip its seed) -> first ADX value lands on bar 2*window-1.
    dx_tail = dx[window - 1:]
    adx_tail = _wilder_smooth(dx_tail, window)
    out = np.full(len(c), np.nan)
    start = 2 * window - 1
    out[start:] = adx_tail[window - 1:]
    return out


def log_slope_series(closes: np.ndarray, lookback: int = 252) -> np.ndarray:
    """Rolling OLS slope of log(closes) — one value per bar.

    ``out[t]`` is the slope of the log-regression fitted on
    ``closes[t-lookback+1 : t+1]`` (the window ending at bar t); bars
    before the first full window are NaN. Vectorized via
    ``sliding_window_view``.

    Args:
        closes: Close prices, oldest first (all positive).
        lookback: Bars per regression window.

    Returns:
        Slope array aligned with ``closes`` (NaN during warmup).

    Raises:
        ValueError: If the series is too short, lookback < 2, or any
            price is non-positive.
    """
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    seq = np.asarray(closes, dtype=float)
    if len(seq) < lookback:
        raise ValueError(f"need {lookback} closes, have {len(seq)}")
    if np.any(seq <= 0):
        raise ValueError("log slope requires positive closes")
    y = np.log(seq)
    windows = np.lib.stride_tricks.sliding_window_view(y, lookback)
    x = np.arange(lookback, dtype=float)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered**2))
    y_means = windows.mean(axis=1)
    slopes = ((windows - y_means[:, None]) * x_centered).sum(axis=1) / denom
    out = np.full(len(seq), np.nan)
    out[lookback - 1:] = slopes
    return out


def log_slope(closes: np.ndarray, lookback: int = 252) -> float:
    """OLS slope of log(closes) over the last ``lookback`` bars.

    Daily log growth of the trend line — the same fit as
    :class:`src.signals.turtle_trend.TurtleTrendGateStrategy`. Positive
    slope = structurally rising name.

    Args:
        closes: Close prices, oldest first.
        lookback: Bars of history for the regression (default 252 = 1y).

    Returns:
        The fitted daily log slope.

    Raises:
        ValueError: If the series is too short or has non-positive prices.
    """
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    if len(closes) < lookback:
        raise ValueError(f"need {lookback} closes for slope, have {len(closes)}")
    seq = np.asarray(closes[-lookback:], dtype=float)
    if np.any(seq <= 0):
        raise ValueError("log slope requires positive closes")
    x = np.arange(len(seq), dtype=float)
    y = np.log(seq)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)