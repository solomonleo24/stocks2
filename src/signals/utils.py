"""Shared helpers for signal features and close-based sandbox strategies.

The backtest engine evaluates twice per bar (open on the prior bar's
fitted state, then close on a fit that includes the current bar) and
only ``technical.raw.close`` is populated. The scalar helpers below
normalize the "what is the previous close relative to the price being
evaluated?" question across both evaluation points; :func:`ta_in` /
:func:`ta_out` bridge pandas frames to/from the TA-Lib indicator library
used by the feature builders in this package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


# ====================================================================
# TA-Lib bridges — used by the features_* builder modules
# ====================================================================

def ta_in(series_or_array) -> np.ndarray:
    """Coerce a pandas Series/array into a C-contiguous float64 array for TA-Lib.

    Fails loudly when interior NaNs are present: several TA-Lib rolling
    statistics (STDDEV, SKEW, KURTOSIS, CORREL, BETA, ...) silently poison
    every later output once a mid-window NaN enters their accumulators,
    so gap-free input is a hard precondition. Leading structural NaNs
    (e.g. the first ``pct_change`` bar before warmup ends) are allowed and
    recover cleanly.

    Args:
        series_or_array: Anything convertible to a float64 numpy array
            (pandas Series with any dtype included).

    Returns:
        C-contiguous float64 ndarray.

    Raises:
        ValueError: If finite values exist but a non-finite value appears
            after them (interior gap).
    """
    arr = np.ascontiguousarray(np.asarray(series_or_array, dtype=float))
    finite = np.isfinite(arr)
    if finite.any() and not finite.all():
        first = int(np.argmax(finite))
        if not finite[first:].all():
            raise ValueError(
                "TA-Lib input has interior NaN/inf values; TA-Lib rolling "
                "statistics do not tolerate mid-series gaps. Reindex/fill "
                "the input or drop the offending bars before calling."
            )
    return arr


def ta_out(result, index: pd.Index) -> pd.Series:
    """Wrap a TA-Lib output array as a Series aligned to the feature frame.

    Args:
        result: TA-Lib return value (ndarray, scalar-backed 1-D array, or
            tuple of such arrays — only the first element is taken).
        index: The feature frame's DatetimeIndex.

    Returns:
        Float64 Series sharing ``index``; preserves TA-Lib's NaN warmup.
    """
    if isinstance(result, tuple):
        result = result[0]
    return pd.Series(np.asarray(result, dtype=float), index=index)


def closes_before(closes: np.ndarray, price: float) -> np.ndarray:
    """Return the fitted closes strictly preceding ``price``.

    At the close evaluation the fitted window already contains the
    current bar (``price == closes[-1]`` exactly — the engine passes the
    raw float); at the open evaluation it does not. This distinguishes
    the two cases so indicators see the same information set either way.

    Args:
        closes: Fitted window closes, oldest first.
        price: The price being evaluated.

    Returns:
        The closes excluding the current bar (when detected).

    Raises:
        ValueError: If ``closes`` is empty.
    """
    if len(closes) == 0:
        raise ValueError("empty closes window")
    if price == closes[-1]:
        return closes[:-1]
    return closes


def simple_ma(closes: np.ndarray, price: float, window: int) -> float:
    """Simple moving average over the ``window`` closes before ``price``.

    Args:
        closes: Fitted window closes, oldest first.
        price: Price being evaluated (excluded when it is the last bar).
        window: MA length in bars.

    Returns:
        The mean of the last ``window`` preceding closes.

    Raises:
        ValueError: If fewer than ``window`` preceding closes exist.
    """
    seq = closes_before(closes, price)
    if len(seq) < window:
        raise ValueError(f"need {window} closes, have {len(seq)}")
    return float(np.mean(seq[-window:]))


def wilder_rsi(seq: np.ndarray, period: int) -> float:
    """Classic Wilder-smoothed RSI of the final bar of ``seq``.

    Args:
        seq: Close series, oldest first, ending with the bar to score.
        period: RSI lookback (e.g. 2 for Connors-style RSI(2)).

    Returns:
        RSI in [0, 100]; 100.0 when there are no losses in the window,
        50.0 as a neutral fallback when there is no movement at all.

    Raises:
        ValueError: If ``seq`` has fewer than ``period + 1`` values.
    """
    if len(seq) < period + 1:
        raise ValueError(f"need {period + 1} closes for RSI({period})")
    deltas = np.diff(seq[-(period + 1):])
    gains = np.clip(deltas, 0.0, None)
    losses = -np.clip(deltas, None, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def ema_series(closes: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average, SMA-seeded, over the full series.

    The first ``span - 1`` values are NaN (warmup); ``ema[span - 1]`` is
    the simple mean of the first ``span`` closes, then the recursion
    ``ema[t] = alpha·close[t] + (1 − alpha)·ema[t−1]`` with
    ``alpha = 2 / (span + 1)`` runs to the end. Shared by the Turtle
    advisory planner and the EMA-gated backtest strategy so both lanes
    compute identical EMA state.

    Args:
        closes: Close prices, oldest first.
        span: EMA span in bars.

    Returns:
        EMA array aligned with ``closes`` (NaN during warmup).

    Raises:
        ValueError: If the series is shorter than ``span`` or span < 1.
    """
    if span < 1:
        raise ValueError("span must be >= 1")
    if len(closes) < span:
        raise ValueError(f"need {span} closes for EMA({span}), have {len(closes)}")
    seq = np.asarray(closes, dtype=float)
    out = np.full(len(seq), np.nan)
    alpha = 2.0 / (span + 1.0)
    out[span - 1] = float(np.mean(seq[:span]))
    for t in range(span, len(seq)):
        out[t] = alpha * seq[t] + (1.0 - alpha) * out[t - 1]
    return out


def rolling_daily_sigma(seq: np.ndarray, window: int) -> float:
    """Standard deviation of daily returns over the last ``window`` bars.

    Args:
        seq: Close series, oldest first.
        window: Number of returns to use.

    Returns:
        Daily-return standard deviation (ddof=1).

    Raises:
        ValueError: If fewer than ``window + 1`` closes exist.
    """
    if len(seq) < window + 1:
        raise ValueError(f"need {window + 1} closes for {window}-day sigma")
    closes = seq[-(window + 1):]
    rets = np.diff(closes) / closes[:-1]
    return float(np.std(rets, ddof=1))

def safe_div(num, den):
    """Element-wise division mapping a zero denominator to NaN.

    Accepts Series or raw arrays for both arguments; a zero denominator
    yields NaN rather than +/-inf in every case so downstream finite-value
    cleaning sees one consistent missing-value marker.

    Args:
        num: Numerator (Series or array-like).
        den: Denominator (Series or scalar/array); zeros become NaN.

    Returns:
        Result with the numerator's index when it is a Series.
    """
    if isinstance(den, pd.Series):
        den = den.replace(0, np.nan)
    else:
        den_arr = np.asarray(den, dtype=float)
        den = np.where(den_arr == 0.0, np.nan, den_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    return out
