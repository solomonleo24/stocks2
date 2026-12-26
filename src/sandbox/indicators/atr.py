"""ATR (Average True Range) from sandbox bars.

Simple moving average of true range — the sandbox's sizing input for
the DriftRevEngine's 2%-risk position sizing. Bars carry High/Low, so
the classic true-range formula applies directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Sequence


def true_range(row_high: float, row_low: float, prev_close: float) -> float:
    """One bar's true range.

    Args:
        row_high: Bar high.
        row_low: Bar low.
        prev_close: Previous bar's close.

    Returns:
        max(H−L, |H−prevC|, |L−prevC|).
    """
    return max(row_high - row_low, abs(row_high - prev_close), abs(row_low - prev_close))


def atr(history: pd.DataFrame, window: int = 14) -> float:
    """Simple-moving-average ATR over ``window`` bars.

    Args:
        history: OHLC frame with ``High``/``Low``/``Close`` columns,
            oldest first.
        window: ATR lookback (default 14).

    Returns:
        ATR as float; 0.0 when there is not enough history.
    """
    if len(history) < window + 1:
        return 0.0
    highs = history["High"].to_numpy(dtype=float)
    lows = history["Low"].to_numpy(dtype=float)
    closes = history["Close"].to_numpy(dtype=float)
    trs = [
        true_range(highs[i], lows[i], closes[i - 1])
        for i in range(1, len(history))
    ]
    return float(sum(trs[-window:]) / window)


def ibs(history: pd.DataFrame) -> float:
    """Inner Band Strength of the latest bar: (C − L) / (H − L).

    Args:
        history: OHLC frame (latest bar last).

    Returns:
        IBS in [0, 1]; 0.5 when the bar has no range.
    """
    last = history.iloc[-1]
    rng = float(last["High"]) - float(last["Low"])
    if rng <= 0:
        return 0.5
    return (float(last["Close"]) - float(last["Low"])) / rng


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
