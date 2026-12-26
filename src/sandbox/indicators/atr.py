"""ATR (Average True Range) from sandbox bars.

Simple moving average of true range — the sandbox's sizing input for
the DriftRevEngine's 2%-risk position sizing. Bars carry High/Low, so
the classic true-range formula applies directly.
"""

from __future__ import annotations

import pandas as pd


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