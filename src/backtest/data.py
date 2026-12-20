"""Data loading for the backtest engine.

Loads OHLCV history from the local SQLite store and converts it into
the two shapes the backtester needs:

- :class:`src.technical.dataclass.TechnicalRaw` — fed to strategy
  ``fit()`` during walk-forward refits.
- pandas OHLCV DataFrame — the input format required by backtesting.py
  (``Open``/``High``/``Low``/``Close`` columns with a DatetimeIndex).
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.ingest.technical_storage import TechnicalStorage
from src.technical.dataclass import TechnicalRaw


def load_raw(
    ticker: str,
    db_path: Optional[str] = None,
    start_date: Optional[str] = None,
) -> TechnicalRaw:
    """Load OHLCV history for a ticker from SQLite.

    Args:
        ticker: Stock ticker symbol (e.g. ``"AAPL"``).
        db_path: Optional path to the SQLite database. Uses the default
            ``data/stocks.db`` location when ``None``.
        start_date: Optional filter — load rows on or after this date
            (YYYY-MM-DD). Earlier history is excluded.

    Returns:
        TechnicalRaw populated with the OHLCV history, ordered by
        date ascending.

    Raises:
        ValueError: If no data exists for the ticker in the range.
    """
    storage = TechnicalStorage(db_path) if db_path else TechnicalStorage()
    return TechnicalRaw.from_storage(storage, ticker, start_date=start_date)


def to_ohlcv_frame(raw: TechnicalRaw) -> pd.DataFrame:
    """Convert a TechnicalRaw snapshot to a backtesting.py DataFrame.

    Args:
        raw: TechnicalRaw with non-null OHLCV arrays.

    Returns:
        DataFrame with ``Open``, ``High``, ``Low``, ``Close``, ``Volume``
        columns and a ``DatetimeIndex``, ordered by date ascending.

    Raises:
        ValueError: If any OHLCV array is missing or lengths mismatch.
    """
    if raw.close is None or raw.dates is None or len(raw.close) == 0:
        raise ValueError("TechnicalRaw has no price data")
    if raw.open is None or raw.high is None or raw.low is None:
        raise ValueError("TechnicalRaw has no OHLC data (need open/high/low)")
    lengths = {len(raw.dates), len(raw.open), len(raw.high), len(raw.low), len(raw.close)}
    if len(lengths) != 1:
        raise ValueError(f"Mismatched OHLCV array lengths: {sorted(lengths)}")

    index = pd.to_datetime(pd.Series(raw.dates).astype(str))
    frame = pd.DataFrame(
        {
            "Open": raw.open,
            "High": raw.high,
            "Low": raw.low,
            "Close": raw.close,
            "Volume": raw.volume if raw.volume is not None else 0,
        },
        index=index,
    )
    frame = frame.sort_index()
    frame.index.name = "Date"
    return frame