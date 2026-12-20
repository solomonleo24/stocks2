"""Bulk price fetching for the screening pipeline.

Downloads daily OHLCV for many tickers in batches via yfinance, upserts into
the existing ``technical_data`` cache (``TechnicalStorage``), and assembles
``PriceWindow`` objects for the screeners. Tickers with too little history
are dropped with a WARNING so screeners never see degenerate windows.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import pandas as pd
import yfinance as yf

from src.ingest.technical_storage import TechnicalStorage

from .models import Candidate, PriceWindow, UniverseEntry

logger = logging.getLogger(__name__)

_BATCH_SIZE = 50
_DEFAULT_PERIOD = "6mo"
_MIN_ROWS_TO_KEEP = 10


def _download_batch(tickers: list[str], period: str) -> pd.DataFrame:
    """Download daily OHLCV for a batch of tickers.

    Args:
        tickers: Ticker symbols in this batch.
        period: yfinance period string (e.g. "6mo").

    Returns:
        DataFrame with MultiIndex (date, ticker) columns.
    """
    return yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )


def _extract_rows(frame: pd.DataFrame, ticker: str) -> list[tuple]:
    """Extract (date, open, high, low, close, volume) tuples for one ticker.

    Drops rows with missing close or volume. Dates are normalized to
    YYYY-MM-DD strings (tz-naive).

    Args:
        frame: Downloaded DataFrame (MultiIndex columns for multi-ticker).
        ticker: Ticker to extract.

    Returns:
        List of row tuples suitable for ``TechnicalStorage.upsert_ohlcv``.
    """
    if isinstance(frame.columns, pd.MultiIndex):
        if ticker not in frame.columns.get_level_values(0):
            return []
        sub = frame[ticker]
    else:
        sub = frame

    rows: list[tuple] = []
    for date, row in sub.iterrows():
        close = row.get("Close")
        volume = row.get("Volume")
        if close is None or (isinstance(close, float) and math.isnan(close)):
            continue
        if volume is None or (isinstance(volume, float) and math.isnan(volume)):
            volume = 0
        rows.append((
            str(pd.Timestamp(date).date()),
            float(row.get("Open", close)),
            float(row.get("High", close)),
            float(row.get("Low", close)),
            float(close),
            int(volume),
        ))
    return rows


def bulk_fetch_prices(
    entries: list[UniverseEntry],
    storage: Optional[TechnicalStorage] = None,
    period: str = _DEFAULT_PERIOD,
) -> list[Candidate]:
    """Fetch daily prices for all entries in batches and build candidates.

    Downloads via yfinance, upserts into the technical cache, then builds a
    ``PriceWindow`` from the stored rows. Tickers with fewer than
    ``_MIN_ROWS_TO_KEEP`` rows are dropped.

    Args:
        entries: Universe entries to fetch prices for.
        storage: TechnicalStorage instance; defaults to data/stocks.db.
        period: yfinance period string covering the screen window.

    Returns:
        List of Candidates (one per ticker with sufficient history).
    """
    if not entries:
        return []

    storage = storage or TechnicalStorage()
    tickers = [entry.ticker for entry in entries]
    metadata = "{}"

    for start in range(0, len(tickers), _BATCH_SIZE):
        batch = tickers[start : start + _BATCH_SIZE]
        logger.info("Downloading prices for batch of %d tickers", len(batch))
        try:
            frame = _download_batch(batch, period)
        except Exception as exc:
            logger.warning("Batch download failed (%d tickers): %s", len(batch), exc)
            continue
        if frame is None or frame.empty:
            continue

        for ticker in batch:
            rows = _extract_rows(frame, ticker)
            if len(rows) < _MIN_ROWS_TO_KEEP:
                logger.warning("Dropping %s: only %d rows fetched", ticker, len(rows))
                continue
            storage.upsert_ohlcv(ticker, rows, metadata)

    candidates: list[Candidate] = []
    for entry in entries:
        rows = storage.query_range(entry.ticker)
        if not rows:
            logger.warning("No cached rows for %s after fetch — skipping", entry.ticker)
            continue
        window = PriceWindow(
            ticker=entry.ticker,
            dates=[str(r["date"]) for r in rows],
            closes=[float(r["close"]) for r in rows],
            highs=[float(r["high"]) for r in rows],
            lows=[float(r["low"]) for r in rows],
            volumes=[int(r["volume"] or 0) for r in rows],
        )
        candidates.append(Candidate(entry=entry, prices=window))

    logger.info("Built %d candidates from %d entries", len(candidates), len(entries))
    return candidates