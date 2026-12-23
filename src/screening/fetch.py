"""Bulk price fetching for the screening pipeline.

Downloads daily OHLCV for many tickers in batches via yfinance, upserts into
the existing ``technical_data`` cache (``TechnicalStorage``), and assembles
``PriceWindow`` objects for the screeners. Tickers with too little history
are dropped with a WARNING so screeners never see degenerate windows.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pandas as pd
import yfinance as yf

from src.ingest.technical_storage import TechnicalStorage

from .models import Candidate, PriceWindow, UniverseEntry

logger = logging.getLogger(__name__)

_BATCH_SIZE = 50
_DEFAULT_PERIOD = "6mo"
_MIN_ROWS_TO_KEEP = 10
_DEFAULT_MAX_WORKERS = 4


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


def _download_and_store(batch: list[str], period: str, storage: TechnicalStorage) -> int:
    """Download one batch of tickers and upsert the rows into the cache.

    Args:
        batch: Ticker symbols in this batch.
        period: yfinance period string.
        storage: TechnicalStorage to upsert into.

    Returns:
        Number of tickers stored from this batch.
    """
    logger.info("Downloading prices for batch of %d tickers", len(batch))
    try:
        frame = _download_batch(batch, period)
    except Exception as exc:
        logger.warning("Batch download failed (%d tickers): %s", len(batch), exc)
        return 0
    if frame is None or frame.empty:
        return 0

    stored = 0
    for ticker in batch:
        rows = _extract_rows(frame, ticker)
        if len(rows) < _MIN_ROWS_TO_KEEP:
            logger.warning("Dropping %s: only %d rows fetched", ticker, len(rows))
            continue
        storage.upsert_ohlcv(ticker, rows, "{}")
        stored += 1
    return stored


def bulk_fetch_prices(
    entries: list[UniverseEntry],
    storage: Optional[TechnicalStorage] = None,
    period: str = _DEFAULT_PERIOD,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    min_days: int = 0,
) -> list[Candidate]:
    """Fetch daily prices for all entries and build candidates.

    Only tickers whose cached history is stale are re-downloaded:

    - **freshness**: their latest date lags the newest date present anywhere
      in the technical cache; or
    - **depth** (``min_days`` > 0): the cached row count is below the
      requested minimum, so the window is too shallow for the screen's
      lookback (e.g. a 5-year-high screen must not silently use 6 months
      of cached data).

    Same-day reruns skip the network entirely for tickers that are both
    current and deep enough. Stale batches download in parallel
    (``max_workers`` threads).

    Args:
        entries: Universe entries to fetch prices for.
        storage: TechnicalStorage instance; defaults to data/stocks.db.
        period: yfinance period string covering the screen window.
        max_workers: Parallel batch downloads (default 4).

    Returns:
        List of Candidates (one per ticker with sufficient history).
    """
    if not entries:
        return []

    storage = storage or TechnicalStorage()
    tickers = [entry.ticker for entry in entries]

    # Skip tickers whose cache reaches the newest bar in the DB AND is deep
    # enough for the requested lookback.
    global_latest = storage.get_max_date()
    stale: list[str] = []
    shallow: list[str] = []
    for ticker in tickers:
        latest = storage.get_latest_date(ticker)
        if global_latest is None or latest is None or latest < global_latest:
            stale.append(ticker)
        elif min_days > 0 and storage.get_row_count(ticker) < min_days:
            shallow.append(ticker)
            stale.append(ticker)
    skipped = len(tickers) - len(stale)
    if skipped:
        logger.info(
            "Price cache fresh for %d/%d tickers (latest=%s) — skipping downloads",
            skipped, len(tickers), global_latest,
        )
    if shallow:
        logger.info(
            "Re-fetching %d tickers with shallow cache (< %d rows)",
            len(shallow), min_days,
        )

    batches = [stale[i : i + _BATCH_SIZE] for i in range(0, len(stale), _BATCH_SIZE)]
    if batches:
        workers = max(1, min(max_workers, len(batches)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda b: _download_and_store(b, period, storage), batches))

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