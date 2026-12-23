"""Extract and store technical (OHLCV) data from Yahoo Finance.

Wires YFinanceExtractor → TechnicalRaw → SQLite via TechnicalStorage.
Handles DB-aware fetch ranges:
  - If data exists for the ticker, fetches only new trading days (last_date + 1 to today)
  - If no data exists, fetches max available from YFinance
"""

from __future__ import annotations

import datetime
import json
import logging
import math
from typing import Optional

import yfinance as yf

from src.ingest.technical_storage import TechnicalStorage

logger = logging.getLogger(__name__)


def _get_metadata_dict(ticker_obj: yf.Ticker) -> dict:
    """Extract company metadata from a yfinance Ticker object.

    Args:
        ticker_obj: yfinance Ticker instance.

    Returns:
        Dict with name, sector, industry, market_cap, exchange, currency.
    """
    info = ticker_obj.info or {}
    return {
        "name": info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "exchange": info.get("exchange"),
        "currency": info.get("currency"),
    }


def sync_technical(
    ticker: str,
    storage: TechnicalStorage,
    period: str = "max",
    dry_run: bool = False,
    force_full: bool = False,
) -> dict:
    """Fetch OHLCV data from YFinance and store in SQLite.

    If data already exists for the ticker, only fetches new trading days
    (from the last stored date + 1 day to today). If no data exists,
    fetches everything (period="max").

    Args:
        ticker: Stock ticker symbol.
        storage: TechnicalStorage instance for DB operations.
        period: YFinance period string (default: "max"). Used only for
            cold-start; update mode always fetches from last_date onward.
        dry_run: If True, don't write to DB.

    Returns:
        Dict with summary of what was done.
    """
    ticker_upper = ticker.upper()
    latest_date = None if force_full else storage.get_latest_date(ticker_upper)

    ticker_obj = yf.Ticker(ticker_upper)
    metadata = _get_metadata_dict(ticker_obj)
    metadata_json = json.dumps(metadata)

    if latest_date:
        # Update mode — fetch only data newer than the latest stored date
        last_dt = datetime.datetime.strptime(latest_date, "%Y-%m-%d")
        start_dt = last_dt + datetime.timedelta(days=1)

        if start_dt > datetime.datetime.now():
            logger.info("No new data for %s (latest_date=%s)", ticker_upper, latest_date)
            return {
                "ticker": ticker_upper,
                "status": "up_to_date",
                "rows_fetched": 0,
                "rows_inserted": 0,
                "latest_date": latest_date,
            }

        # Build a date-based period string for yfinance
        # yfinance accepts "1d" interval with date range via start/end params
        hist = ticker_obj.history(
            start=start_dt.strftime("%Y-%m-%d"),
            end=datetime.datetime.now().strftime("%Y-%m-%d"),
            interval="1d",
        )
        mode = "updated"
    else:
        # Cold start — fetch all available data
        hist = ticker_obj.history(period=period, interval="1d")
        mode = "inserted"

    if hist.empty:
        logger.info("No data for %s (mode=%s, latest_date=%s)", ticker_upper, mode, latest_date)
        return {
            "ticker": ticker_upper,
            "status": "up_to_date" if mode == "updated" else "no_data",
            "rows_fetched": 0,
            "rows_inserted": 0,
            "latest_date": latest_date,
        }

    # Build OHLCV rows for DB insertion
    rows: list[tuple[str, float, float, float, float, int]] = []
    skipped = 0
    for date, row in hist.iterrows():
        date_str = date.strftime("%Y-%m-%d")
        # yfinance can return partial bars (NaN OHLC with a valid volume);
        # float(nan) would be stored as NULL by SQLite and poison downstream
        # math (e.g. np.diff on None). Skip incomplete bars instead.
        if any(math.isnan(float(row[c])) for c in ("Open", "High", "Low", "Close")):
            skipped += 1
            continue
        rows.append((
            date_str,
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            int(row["Volume"]),
        ))
    if skipped:
        logger.warning("Skipped %d partial rows with NaN OHLC for %s",
                       skipped, ticker_upper)

    if dry_run:
        logger.info("Dry run — would insert %d rows for %s", len(rows), ticker_upper)
        return {
            "ticker": ticker_upper,
            "status": "dry_run",
            "rows_fetched": len(rows),
            "rows_inserted": 0,
            "latest_date": latest_date,
            "new_data_start": rows[0][0] if rows else None,
            "new_data_end": rows[-1][0] if rows else None,
        }

    # Insert into DB
    inserted = storage.upsert_ohlcv(ticker_upper, rows, metadata_json)

    # Update metadata
    storage.update_metadata(f"last_sync_{ticker_upper}", datetime.datetime.now().isoformat())
    storage.update_metadata(f"total_rows_{ticker_upper}", str(storage.get_row_count(ticker_upper)))

    return {
        "ticker": ticker_upper,
        "status": mode,
        "rows_fetched": len(rows),
        "rows_inserted": inserted,
        "latest_date": latest_date,
        "new_data_start": rows[0][0] if rows else None,
        "new_data_end": rows[-1][0] if rows else None,
    }
